#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
claim_funnel.py: promotion metrics computed from claim ledgers (denominators explicit, null on zero).

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_funnel.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_funnel.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
import json
from types import SimpleNamespace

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


class TestFunnel(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))

    def test_empty_root_has_null_rates(self):
        m = CF.compute(self.root)
        self.assertEqual((m["sessions"], m["declared"], m["orphan_rate"], m["ceiling_hits"], m["redispatch_compliance"]),
                         (0, 0, None, None, None))

    def test_rates_and_event_counts(self):
        s = "s1"
        L.append(self.root, s, "reg_denied", None, "s1:a", {"kind": "entry"}, at=0)
        a = L.append(self.root, s, "declared", owner="s1:a", data={"claim_kind": "other"}, at=1)["claim_id"]
        b = L.append(self.root, s, "declared", owner="s1:a", data={"claim_kind": "other"}, at=2)["claim_id"]
        L.append(self.root, s, "dispatched", a, "s1:a", {"round": 1, "second": True}, at=3)
        L.append(self.root, s, "reviewer_launched", a, "s1:a", {"round": 1, "revision": 1, "launcher": "unknown", "vote": False, "call": "t1"}, at=3)
        L.append(self.root, s, "reviewer_launched", a, "s1:a", {"round": 1, "revision": 1, "launcher": "claim-audit-dispatcher", "vote": True}, at=3)
        L.append(self.root, s, "unmatched", a, "s1:a", {"kind": "launcher", "launcher": "unknown", "call": "t1"}, at=3)   # one call, two rows
        for i in range(2):
            L.append(self.root, s, "verdict", a, "s1:a", {"round": 1, "revision": 1, "seat": f"x{i}", "verdict": "CONFIRM", "prompt_ok": True}, at=4 + i)
        L.append(self.root, s, "bypass", data={"kind": "reg"}, at=10)
        m = CF.compute(self.root, now=100000)
        self.assertEqual(m["declared"], 2)
        self.assertEqual(m["by_state"], {"PASS": 1, "ORPHANED": 1})
        self.assertEqual(m["orphan_rate"], 0.5)                      # b was never dispatched
        self.assertEqual(m["redispatch_compliance"], 0.5)            # 1 claim with a second dispatch within T1 / 2 declared
        self.assertEqual((m["unmatched_rate"], m["launcher_unknown_share"]), (0.5, 0.5))
        self.assertEqual(m["reg_denied_by_kind"], {"entry": 1})
        self.assertEqual(m["window"], {"slice": "S1", "claims": 2, "sessions": 1, "dispatcher_launches": 1, "downgraded_launches": 0,
                                       "round2_launches": 0, "round2_downgraded": 0})
        self.assertEqual(m["events"]["bypass"], 1)
        self.assertEqual(m["problems"], [])
        self.assertEqual(b, "c3")

    def test_p1_a_session_that_hit_the_ceiling_counts_even_when_passes_gave_the_rounds_back(self):
        s, o, at = "s1", "s1:a", 0
        ids = []
        for _ in range(S.const("C4_rounds_per_owner")):                # the owner opens its 8 rounds
            c = L.append(self.root, s, "declared", owner=o, data={"claim_kind": "other"}, at=(at := at + 1))["claim_id"]
            L.append(self.root, s, "dispatched", c, o, {"round": 1}, at=(at := at + 1))
            ids.append(c)
        c9 = L.append(self.root, s, "declared", owner=o, data={"claim_kind": "other"}, at=(at := at + 1))["claim_id"]
        L.append(self.root, s, "ceiling", c9, o, {"round": 1}, at=(at := at + 1))
        for c in ids[:4]:                                              # four PASS afterwards and give their rounds back: the end count is 4
            for k in range(2):
                L.append(self.root, s, "verdict", c, o, {"round": 1, "revision": 1, "seat": f"x{k}", "verdict": "CONFIRM", "prompt_ok": True}, at=(at := at + 1))
        m = CF.compute(self.root, now=100000)
        self.assertEqual(m["ceiling_hits"], 1.0)                       # replay-compat: a historic `ceiling` row counts the session, whatever the end count is

    def test_b9_promotion_thresholds_are_pinned_and_the_funnel_reads_them(self):
        """The schema `promotion` block holds every threshold of plan section 10 (the plan lint
        `promotion_thresholds_in_section_10` checks each value against the text); the funnel's `meets` reads them, so no
        key is dead and the S1 launch-downgrade threshold has its own key."""
        promo = S.schema()["promotion"]
        self.assertEqual(promo, {"window_returns": 20, "window_sessions": 5, "redispatch_compliance_min": 0.9,
                                 "first_parse_min": 0.9, "unmatched_max": 0.05, "s1_launch_downgrade_max": 0.05,
                                 "orphan_rate_max": 0.2, "orphan_synthetic_runs": 50, "s5_c3_exhausted_max": 0.1, "s5_headless_false_blocks_max": 0,
                                 "s7_false_denies_max": 0})
        self.assertEqual({k for k, _d, _o in CF.CRITERIA.values()} | {k for k, _o in CF.LATER.values()}
                         | {k for k, _f in CF.WINDOW.values()}, set(promo))                  # every key has a reader
        base = {"redispatch_compliance": 0.9, "launch_downgrade_rate": 0.05, "unmatched_rate": 0.05, "orphan_rate": 0.2,
                "first_parse": 0.9, "window": {"claims": 20, "sessions": 5}}
        self.assertEqual(set(CF.meets(base, "S3").values()) - {"not_applicable"}, {True})   # the edges pass
        for name, worse in (("redispatch_compliance", 0.89), ("launch_downgrade_rate", 0.06),
                            ("unmatched_rate", 0.06), ("orphan_rate", 0.21), ("first_parse", 0.89)):
            r = CF.meets(dict(base, **{name: worse}), "S3")
            self.assertEqual({k for k, v in r.items() if v is False}, {name}, name)
        self.assertEqual(CF.meets(dict(base, orphan_rate=None), "S3")["orphan_rate"], None)
        self.assertEqual({v for v in CF.compute(self.root)["meets"].values()}, {None, "not_applicable", False})   # empty ledgers

    def test_orphan_rate_is_folded_at_the_report_time_not_counted_from_written_rows(self):
        """Plan section 10 (H15): ORPHANED is lazy (no hook may have written it); the funnel folds every ledger at the
        report time, so a claim whose T1 deadline passed counts, and the default time is the wall clock."""
        s = "lz"
        L.append(self.root, s, "declared", owner="lz:a", data={"claim_kind": "other"}, at=0)
        self.assertEqual(CF.compute(self.root, now=1)["orphan_rate"], 0.0)                               # inside T1
        self.assertEqual(CF.compute(self.root, now=S.const("T1_idle_s") + 1)["orphan_rate"], 1.0)        # no row written
        self.assertEqual([r["kind"] for r in L.read_rows(self.root, s)[0]], ["declared"])
        self.assertEqual(CF.compute(self.root)["orphan_rate"], 1.0)                                       # default: wall clock

    def test_a_verdict_without_prompt_ok_counts_as_unmatched(self):
        s = "s3"
        a = L.append(self.root, s, "declared", owner="s3:a", data={"claim_kind": "other"}, at=0)["claim_id"]
        L.append(self.root, s, "dispatched", a, "s3:a", {"round": 1}, at=1)
        L.append(self.root, s, "reviewer_launched", a, "s3:a", {"round": 1, "revision": 1, "launcher": "claim-audit-dispatcher", "vote": True}, at=2)
        L.append(self.root, s, "verdict", a, "s3:a", {"round": 1, "revision": 1, "seat": "x", "verdict": "CONFIRM", "prompt_ok": False}, at=3)
        self.assertEqual(CF.compute(self.root, now=100000)["unmatched_rate"], 1.0)

    def test_compliance_needs_the_second_dispatch_within_t1_of_declaration(self):
        s = "s2"
        a = L.append(self.root, s, "declared", owner="s2:a", data={"claim_kind": "other"}, at=0)["claim_id"]
        L.append(self.root, s, "dispatched", a, "s2:a", {"round": 1, "second": True}, at=S.const("T1_idle_s") + 1)
        c = L.append(self.root, s, "declared", owner="s2:a", data={"claim_kind": "other"}, at=5)["claim_id"]
        L.append(self.root, s, "dispatched", c, "s2:a", {"round": 1}, at=6)                      # not marked second
        self.assertEqual(CF.compute(self.root, now=100000)["redispatch_compliance"], 0.0)

    def test_window_counts_only_sessions_with_a_row_of_the_slice(self):
        L.append(self.root, "s3", "declared", owner="s3:a", data={"claim_kind": "other"}, at=0)
        L.append(self.root, "s4", "bypass", data={}, at=0)                                       # library row, no slice-S1 hook
        self.assertEqual(CF.compute(self.root)["window"]["sessions"], 1)
        self.assertEqual(CF.compute(self.root, slice_id="S2")["window"]["sessions"], 0)

    def test_launch_downgrade_rate_is_per_kind_and_launcher_over_canary_sessions_only(self):
        """Plan section 10 (S1): downgraded launches (`unmatched(launch_*)`) at most 5% of DISPATCHER launches, counted in
        the canary sessions of the slice; non-vote launches by other launchers are not in the denominator."""
        D = "claim-audit-dispatcher"
        s = "w1"
        a = L.append(self.root, s, "declared", owner="w1:a", data={"claim_kind": "other"}, at=0)["claim_id"]
        for i, (vote, kind) in enumerate(((True, None), (True, None), (False, "launch_prompt_mismatch"), (True, None))):
            call = f"t{i}"                                   # the rows of one launch call carry its `call` (round 14)
            L.append(self.root, s, "reviewer_launched", a, "w1:a", {"round": 1, "revision": 1, "launcher": D, "vote": vote,
                                                                    "call": call}, at=1)
            if kind:
                L.append(self.root, s, "unmatched", a, "w1:a", {"kind": kind, "launcher": D, "call": call}, at=1)
        L.append(self.root, s, "reviewer_launched", a, "w1:a", {"round": 1, "revision": 1, "launcher": "main", "vote": False,
                                                                "call": "t9"}, at=1)
        L.append(self.root, s, "unmatched", a, "w1:a", {"kind": "launcher", "launcher": "main", "call": "t9"}, at=1)    # not a downgrade
        L.append(self.root, "noise", "bypass", data={}, at=0)          # a session with no S1 row is outside the window
        m = CF.compute(self.root, now=100000)
        self.assertEqual(m["launch_downgrade_rate"], 0.25)           # 1 downgraded / 4 dispatcher launches (3 votes + 1)
        self.assertEqual((m["window"]["dispatcher_launches"], m["window"]["downgraded_launches"]), (4, 1))
        self.assertEqual(m["unmatched_by_kind"], {"launch_prompt_mismatch": 1, "launcher": 1})
        self.assertEqual(m["launches_by_launcher"], {D: 4, "main": 1})
        self.assertEqual(m["window"]["sessions"], 1)

    def test_compliance_counts_only_window_sessions(self):
        L.append(self.root, "in", "declared", owner="in:a", data={"claim_kind": "other"}, at=0)
        L.append(self.root, "out", "bypass", data={}, at=0)
        c = L.append(self.root, "out", "dispatched", "x", "out:a", {"round": 1, "second": True}, at=1)
        self.assertIsNotNone(c)
        m = CF.compute(self.root, now=100000)
        self.assertEqual((m["window"]["claims"], m["redispatch_compliance"]), (1, 0.0))

    def test_flag_writes_a_bounded_line_the_reader_honours_and_flag_off_removes_it(self):
        now = 1_000_000.0
        self.assertEqual(CF.flag(self.root, "S1", 60, now), [f"S1:{int(now + 3600)}"])
        self.assertEqual(CF.flag(self.root, "S2", 5, now)[-1], f"S2:{int(now + 300)}")
        self.assertEqual(len(CF.flag(self.root, "S1", 10, now)), 2)    # replaces the line of the same slice
        off, why, wanted = L.kill_switch_eval(self.root, "S1", now + 1, env={})
        self.assertEqual((off, wanted[0][0]), (True, "flag_off"))
        for bad in (("S9", 5), ("S1", 0), ("S1", 241)):
            with self.assertRaises(ValueError):
                CF.flag(self.root, *bad)
        self.assertEqual(CF.flag_off(self.root, "S1"), [f"S2:{int(now + 300)}"])
        self.assertEqual(CF.flag_off(self.root), [])
        self.assertFalse(os.path.exists(os.path.join(self.root, CF.GATES_OFF)))

    def test_kill_switch_write_is_the_one_bounded_writer(self):
        now = 1_000_000.0
        path = os.path.join(self.root, ".laiath", ".claim-gates-off")
        self.assertEqual(L.kill_switch_write(self.root, "S2", 5, now), f"S2:{int(now + 300)}")
        self.assertEqual(L.kill_switch_write(self.root, "S4", 60, now), f"S4:{int(now + 3600)}")
        self.assertEqual(L.kill_switch_write(self.root, "S4", 10, now), f"S4:{int(now + 600)}")   # same slice replaced
        with open(path, encoding="utf-8") as f:
            self.assertEqual(f.read().split(), [f"S2:{int(now + 300)}", f"S4:{int(now + 600)}"])
        for bad in (("*", 5), ("S4", 0), ("S4", 241), ("S99", 5)):
            with self.assertRaises(ValueError):
                L.kill_switch_write(self.root, *bad, now)
        self.assertEqual(L.kill_switch_write(self.root, "*", 5, now, allow_star=True), f"*:{int(now + 300)}")
        self.assertEqual(CF.flag(self.root, "S1", 1, now)[-1], f"S1:{int(now + 60)}")             # wrapper keeps the list return

    def test_kill_switch_write_sanitises_an_odd_sid_like_the_reader(self):
        now = 1_000_000.0
        self.assertEqual(L.kill_switch_write(self.root, "S1", 5, now, sid="a.b c"), f"S1:{int(now + 300)}:a_b_c")   # no ValueError
        off, _w, _x = L.kill_switch_eval(self.root, "S1", now + 1, env={}, sid="a_b_c")
        self.assertTrue(off)

    def test_session_id_env_binds_and_evaluates_the_same(self):
        now = 1_000_000.0
        saved = {k: os.environ.pop(k, None) for k in CF._SESSION_ENV}
        try:
            os.environ["SESSION_ID"] = "sess1"
            self.assertEqual(CF._current_session(), "sess1")
            L.kill_switch_write(self.root, "S1", 5, now, sid=CF._current_session())
            off, _w, _x = L.kill_switch_eval(self.root, "S1", now + 1, env={"SESSION_ID": "sess1"})    # no `_task_pointer` env key set
            self.assertTrue(off)
            off, _w, _x = L.kill_switch_eval(self.root, "S1", now + 1, env={"SESSION_ID": "other"})
            self.assertFalse(off)
        finally:
            for k in CF._SESSION_ENV:
                os.environ.pop(k, None)
            os.environ.update({k: v for k, v in saved.items() if v is not None})

    def test_cli_flag_report_and_replay_without_a_corpus(self):
        run = lambda *a: subprocess.run([sys.executable, os.path.join(REPO_ROOT, ".laiath", "scripts", "claim_funnel.py"), *a],
                                        capture_output=True, text=True, timeout=30)
        r = run("flag", "S1", "--minutes", "3", "--root", self.root)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(os.path.exists(os.path.join(self.root, CF.GATES_OFF)))
        self.assertEqual(run("flag", "S1", "--minutes", "999", "--root", self.root).returncode, 2)
        self.assertEqual(run("flag", "off", "--root", self.root).returncode, 0)
        self.assertEqual(json.loads(run("report", "--root", self.root).stdout)["declared"], 0)
        self.assertEqual(run("replay", "x", "--root", self.root).returncode, 2)       # no corpus: never a silent report

    def test_cli_prints_json(self):
        r = subprocess.run([sys.executable, os.path.join(REPO_ROOT, ".laiath", "scripts", "claim_funnel.py"), "--root", self.root],
                           capture_output=True, text=True, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["declared"], 0)

    def test_ledger_defects_are_reported_not_hidden(self):
        L.append(self.root, "s1", "bypass", data={}, at=1)
        L.append(self.root, "s1", "bypass", data={}, at=2)
        path = L.ledger_path(self.root, "s1")
        with open(path, encoding="utf-8") as f:
            first = f.read().splitlines()[0]
        with open(path, "w", encoding="utf-8") as f:
            f.write(first + "\n")
        self.assertIn("s1:anchor_mismatch", CF.compute(self.root)["problems"])


    def _cli(self, *argv):
        """Run `claim_funnel.main` in-process; returns (exit code, stdout, stderr)."""
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = CF.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def _verdicts(self, s, cid, owner, rnd, seats, at):
        for i, (seat, verdict) in enumerate(seats):
            L.append(self.root, s, "verdict", cid, owner, {"round": rnd, "revision": 1, "seat": seat, "verdict": verdict,
                                                          "prompt_ok": True}, at=at + i)

    def test_c3_blocks_name_is_not_counted(self):
        """FA7 funnel branch: the hooks emit the causes `t3` and `c3` only, so a step HOLD that ended with the reserved name `c3_blocks`
        is no expired hold; `c3` still is."""
        def fold_with(cause):
            claim = SimpleNamespace(state="FAIL", step={"implement": {"state": "released", "cause": cause, "at": 1}})
            return SimpleNamespace(claims={"c1": claim})
        for cause, expired in (("c3_blocks", 0), ("c3", 1), ("t3", 1)):
            s4 = CF._s4_counters()
            CF._s4_holds(s4, fold_with(cause))
            self.assertEqual((s4["holds_opened"], s4["hold_expired"]), (1, expired), cause)

    def test_standing_prints_gate_set(self):
        """`standing <type>` prints the ids the step gate counts as standing for that dispatch type, from the same
        `pass_ids_for`: PASS, not superseded, `downstream` equal to the type; a PASS for another type and a claim that is not PASS are left out."""
        s, o = "s1", "s1:a"
        ids = []
        for i, ds in enumerate(("implement", "check", "implement", "implement")):
            cid = L.append(self.root, s, "declared", owner=o, data={"claim_kind": "other", "downstream": ds}, at=1 + i)["claim_id"]
            ids.append(cid)
            if i < 3:
                L.append(self.root, s, "dispatched", cid, o, {"round": 1}, at=10 + i)
                self._verdicts(s, cid, o, 1, [("x0", "CONFIRM"), ("x1", "CONFIRM")], 20 + 3 * i)
        import _claim_fold as F
        import _claim_pass_gate as PG
        fold = F.fold(L.read_rows(self.root, s)[0], 100)
        want = PG.pass_ids_for(fold, "implement", limit=len(fold.claims) + 1)
        self.assertEqual(want, [ids[0], ids[2]])
        code, out, err = self._cli("standing", "implement", "--root", self.root)
        self.assertEqual(code, 0, err)
        self.assertEqual([ln.split()[0] for ln in out.splitlines()], want)
        self.assertEqual([ln.split()[0] for ln in self._cli("standing", "check", "--root", self.root)[1].splitlines()], [ids[1]])
        self.assertEqual(self._cli("standing", "--root", self.root)[0], 2)          # the type is required
        os.makedirs(os.path.join(self.root, ".laiath", "tasks", "t1", "claims"))
        with open(os.path.join(self.root, ".laiath", "tasks", "t1", "claims", "plan-test.yaml"), "w", encoding="utf-8") as f:
            f.write("claims:\n  - claim: \"nothing\"\n")
        self.assertEqual(self._cli("standing", "implement", "--task", ".laiath/tasks/t1", "--root", self.root)[1], "")   # --task: only the task's own claims

    def test_fb1_states_prints_one_row_per_claim(self):
        s, o = "s1", "s1:a"
        a = L.append(self.root, s, "declared", owner=o, data={"claim_kind": "other"}, at=1)["claim_id"]
        L.append(self.root, s, "dispatched", a, o, {"round": 1}, at=2)
        self._verdicts(s, a, o, 1, [("x0", "CONFIRM"), ("x1", "CONFIRM")], 3)
        b = L.append(self.root, s, "declared", owner=o, data={"claim_kind": "other"}, at=6)["claim_id"]      # never dispatched
        code, out, _err = self._cli("states", "--session", s, "--root", self.root)
        self.assertEqual(code, 0)
        self.assertEqual([ln.split() for ln in out.splitlines()],
                         [[a, "PASS", "quorum", "1", s, "-", o, "-"], [b, "ORPHANED", "never-dispatched", "0", s, "-", o, "-"]])
        self.assertEqual(self._cli("states", "--session", "nosuch", "--root", self.root)[1], "")         # no ledger: no rows

    def test_states_prints_label_downstream_owner(self):
        """a reader of an `agent_write_attempt` row can tell which claim (label), which downstream agent and whose
        claim it is: `states` adds downstream, owner and label (last, it may hold spaces) after the five columns it had."""
        s = "s1"
        L.append(self.root, s, "declared", owner="s1:a7", data={"claim_kind": "other", "label": "cache  is bounded", "downstream": "implement"}, at=1)
        L.append(self.root, s, "declared", owner="s1:main", data={"claim_kind": "other", "downstream": "none"}, at=2)
        code, out, _err = self._cli("states", "--session", s, "--root", self.root)
        self.assertEqual(code, 0)
        self.assertEqual([ln.split(" ", 7) for ln in out.splitlines()],
                         [["c1", "ORPHANED", "never-dispatched", "0", s, "implement", "s1:a7", "cache is bounded"],
                          ["c2", "ORPHANED", "never-dispatched", "0", s, "-", "s1:main", "-"]])

    def _collide(self):
        for s in ("s1", "s2"):
            L.append(self.root, s, "declared", owner=s + ":a", data={"claim_kind": "other"}, at=1)

    def _status_env(self, env, *argv):
        keys = ("CLAUDE_SESSION_ID", "CLAUDE_CODE_SESSION_ID", "SESSION_ID", "LAIATH_SESSION_ID")
        old = {k: os.environ.pop(k, None) for k in keys}
        os.environ.update(env)
        try:
            return self._cli("status", "c1", *argv, "--root", self.root)
        finally:
            for k in keys:
                os.environ.pop(k, None)
                if old[k] is not None:
                    os.environ[k] = old[k]

    def test_e63_status_id_collision_without_session_never_shows_only_a_foreign_claim(self):
        """two sessions both hold c1. No `--session` and no session in the environment: every match is printed with its session
        and a notice; with the current session discoverable only its block is printed, plus a notice naming the others;
        an explicit `--session` is unchanged."""
        self._collide()
        code, out, _ = self._status_env({})
        self.assertEqual(code, 0)
        self.assertIn("claim c1 session s1", out)
        self.assertIn("claim c1 session s2", out)
        self.assertIn("NOTE: claim c1 is held by 2 sessions (s1, s2)", out)
        code, out, _ = self._status_env({"CLAUDE_SESSION_ID": "s2"})
        self.assertEqual(code, 0)
        self.assertIn("claim c1 session s2", out)
        self.assertNotIn("claim c1 session s1", out)
        self.assertIn("NOTE: claim c1 is also held by other session(s) (s1)", out)
        code, out, _ = self._status_env({"CLAUDE_SESSION_ID": "s2"}, "--session", "s1")
        self.assertIn("claim c1 session s1", out)
        self.assertNotIn("claim c1 session s2", out)
        self.assertNotIn("NOTE:", out)

    def test_status_note_when_only_another_session_holds_the_id(self):
        """one session (s1) holds c1; the environment names s2, which does not: a NOTE names s1. Negative: the environment names
        the holder, or names no session, or --session is explicit: no NOTE."""
        L.append(self.root, "s1", "declared", owner="s1:a", data={"claim_kind": "other"}, at=1)
        code, out, _ = self._status_env({"CLAUDE_SESSION_ID": "s2"})
        # HOOK-CHANGE-TRIAGE funnel-status-note: status prints a NOTE only when the environment session is not the holder of the id;
        # failure was "the NOTE and its negative cases were unpinned"; verdict: TEST-WRONG;
        # evidence: the status NOTE is printed only for a session that is not the holder of the id.
        self.assertEqual(code, 0)
        self.assertIn("claim c1 session s1", out)
        self.assertIn("NOTE: claim c1 is held by session s1, not by the environment session (s2)", out)
        for env, argv in (({"CLAUDE_SESSION_ID": "s1"}, ()), ({}, ()), ({"CLAUDE_SESSION_ID": "s2"}, ("--session", "s1"))):
            code, out, _ = self._status_env(env, *argv)
            self.assertEqual(code, 0)
            self.assertIn("claim c1 session s1", out)
            self.assertNotIn("NOTE:", out)

    def test_fb2_status_prints_one_claim_history(self):
        s, o = "s1", "s1:a"
        a = L.append(self.root, s, "declared", owner=o, data={"claim_kind": "other"}, at=1)["claim_id"]
        L.append(self.root, s, "dispatched", a, o, {"round": 1}, at=2)
        self._verdicts(s, a, o, 1, [("x0", "CONFIRM"), ("x1", "REFUTE"), ("x2", "INSUFFICIENT")], 3)      # no quorum at the seat cap: round 2
        self._verdicts(s, a, o, 2, [("y0", "CONFIRM"), ("y1", "CONFIRM")], 6)
        code, out, _err = self._cli("status", a, "--session", s, "--root", self.root)
        self.assertEqual(code, 0)
        lines = out.splitlines()
        for want in ("state PASS", "cause quorum", "round 2", "  round 1: x0=CONFIRM x1=REFUTE x2=INSUFFICIENT",
                     "  round 2: y0=CONFIRM y1=CONFIRM", "  1970-01-01T00:00:01Z REGISTERED cause=- round=0",
                     "  1970-01-01T00:00:02Z PENDING cause=- round=1", "  1970-01-01T00:00:05Z PENDING cause=round2 round=2",
                     "  1970-01-01T00:00:07Z PASS cause=quorum round=2"):
            self.assertIn(want, lines)
        self.assertLess(lines.index("  1970-01-01T00:00:01Z REGISTERED cause=- round=0"),
                        lines.index("  1970-01-01T00:00:07Z PASS cause=quorum round=2"))
        code, out, err = self._cli("status", "c99", "--session", s, "--root", self.root)
        self.assertNotEqual(code, 0)
        self.assertEqual(out, "")
        self.assertIn("c99", err)

    def test_fb3_s6_counters_block(self):
        s, o = "s1", "s1:a"
        for i, rule in enumerate(("ledger_dir", "ledger_dir", "settings_file")):
            L.append(self.root, s, "guard_denied", None, o, {"tool": "Bash", "target": f"t{i}", "rule": rule}, at=i + 1)
        m = CF.compute(self.root, now=100000)
        self.assertEqual(m["s6_counters"], {"guard_denied_rows": 3, "by_rule": {"ledger_dir": 2, "settings_file": 1}})
        self.assertEqual(CF.compute(self.root, only_session="none", now=100000)["s6_counters"],
                         {"guard_denied_rows": 0, "by_rule": {}})
        self.assertIn("an identical repeated deny adds no row, so the count is distinct denies, not attempts", CF.__doc__)

    def test_status_surfaces_kind_downstream_reason_addresses_and_evidence_drift(self):
        s, o = "s1", "s1:a"
        ev_file = os.path.join(self.root, "notes.txt")
        with open(ev_file, "w", encoding="utf-8") as fh:
            fh.write("original evidence\n")
        c1 = L.append(self.root, s, "declared", owner=o, data={"claim_kind": "other", "text": "base"}, at=1)["claim_id"]
        L.append(self.root, s, "dispatched", c1, o, {"round": 1}, at=2)
        self._verdicts(s, c1, o, 1, [("x0", "CONFIRM"), ("x1", "CONFIRM")], 3)

        eh = S.evidence_hashes(["notes.txt:1"], self.root)
        c2 = L.append(self.root, s, "declared", owner=o, data={
            "claim_kind": "verification_result", "downstream": "implement", "text": "succ v1",
            "supersedes": c1, "reason": "base missed corner", "evidence": ["notes.txt:1"], "evidence_hash": eh,
        }, at=10)["claim_id"]
        lines_v1 = CF.status(self.root, c2, s, now=12)
        self.assertIn("kind verification_result", lines_v1)
        self.assertIn("downstream implement", lines_v1)
        self.assertIn("supersedes reason: base missed corner", lines_v1)
        self.assertIn("evidence_drift: clean", lines_v1)

        L.append(self.root, s, "dispatched", c2, o, {"round": 1}, at=13)
        L.append(self.root, s, "verdict", c2, o, {
            "round": 1, "revision": 1, "seat": "r0", "verdict": "REFUTE", "prompt_ok": True,
            "finding": {"scope": "core", "impact": "part", "cost": "S", "detail": "edge"},
        }, at=14)
        L.append(self.root, s, "amended", c2, o, {
            "text": "succ v2", "reason": "fixed edge", "addresses": ["f1.1.1"],
            "evidence": ["notes.txt:1"], "evidence_hash": eh,
        }, at=15)
        with open(ev_file, "w", encoding="utf-8") as fh:
            fh.write("mutated after registration\n")
        lines_v2 = CF.status(self.root, c2, s, now=16)
        self.assertIn("supersedes reason: base missed corner", lines_v2)
        self.assertIn("amendment reason: fixed edge", lines_v2)
        self.assertIn("amendment addresses: f1.1.1", lines_v2)
        self.assertIn("evidence_drift: drifted (notes.txt)", lines_v2)

    def test_funnel_ids_lists_label_cid_session(self):
        import _claim_fold as F
        import _claim_gate as G
        cdir = os.path.join(self.root, ".laiath", "tasks", "t1", "claims")
        os.makedirs(cdir)
        with open(os.path.join(cdir, "plan-one.yaml"), "w", encoding="utf-8") as f:
            f.write("claims:\n  - label: alpha\n    claim: \"claim alpha\"\n  - label: beta\n    claim: \"claim beta\"\n  - label: gamma\n    claim: \"claim gamma\"\n")
        with open(os.path.join(cdir, "red-team-two.yaml"), "w", encoding="utf-8") as f:
            f.write("claims:\n  - label: delta\n    claim: \"claim delta\"\n")
        s, o = "s1", "s1:plan"
        cids = []
        for idx, (lbl, txt) in enumerate((("alpha", "claim alpha"), ("beta", "claim beta"), ("gamma", "claim gamma"), ("delta", "claim delta")), 1):
            cids.append(L.append(self.root, s, "declared", owner=o, data={
                "claim_kind": "other", "label": lbl, "text": txt, "evidence": ["cmd:x"], "task": ".laiath/tasks/t1",
            }, at=idx)["claim_id"])
        L.append(self.root, s, "declared", owner=o, data={
            "claim_kind": "other", "label": "other-lbl", "text": "other claim", "evidence": ["cmd:x"], "task": ".laiath/tasks/other",
        }, at=10)

        code, out, err = self._cli("ids", ".laiath/tasks/t1", "--root", self.root)
        self.assertEqual(code, 0, err)
        self.assertEqual(out.splitlines(), [f"{lbl} -> {cid} ({s})" for lbl, cid in zip(("alpha", "beta", "gamma", "delta"), cids)])

        code_f, out_f, err_f = self._cli("ids", ".laiath/tasks/t1", "--file", "red-team-two.yaml", "--root", self.root)
        self.assertEqual(code_f, 0, err_f)
        self.assertEqual(out_f.splitlines(), [f"delta -> {cids[3]} ({s})"])

        code_p, out_p, err_p = self._cli("ids", ".laiath/tasks/t1", "--prompt", "--root", self.root)
        self.assertEqual(code_p, 0, err_p)
        fold = F.fold(L.read_rows(self.root, s)[0], 100)
        cap = S.const("batch_cap")
        expected_prompts = [G.dispatch_prompt(fold, cids[i:i + cap], session=s) for i in range(0, len(cids), cap)]
        self.assertEqual(out_p.rstrip("\n"), "\n".join([f"{lbl} -> {cid} ({s})" for lbl, cid in zip(("alpha", "beta", "gamma", "delta"), cids)] + ["", "\n\n".join(expected_prompts)]))

    def test_funnel_check_yaml_dir(self):
        with open(os.path.join(self.root, "mod.py"), "w", encoding="utf-8") as f:
            f.write("x = 1\n")
        cdir = os.path.join(self.root, ".laiath", "tasks", "t1", "claims")
        os.makedirs(cdir)
        good = os.path.join(cdir, "plan-good.yaml")
        bad = os.path.join(cdir, "plan-bad.yaml")
        with open(good, "w", encoding="utf-8") as f:
            f.write(
                "claims:\n"
                "  - claim: valid claim in batch\n"
                "    label: valid-lbl\n"
                "    claim_kind: design_premise\n"
                "    criticality: routine\n"
                "    irreversible_downstream: false\n"
                "    downstream_agent: implement\n"
                "    evidence:\n"
                "      - mod.py:1\n"
            )
        with open(bad, "w", encoding="utf-8") as f:
            f.write("claims:\n  - label: bad-lbl\n    claim: \"unclosed quote\n")

        code, out, err = self._cli("check-yaml", cdir, "--root", self.root)
        self.assertEqual(code, 1, err)
        lines = out.splitlines()
        bad_hdr = f"== {bad} =="
        good_hdr = f"== {good} =="
        self.assertIn(good_hdr, lines)
        self.assertIn(bad_hdr, lines)
        g_idx = lines.index(good_hdr)
        b_idx = lines.index(bad_hdr)
        self.assertLess(b_idx, g_idx)
        self.assertEqual(lines[g_idx + 1:], ["1 claim(s) read, 0 unreadable"])
        bad_section = lines[b_idx + 1:g_idx]
        err_lines = [ln for ln in bad_section if not ln.endswith("unreadable")]
        self.assertEqual(len(err_lines), 1, bad_section)
        self.assertIn("line 3:", err_lines[0])
        code_t, out_t, _err_t = self._cli("check-yaml", os.path.join(self.root, ".laiath", "tasks", "t1"), "--root", self.root)
        self.assertEqual((code_t, out_t), (1, out))


class TestRound13Funnel(unittest.TestCase):
    """Round 13: K3 (every promotion key is read), K5 (rates over calls), K8 (the funnel reads the rows the fold reads)."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))

    def test_k3_the_window_is_enforced_and_every_promotion_key_is_read(self):
        promo = S.schema()["promotion"]
        ok = {"redispatch_compliance": 1.0, "launch_downgrade_rate": 0.0, "unmatched_rate": 0.0, "orphan_rate": 0.0, "first_parse": 1.0,
              "window": {"claims": promo["window_returns"], "sessions": promo["window_sessions"]}}
        self.assertIs(CF.meets(ok)["redispatch_compliance"], True)
        for field, name in (("claims", "window_returns"), ("sessions", "window_sessions")):
            m = dict(ok, window=dict(ok["window"], **{field: ok["window"][field] - 1}))
            r = CF.meets(m)
            self.assertIs(r[name], False, name)
            self.assertIs(r["redispatch_compliance"], False, name)        # a rate over a short window never promotes
        self.assertIs(CF.meets(dict(ok, window={"claims": 1, "sessions": 1}))["redispatch_compliance"], False)   # 1 of 1 claim
        for key, value in (("window_returns", 3), ("window_sessions", 2)):
            sch = S.schema()
            old = sch["promotion"][key]
            sch["promotion"][key] = value
            try:
                self.assertIs(CF.meets(dict(ok, window={"claims": 3, "sessions": 2}))[
                    "window_returns" if key == "window_returns" else "window_sessions"], True, key)
            finally:
                sch["promotion"][key] = old
        for key, name in (("redispatch_compliance_min", "redispatch_compliance"), ("s1_launch_downgrade_max", "launch_downgrade_rate")):
            sch = S.schema()
            old = sch["promotion"][key]
            sch["promotion"][key] = 0.5 if key.endswith("min") else 0.5
            try:
                m = dict(ok, **{name: 0.6 if key.endswith("min") else 0.4})
                self.assertIs(CF.meets(m)[name], True, key)
            finally:
                sch["promotion"][key] = old

    def test_k3_a_later_slices_metrics_are_not_applicable_not_failed(self):
        ok = {"redispatch_compliance": 1.0, "launch_downgrade_rate": 0.0, "unmatched_rate": 1.0, "orphan_rate": 1.0, "first_parse": 0.0,
              "window": {"claims": 20, "sessions": 5}}
        r = CF.meets(ok, "S1")
        self.assertEqual((r["unmatched_rate"], r["orphan_rate"]), ("not_applicable", "not_applicable"))   # S2 and S3 criteria
        for name in ("first_parse", "orphan_synthetic_runs", "s5_c3_exhausted"):
            self.assertEqual(r[name], "not_applicable", name)
        self.assertIs(CF.meets(ok, "S2")["unmatched_rate"], False)
        self.assertIs(CF.meets(ok, "S2")["first_parse"], False)         # S2 owns first_parse now (it is a CRITERIA row)
        self.assertEqual(CF.meets(ok, "S2")["orphan_synthetic_runs"], "not_applicable")
        self.assertEqual(CF.meets(ok, "S2")["orphan_rate"], "not_applicable")
        self.assertIs(CF.meets(ok, "S3")["orphan_rate"], False)
        self.assertEqual(CF.meets(ok, "S3")["window_returns"], "not_applicable")                      # author returns: later slice
        self.assertEqual(CF.compute(self.root)["thresholds"], S.schema()["promotion"])                 # echoed for the operator
        with self.assertRaises(ValueError):
            CF.meets(ok, "S9")

    def test_k5_rates_are_over_calls_not_over_rows(self):
        """A reviewer launch naming 3 claims writes 3 `reviewer_launched` rows and one `unmatched` row (all with one
        `call`): the downgrade rate is 1 call of 1 call, never 1 row of 3."""
        D, s = "claim-audit-dispatcher", "k5"
        ids = [L.append(self.root, s, "declared", owner="k5:a", data={"claim_kind": "other"}, at=0)["claim_id"] for _ in range(3)]
        for cid in ids:
            L.append(self.root, s, "reviewer_launched", cid, "k5:a", {"round": 1, "revision": 1, "launcher": D, "vote": False,
                                                                        "call": "t1"}, at=1)
        L.append(self.root, s, "unmatched", None, "k5:a", {"kind": "launch_header", "launcher": D, "call": "t1"}, at=1)
        L.append(self.root, s, "reviewer_launched", ids[0], "k5:a", {"round": 1, "revision": 1, "launcher": D, "vote": True,
                                                                       "call": "t2"}, at=2)
        m = CF.compute(self.root, now=100000)
        self.assertEqual((m["launch_downgrade_rate"], m["window"]["dispatcher_launches"], m["window"]["downgraded_launches"]),
                         (0.5, 2, 1))
        self.assertEqual(m["unmatched_rate"], 0.5)
        self.assertEqual(m["unmatched_by_kind"], {"launch_header": 1})
        self.assertEqual(m["launches_by_launcher"], {D: 2})

    def test_k5_a_multi_claim_prompt_whose_reviewer_returns_without_the_prompt_is_one_unmatched_call(self):
        s = "k5b"
        a = L.append(self.root, s, "declared", owner="k5b:a", data={"claim_kind": "other"}, at=0)["claim_id"]
        for cid in (a, "c9"):
            L.append(self.root, s, "verdict", cid, "k5b:a", {"round": 1, "revision": 1, "seat": "rev1", "verdict": "CONFIRM",
                                                              "prompt_ok": False}, at=2)
        L.append(self.root, s, "reviewer_launched", a, "k5b:a", {"round": 1, "revision": 1, "launcher": "x", "vote": False,
                                                                   "call": "t1"}, at=1)
        self.assertEqual(CF.compute(self.root, now=100000)["unmatched_rate"], 1.0)         # one reviewer seat, one call

    def test_k8_the_funnel_skips_malformed_and_newer_rows_like_the_fold(self):
        s = "k8"
        L.append(self.root, s, "declared", owner="k8:a", data={"claim_kind": "other"}, at=0)
        path = L.ledger_path(self.root, s)
        rows = [json.loads(x) for x in open(path, encoding="utf-8").read().splitlines()]
        L.append(self.root, s, "reg_denied", None, "k8:a", {"kind": "entry"}, at=1)
        ok = CF.compute(self.root, now=5)
        self.assertEqual(ok["events"].get("reg_denied"), 1)
        L.append(self.root, s, "reg_denied", None, "k8:a", {"kind": "batch"}, at=2)
        # newer schema_version row: written through the library then re-stamped is a chain break; build it directly
        raw = [json.loads(x) for x in open(path, encoding="utf-8").read().splitlines()]
        self.assertEqual(len(raw), 3)
        self.assertEqual(rows[0]["kind"], "declared")
        m = CF.compute(self.root, now=5)
        self.assertEqual(m["reg_denied_by_kind"], {"entry": 1, "batch": 1})
        orig = CF.F.usable_rows
        try:
            CF.F.usable_rows = lambda rs: [r for r in orig(rs) if (r.get("data") or {}).get("kind") != "batch"]
            self.assertEqual(CF.compute(self.root, now=5)["reg_denied_by_kind"], {"entry": 1})       # the funnel uses the one filter
        finally:
            CF.F.usable_rows = orig


class TestRound14Funnel(unittest.TestCase):
    """Round 14: M1 (the downgrade-rate denominator counts the launches that wrote only an `unmatched` row), M3 (a row
    without `at`)."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))

    def _launch(self, s, call, ok, launcher="claim-audit-dispatcher", cid=None):
        if ok:
            L.append(self.root, s, "reviewer_launched", cid, "m1:a", {"round": 1, "revision": 1, "launcher": launcher,
                                                                      "vote": True, "call": call}, at=1)
        else:                    # header failed: no claim is named, so the call wrote the `unmatched` row only
            L.append(self.root, s, "unmatched", None, "m1:a", {"kind": "launch_header", "launcher": launcher, "call": call}, at=1)

    def test_m1_a_header_failed_dispatcher_launch_is_in_the_denominator(self):
        s = "m1"
        cid = L.append(self.root, s, "declared", owner="m1:a", data={"claim_kind": "other"}, at=0)["claim_id"]
        self._launch(s, "t1", True, cid=cid)
        self._launch(s, "t2", False)
        m = CF.compute(self.root, now=100000)
        self.assertEqual((m["window"]["dispatcher_launches"], m["window"]["downgraded_launches"]), (2, 1))
        self.assertEqual(m["launch_downgrade_rate"], 0.5)
        self.assertEqual(m["unmatched_rate"], 0.5)                                  # calls with `unmatched` / launch calls
        self.assertEqual(m["launches_by_launcher"], {"claim-audit-dispatcher": 2})

    def test_m1_a_window_of_only_header_failed_launches_has_a_rate_of_one_not_null(self):
        s = "m1b"
        for i in range(3):
            self._launch(s, f"t{i}", False)
        m = CF.compute(self.root, now=100000)
        self.assertEqual((m["window"]["dispatcher_launches"], m["window"]["downgraded_launches"]), (3, 3))
        self.assertEqual((m["launch_downgrade_rate"], m["unmatched_rate"]), (1.0, 1.0))
        self.assertIs(CF.meets(m)["launch_downgrade_rate"], False)                 # not null: a launch happened and all failed

    def test_m1_a_launch_by_another_type_is_not_a_dispatcher_launch_and_rates_stay_in_zero_one(self):
        s = "m1c"
        self._launch(s, "t1", False, launcher="general-purpose")
        self._launch(s, "t2", False)
        m = CF.compute(self.root, now=100000)
        self.assertEqual((m["window"]["dispatcher_launches"], m["window"]["downgraded_launches"]), (1, 1))   # not the other type's
        for k in ("launch_downgrade_rate", "unmatched_rate", "launcher_unknown_share"):
            self.assertTrue(m[k] is None or 0 <= m[k] <= 1, (k, m[k]))
        self.assertEqual(m["launches_by_launcher"], {"general-purpose": 1, "claim-audit-dispatcher": 1})

    def test_m3_a_declared_or_second_dispatched_row_without_at_does_not_break_the_report(self):
        rows = [{"v": 1, "seq": 1, "kind": "declared", "claim_id": "c1", "owner": "s:main", "data": {"claim_kind": "other"}},
                {"v": 1, "seq": 2, "at": None, "kind": "dispatched", "claim_id": "c1", "owner": "s:main",
                 "data": {"round": 1, "second": True}},
                {"v": 1, "seq": 3, "at": 5, "kind": "declared", "claim_id": "c2", "owner": "s:main", "data": {"claim_kind": "other"}},
                {"v": 1, "seq": 4, "at": 6, "kind": "dispatched", "claim_id": "c2", "owner": "s:main",
                 "data": {"round": 1, "second": True}}]
        ldir = L.ledger_dir(self.root)
        os.makedirs(ldir)
        with open(os.path.join(ldir, "s.jsonl"), "w") as f:
            f.write("\n")
        orig = CF.L.read_rows
        CF.L.read_rows = lambda root, s: (rows, [])
        try:
            m = CF.compute(self.root, now=100)
        finally:
            CF.L.read_rows = orig
        self.assertEqual(m["declared"], 2)
        self.assertEqual((m["window"]["claims"], m["redispatch_compliance"]), (2, 0.5))   # c1 has no time: not compliant, not a crash


class TestRound18Funnel(unittest.TestCase):
    """Round 18 (R18-C-2): an `unmatched(launcher)` row is a launch call, so the by-launcher count and the unknown share see
    a launch by a non-dispatcher that names no claim."""

    def test_c2_a_launch_by_a_non_dispatcher_that_names_no_claim_is_a_launch_call(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, ".laiath"))
            L.append(root, "s1", "unmatched", None, "s1:a", {"kind": "launcher", "launcher": "unknown", "call": "t1"}, at=1)
            L.append(root, "s1", "unmatched", None, "s1:a", {"kind": "launcher", "launcher": "general-purpose", "call": "t2"}, at=2)
            L.append(root, "s1", "unmatched", None, "s1:a", {"kind": "unknown_id", "call": "t3"}, at=3)        # not a launch
            m = CF.compute(root, now=100000)
            self.assertEqual(m["launches_by_launcher"], {"unknown": 1, "general-purpose": 1})
            self.assertEqual(m["launcher_unknown_share"], 0.5)

    def test_c7_the_operator_commands_of_the_usage_block_use_python(self):
        doc = CF.__doc__
        self.assertIn("  python .laiath/scripts/claim_funnel.py flag", doc)
        self.assertNotIn("python3 .laiath/scripts/claim_funnel.py", doc)


class TestRound19Funnel(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))

    def test_c13_round_two_launches_are_not_in_the_s1_downgrade_rate_and_are_counted_apart(self):
        d = "claim-audit-dispatcher"
        a = L.append(self.root, "s1", "declared", owner="s1:a", data={"claim_kind": "other"}, at=1)["claim_id"]
        L.append(self.root, "s1", "reviewer_launched", a, "s1:a", {"round": 1, "revision": 1, "launcher": d, "vote": True, "call": "t1"}, at=3)
        L.append(self.root, "s1", "unmatched", a, "s1:a", {"kind": "launch_round", "round": 2, "revision": 1, "launcher": d, "call": "t2"}, at=4)
        L.append(self.root, "s1", "unmatched", a, "s1:a", {"kind": "launch_prompt_mismatch", "round": 1, "revision": 1, "launcher": d, "call": "t3"}, at=5)
        m = CF.compute(self.root, now=100000)
        w = m["window"]
        self.assertEqual((w["dispatcher_launches"], w["downgraded_launches"], m["launch_downgrade_rate"]), (2, 1, 0.5))
        self.assertEqual((w["round2_launches"], w["round2_downgraded"]), (1, 1))
        self.assertEqual(m["launches_by_launcher"], {d: 3})                       # still launch calls for the other rates

    def test_c10_the_report_lists_rested_claims_and_fail_open_rows_by_id(self):
        a = L.append(self.root, "s1", "declared", owner="s1:main", data={"claim_kind": "other"}, at=1)["claim_id"]
        b = L.append(self.root, "s1", "declared", owner="s1:main", data={"claim_kind": "other"}, at=2)["claim_id"]
        L.append(self.root, "s1", "dispatched", b, "s1:main", {"round": 1}, at=3)
        L.append(self.root, "s1", "hook_gap", data={"kind": "field_unreadable", "what": "skill_args"}, at=4)
        L.append(self.root, "s1", "bypass", data={"kind": "entry"}, at=5)
        L.append(self.root, "s1", "flag_off", data={"slice": "S1", "source": "file"}, at=6)
        L.append(self.root, "s2", "lock_timeout", data={"attempted": "declared"}, at=7)
        m = CF.compute(self.root, now=100000)
        self.assertEqual(m["rested"], [{"session": "s1", "claim_id": a, "state": "ORPHANED", "cause": "never-dispatched"},
                                       {"session": "s1", "claim_id": b, "state": "ORPHANED", "cause": "no-decision"}])
        self.assertEqual([(r["session"], r["kind"], r["what"]) for r in m["fail_open"]],
                         [("s1", "hook_gap", "field_unreadable:skill_args"), ("s1", "bypass", "entry"), ("s1", "flag_off", "S1"),
                          ("s2", "lock_timeout", "declared")])
        self.assertEqual(b, "c2")

    def test_c4_r20_the_fail_open_view_shows_the_field_and_the_combination_not_only_the_kind(self):
        L.append(self.root, "s1", "hook_gap", data={"kind": "field_unreadable", "what": "agent_type"}, at=1)
        L.append(self.root, "s1", "hook_gap", data={"kind": "combo_unproved", "combo": "main:Agent"}, at=2)
        L.append(self.root, "s1", "hook_gap", data={"kind": "ext_ref_unreadable", "what": "no_ledger"}, at=3)
        L.append(self.root, "s1", "hook_gap", data={"kind": "append_error", "attempted": "declared", "error": "disk"}, at=4)
        m = CF.compute(self.root, now=100000)
        self.assertEqual([r["what"] for r in m["fail_open"]],
                         ["field_unreadable:agent_type", "combo_unproved:main:Agent", "ext_ref_unreadable:no_ledger",
                          "append_error:declared"])


    def _verdicts(self, s, a, rows):
        for i, (verdict, reason, model, *unparsed) in enumerate(rows):
            d = {"round": 1, "revision": 1, "seat": f"x{i}", "verdict": verdict, "prompt_ok": True}
            if reason:
                d["reason"] = reason
            if unparsed and unparsed[0]:
                d["unparsed"] = True
            if model:
                d["model"] = model
            L.append(self.root, s, "verdict", a, "s1:a", d, at=5 + i)

    def test_r1_c7_first_parse_is_overall_and_per_model_and_counts_only_the_structured_unparsed_flag(self):
        """parsed = every verdict row except one the recorder marked `unparsed: true`; the reviewer's own reason
        text (`no-parse` or anything else, an INSUFFICIENT it chose included) never counts; the model of a row without one (or a
        non-string) is `unknown`."""
        a = L.append(self.root, "s1", "declared", owner="s1:a", data={"claim_kind": "other"}, at=1)["claim_id"]
        L.append(self.root, "s1", "dispatched", a, "s1:a", {"round": 1}, at=2)
        self._verdicts("s1", a, [("CONFIRM", None, "m1"), ("INSUFFICIENT", "no-parse", "m1", True), ("INSUFFICIENT", "no-finding", "m2", True),
                                 ("INSUFFICIENT", "no-parse", "m2", True), ("CONFIRM", None, None), ("INSUFFICIENT", "cannot tell", "m3")])
        m = CF.compute(self.root, now=100000)
        self.assertEqual(m["first_parse"], 0.5)                                  # 3 parsed of 6
        self.assertEqual(m["first_parse_by_model"], {"m1": 0.5, "m2": 0.0, "m3": 1.0, "unknown": 1.0})
        # a reviewer who writes the recorder's own reason strings in a section that parsed is not unparsed
        a2 = L.append(self.root, "s2", "declared", owner="s2:a", data={"claim_kind": "other"}, at=1)["claim_id"]
        L.append(self.root, "s2", "dispatched", a2, "s2:a", {"round": 1}, at=2)
        self._verdicts("s2", a2, [("INSUFFICIENT", "no-parse", "m4"), ("INSUFFICIENT", "no-finding", "m4"), ("CONFIRM", "no-parse", "m4")])
        m = CF.compute(self.root, only_session="s2", now=100000)
        self.assertEqual((m["first_parse"], m["s2_counters"]["no_parse"]), (1.0, 0))
        self.assertEqual(m["first_parse_by_model"], {"m4": 1.0})
        self.assertFalse(hasattr(CF, "UNPARSED_REASONS"))
        self.assertEqual(CF.compute(self.root, only_session="none", now=1)["first_parse"], None)

    def test_r1_c14_the_s2_counters(self):
        a = L.append(self.root, "s1", "declared", owner="s1:main", data={"claim_kind": "other"}, at=1)["claim_id"]
        L.append(self.root, "s1", "dispatched", a, "s1:main", {"round": 1}, at=2)
        self._verdicts("s1", a, [("CONFIRM", None, "m1"), ("INSUFFICIENT", "no-parse", "m1", True), ("INSUFFICIENT", "x", "m1")])
        L.append(self.root, "s1", "late_quorum", a, "s1:a", {"round": 1, "revision": 1, "seat": "z", "verdict": "CONFIRM"}, at=9)
        L.append(self.root, "s1", "no_seat", a, "s1:a", {"round": 1, "seat": "__noseat0"}, at=10)
        L.append(self.root, "s1", "reconciled", a, "s1:a", {"agent_id": "g", "outcome": "recovered", "round": 1, "revision": 1}, at=11)
        L.append(self.root, "s1", "reconciled", a, "s1:a", {"outcome": "none_found", "round": 1, "revision": 1}, at=12)
        L.append(self.root, "s1", "orphaned", a, "s1:a", {"cause": "no-decision"}, at=13)
        m = CF.compute(self.root, now=100000)
        c = m["s2_counters"]
        self.assertEqual({k: c[k] for k in ("verdicts", "insufficient", "no_parse", "late_quorum", "no_seat", "reconciled", "orphaned")},
                         {"verdicts": 3, "insufficient": 2, "no_parse": 1, "late_quorum": 1, "no_seat": 1, "reconciled": 2, "orphaned": 1})
        self.assertEqual(m["reconciled_by_outcome"], {"recovered": 1, "none_found": 1})
        self.assertEqual(sorted(c), sorted(["verdicts", "insufficient", "no_parse", "late_quorum", "orphaned", "no_seat", "reconciled",
                                            "round2_derived", "unresolved", "late_verdicts", "closed_quorum", "rounds_to_close"]))
        self.assertEqual((c["round2_derived"], c["unresolved"], c["late_verdicts"]), (1, 0, 0))   # a split round opens round 2
        self.assertEqual({k: v for k, v in CF.compute(self.root, only_session="none", now=1)["s2_counters"].items() if v}, {})

    def test_r1_c14_round2_unresolved_and_late_verdict_counters(self):
        import _claim_fold as F
        T2 = S.const("T2_round_s")
        a = L.append(self.root, "s1", "declared", owner="s1:a", data={"claim_kind": "other"}, at=1)["claim_id"]
        L.append(self.root, "s1", "dispatched", a, "s1:a", {"round": 1}, at=2)
        for i, v in enumerate(("CONFIRM", "INSUFFICIENT", "INSUFFICIENT")):
            L.append(self.root, "s1", "verdict", a, "s1:a", {"round": 1, "revision": 1, "seat": f"x{i}", "verdict": v, "prompt_ok": True}, at=5 + i)
        L.append(self.root, "s1", "verdict", a, "s1:a", {"round": 1, "revision": 9, "seat": "late", "verdict": "CONFIRM", "prompt_ok": True}, at=20)
        rows, _p = L.read_rows(self.root, "s1")
        f = F.fold(rows, 100000)
        m = CF.compute(self.root, now=100000)
        c = m["s2_counters"]
        self.assertEqual(c["round2_derived"], sum(1 for x in f.claims.values() if x.round >= 2))
        self.assertEqual(c["unresolved"], sum(1 for x in f.claims.values() if x.state == "UNRESOLVED"))
        self.assertEqual(c["late_verdicts"], sum(1 for x in f.audit if x[1] == "late_verdict"))
        self.assertGreaterEqual(c["late_verdicts"], 1)
        self.assertEqual(c["round2_derived"], 1)
        self.assertEqual(c["verdicts"], 4)

    def test_r1_c7_replay_names_an_unknown_kind_and_the_known_kinds(self):
        self.assertEqual(CF.REPLAY_KINDS, ("registration", "launch", "record", "hold", "stop", "step", "pass_gate", "integrity"))
        out = CF._replay_one({"name": "x", "kind": "recordd", "ledger": [], "payload": {}, "expect": {}})
        self.assertEqual(len(out), 1)
        self.assertIn("unknown kind 'recordd'", out[0])
        for k in CF.REPLAY_KINDS:
            self.assertIn(k, out[0])
        self.assertNotIn("unknown kind", " ".join(CF._replay_one({"name": "x", "kind": "record", "ledger": [],
                                                                  "payload": {"agent_type": "other", "session_id": "s1"},
                                                                  "expect": {"decision": "none", "rows": []}})))


class TestRecordCorpus(unittest.TestCase):
    """the S2 `record` replay corpus holds one entry per decision row it can express, and of the eight names the plan
    section 6 lists it holds four under their own name (`PLAN`), three under the name of the decision row they replay (`STAND_IN`:
    record-r02, r07 and r10 are the quorum, the unmatched revision and the header without a dispatch) and defers the eighth
    (`DEFERRED`: `verdict-transcript-header-real` is captured from a real canary run, C-S2-1, and is not in the corpus: interface
    errata). R-21 reconcile is a function that reads files, so it has no replay entry: `TestReconcile` owns it."""
    DIR = os.path.join(TESTS_DIR, "fixtures", "claim_audit", "replay")
    PLAN = ("verdict-split-then-round2", "verdict-insufficient", "verdict-late-after-quorum", "verdict-multi-claim")
    STAND_IN = {"verdict-confirm-quorum": "record-r02-quorum", "verdict-unmatched-revision": "record-r07-unmatched-revision",
                "verdict-header-without-dispatch": "record-r10-header-without-dispatch"}
    DEFERRED = ("verdict-transcript-header-real",)
    ROWS = ("r01", "r02", "r04", "r05", "r06", "r07", "r08", "r10", "r11", "r12", "r13", "r15", "r17", "r18", "r19", "r20", "r20b",
            "r22", "r23", "r25", "r26")

    def test_the_corpus_names_and_every_record_entry_replays(self):
        names = os.listdir(self.DIR)
        for n in self.PLAN:
            self.assertIn(n + ".json", names)
        for plan_name, stand_in in self.STAND_IN.items():
            self.assertIn(stand_in + ".json", names, plan_name)
            self.assertNotIn(plan_name + ".json", names)
        for n in self.DEFERRED:
            self.assertNotIn(n + ".json", names)
        self.assertEqual(len(self.PLAN) + len(self.STAND_IN) + len(self.DEFERRED), 8)       # the eight names of plan section 6
        for r in self.ROWS:
            self.assertTrue(any(x.startswith(f"record-{r}-") for x in names), r)
        rep = CF.replay(self.DIR)
        self.assertEqual(rep["mismatches"], [])
        kinds = {json.load(open(os.path.join(self.DIR, n))).get("kind") for n in names}
        self.assertIn("record", kinds)

    def test_a_record_entry_with_a_wrong_expectation_is_a_mismatch(self):
        with open(os.path.join(self.DIR, "verdict-insufficient.json")) as f:
            e = json.load(f)
        e["expect"]["rows"][0][3]["verdict"] = "CONFIRM"
        self.assertTrue(CF._replay_one(e))

    def test_a_long_mismatch_shows_the_differing_span_and_a_short_one_stays_whole(self):
        """two dumps that differ only after character 700 name the differing token in the problem text (the old cut at 600 hid it);
        a short pair is printed whole and unchanged."""
        with open(os.path.join(self.DIR, "hold-corrected-dispositions.json")) as f:
            e = json.load(f)
        full = json.dumps(e["expect"]["rows"], sort_keys=True)
        e["expect"]["rows"][2][3]["dispositions"][3]["ref"] = "DIFFTOKEN"
        offset = next(i for i, (a, b) in enumerate(zip(full, json.dumps(e["expect"]["rows"], sort_keys=True))) if a != b)
        self.assertGreater(offset, 700)                  # positive control: the old `[:600]` cut ends before the first difference
        problems = CF._replay_one(e)
        # HOOK-CHANGE-TRIAGE 2026-11-29 replay-mismatch-span: claim_funnel.py replay mismatch text now shows the first differing span instead of a cut at 600;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: .laiath/scripts/claim_funnel.py _span; action: test added.
        self.assertEqual(len(problems), 1)
        self.assertIn("DIFFTOKEN", problems[0])
        self.assertIn(f"first difference at {offset}", problems[0])
        with open(os.path.join(self.DIR, "verdict-insufficient.json")) as f:
            s = json.load(f)
        s["expect"]["rows"][0][3]["verdict"] = "CONFIRM"
        short = CF._replay_one(s)
        got = json.dumps(json.loads(json.dumps(CF._decide(s)[2])), sort_keys=True)
        # HOOK-CHANGE-TRIAGE 2026-11-29 replay-span-short-whole: claim_funnel.py replay mismatch text keeps a short mismatch whole and cuts a long one to the differing span;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: .laiath/scripts/claim_funnel.py _span, _replay_one; action: test added.
        self.assertEqual(short, ["rows " + got + " expected " + json.dumps(s["expect"]["rows"], sort_keys=True)])
        self.assertEqual(CF._span("abc", "abd"), "abc expected abd")
        self.assertIn("X", CF._span("a" * 900 + "X", "a" * 900 + "Y"))

    def test_r2_c9_the_replay_compares_the_time_of_every_row(self):
        """a spec carries the `at` it is written with (the back-dated `orphaned`, `no_seat` and `round_complete` rows
        of R-20b, R-20 and R-17): the corpus holds it for every row and a different or missing `at` is a mismatch."""
        import copy
        back_dated = 0
        for n in sorted(os.listdir(self.DIR)):
            with open(os.path.join(self.DIR, n)) as f:
                e = json.load(f)
            for row in e["expect"].get("rows", []):
                self.assertEqual(len(row), 5, (n, row))
                self.assertTrue(row[4] is None or isinstance(row[4], (int, float)), (n, row))      # None: stamped when appended
            self.assertEqual(CF._replay_one(copy.deepcopy(e)), [], n)
            for i, row in enumerate(e["expect"].get("rows", [])):
                bad = copy.deepcopy(e)
                bad["expect"]["rows"][i][4] = 1.5 if row[4] is None else row[4] + 1.5
                self.assertTrue(CF._replay_one(bad), (n, i, "a shifted at must not replay"))
                bad = copy.deepcopy(e)
                del bad["expect"]["rows"][i][4]
                self.assertTrue(CF._replay_one(bad), (n, i, "a row without at must not replay"))
                if "now" in e and row[4] is not None and row[4] != e["now"]:
                    back_dated += 1
        self.assertGreaterEqual(back_dated, 3)


class TestFlagReason(unittest.TestCase):
    """`flag <slice> --minutes N --reason R`: the reason text is no slice and no usage error, and the file written is the one the same call without it writes."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))
        self.path = os.path.join(self.root, ".laiath", ".claim-gates-off")

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = CF.main(argv + ["--root", self.root])
        return rc, out.getvalue(), err.getvalue()

    def _slices(self):
        with open(self.path) as f:
            return [ln.split(":")[0] for ln in f.read().split()]

    def test_reason_and_its_value_are_skipped_by_the_positional_parse(self):
        rc, _out, err = self._run(["flag", "S2", "--minutes", "30", "--reason", "the claim gate blocks the push of the task"])
        self.assertEqual((rc, err), (0, ""))
        self.assertEqual(self._slices(), ["S2"])

    def test_the_file_with_a_reason_is_the_file_without_one(self):
        self._run(["flag", "S3", "--minutes", "30"])
        with open(self.path) as f:
            without = [ln.split(":")[0] for ln in f.read().split()]
        os.remove(self.path)
        self._run(["flag", "S3", "--minutes", "30", "--reason", "why it is needed"])
        self.assertEqual(self._slices(), without)

    def test_reason_before_the_slice_and_a_star_slice(self):
        rc, _out, _err = self._run(["flag", "--reason", "an unlisted reason text", "*"])
        self.assertEqual(rc, 0)
        self.assertEqual(self._slices(), ["*"])

    def test_minutes_zero_negative_or_not_a_number_is_refused_and_writes_nothing(self):
        # HOOK-CHANGE-TRIAGE 2026-11-27 hook-message-contract: claim_funnel.py flag now refuses --minutes 0, a negative, a non-integer and the --minutes=N form out of range;
        # failure was "--minutes=0 was ignored and wrote a 60-minute switch, and abc ended in a raw int() message"; verdict: HOOK-WRONG;
        # evidence: the headless guard refuses the same values with the same first line (test_headless_goal_guard.py); action: script fixed, test added.
        for value in ("0", "-5", "abc", "", "241"):
            for argv in (["--minutes", value], ["--minutes=" + value]):
                with self.subTest(argv=argv):
                    rc, out, err = self._run(["flag", "S2"] + argv)
                    self.assertEqual((rc, out), (2, ""))
                    self.assertIn("--minutes must be 1..240 (one window is at most 240 minutes)\nNEXT: call flag again", err)
                    self.assertFalse(os.path.exists(self.path))
        # HOOK-CHANGE-TRIAGE 2026-11-27 hook-message-contract: a valid --minutes=7 still writes one S2 row; verdict: HOOK-WRONG (kept as the contract: the script is fixed if it breaks it);
        # evidence: the refusal loop above; action: test added.
        rc, _out, _err = self._run(["flag", "S2", "--minutes=7"])
        self.assertEqual(rc, 0)
        self.assertEqual(self._slices(), ["S2"])

    def test_flag_off_skips_the_reason_too(self):
        self._run(["flag", "S2", "--minutes", "30"])
        rc, _out, _err = self._run(["flag", "off", "S2", "--reason", "work done"])
        self.assertEqual(rc, 0)
        self.assertFalse(os.path.exists(self.path))

    def test_a_reason_alone_is_still_a_usage_error_and_the_usage_lists_it(self):
        rc, _out, err = self._run(["flag", "--reason", "only a reason"])
        self.assertEqual(rc, 2)
        self.assertIn("[--reason R]", err)
        self.assertFalse(os.path.exists(self.path))
        self.assertIn("[--reason R]", CF.USAGE)

    def test_two_slice_words_stay_a_usage_error(self):
        rc, _out, _err = self._run(["flag", "S1", "S2", "--reason", "x"])
        self.assertEqual(rc, 2)


class TestHandbackAnnotations(unittest.TestCase):
    """`handback-annotations <events file|dir|session id>`: the counts of the `claim.handback_annotated` rows of a telemetry events file."""

    ROWS = [
        {"event_name": "claim.handback_annotated", "session_id": "s1", "event": "PostToolUse", "agent_id": "a1", "owner_found": False, "state_counts": {}, "tool_name": "Agent", "cause": "async_launched"},
        {"event_name": "claim.handback_annotated", "session_id": "s1", "event": "PostToolUse", "agent_id": "a1", "owner_found": True, "state_counts": {"PASS": 1, "FAIL": 1}, "tool_name": "Agent", "cause": "owner_found"},
        {"event_name": "claim.handback_annotated", "session_id": "s1", "event": "PostToolUse", "agent_id": "a2", "owner_found": True, "state_counts": {"FAIL": 1}, "tool_name": "SubagentHandback", "cause": "owner_found"},
        {"event_name": "claim.handback_annotated", "session_id": "s1", "event": "UserPromptSubmit", "agent_id": "a1", "owner_found": True, "state_counts": {"PASS": 1}, "tool_name": None, "cause": "owner_found"},
        {"event_name": "claim.handback_annotated", "session_id": "s1", "event": "UserPromptSubmit", "agent_id": None, "owner_found": False, "state_counts": {}, "tool_name": None, "cause": "no_from_header"},
    ]

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        self.tel = os.path.join(self.root, ".laiath", "telemetry")
        os.makedirs(self.tel)
        self.path = os.path.join(self.tel, "events.ndjson")

    def _write(self, rows, extra_lines=()):
        with open(self.path, "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            for ln in extra_lines:
                fh.write(ln + "\n")

    def _run(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = CF.main(argv + ["--root", self.root])
        return rc, out.getvalue(), err.getvalue()

    def test_five_rows_are_counted_field_by_field(self):
        # HOOK-CHANGE-TRIAGE 2026-11-29 handback-annotations-view: claim_funnel.py handback-annotations added; failure was "none (new coverage)"; verdict: ADDED;
        # evidence: claim-handback-ledger.py:155-170 (the row fields counted); action: test added, each count asserted on a five-row fixture.
        self._write(self.ROWS)
        rc, out, err = self._run(["handback-annotations", self.path])
        self.assertEqual((rc, err), (0, ""))
        res = json.loads(out)
        self.assertEqual(res["rows"], 5)
        self.assertEqual(res["by_event"], {"PostToolUse": 3, "UserPromptSubmit": 2})
        self.assertEqual(res["owner_found_true"], 3)
        self.assertEqual(res["state_counts_nonempty"], 3)
        self.assertEqual(res["subagent_handback_rows"], 1)
        self.assertEqual(res["newest"], self.ROWS[3:])
        self.assertEqual(sorted(res), ["by_event", "newest", "owner_found_true", "rows", "state_counts_nonempty", "subagent_handback_rows"])

    def test_other_events_junk_lines_and_other_sessions_are_not_counted(self):
        # HOOK-CHANGE-TRIAGE 2026-11-29 handback-annotations-view: positive control of the five-row test: rows the view must not count are added and the counts must not move;
        # failure was "none (new coverage)"; verdict: ADDED; evidence: claim_funnel.py handback_annotations (event_name and session filter); action: test added.
        other = dict(self.ROWS[2], session_id="s2")
        self._write(self.ROWS + [other], extra_lines=["not json", json.dumps({"event_name": "hook.error", "tool_name": "SubagentHandback", "owner_found": True})])
        res = json.loads(self._run(["handback-annotations", self.path])[1])
        self.assertEqual((res["rows"], res["subagent_handback_rows"]), (6, 2))      # the file view keeps every session; hook.error and the junk line are out
        rc, out, _err = self._run(["handback-annotations", "s1"])                   # a session id reads the telemetry file and keeps that session
        res = json.loads(out)
        self.assertEqual((rc, res["rows"], res["subagent_handback_rows"], res["owner_found_true"]), (0, 5, 1, 3))
        self.assertEqual(json.loads(self._run(["handback-annotations", self.tel])[1])["rows"], 6)     # a directory reads its events.ndjson

    def test_a_missing_file_is_exit_2_and_an_empty_one_is_zero_counts(self):
        # HOOK-CHANGE-TRIAGE 2026-11-29 handback-annotations-view: exit contract of handback-annotations (2 missing, 0 readable); failure was "none (new coverage)"; verdict: ADDED;
        # evidence: claim_funnel.py main (handback-annotations branch); action: test added.
        rc, out, err = self._run(["handback-annotations", os.path.join(self.root, "nope.ndjson")])
        self.assertEqual((rc, out), (2, ""))
        self.assertIn("handback-annotations", err)
        out2, err2 = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out2), contextlib.redirect_stderr(err2):
            rc2 = CF.main(["handback-annotations", "s9", "--root", os.path.join(self.root, "no-such-root")])      # a session id with no telemetry file
        self.assertEqual((rc2, out2.getvalue()), (2, ""))
        self.assertEqual(self._run(["handback-annotations"])[0], 2)                  # no argument
        # HOOK-CHANGE-TRIAGE 2026-11-29 handback-annotations-view: the empty-file and usage assertions below belong to the same new exit-contract test; failure was "none (new coverage)"; verdict: ADDED;
        # evidence: claim_funnel.py main (handback-annotations branch) and CF.USAGE; action: test added.
        self._write([])
        rc, out, _err = self._run(["handback-annotations", self.path])
        self.assertEqual(rc, 0)
        res = json.loads(out)
        self.assertEqual((res["rows"], res["newest"], res["by_event"]), (0, [], {}))
        self.assertIn("handback-annotations", CF.USAGE)


if __name__ == "__main__":
    unittest.main(verbosity=2)
