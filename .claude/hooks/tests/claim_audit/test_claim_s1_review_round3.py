#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
S1 code review round 3 (fix pass 3): one test per code row, each failing with its fix reverted (fix-pass-3-report.json).

R3-X-1  claim_funnel `replay` and `_lines` read through the bounded regular-file reader (FIFO: no hang)
R3-X-2  claim_funnel kill-switch writers never follow a symlink or a FIFO (tmp file renamed over the path)
R3-X-3  a non-finite number read from a file (spool `ts`, row `at`) is never used
R3-X-4  the hook-error log is bounded on append, not only on read
R3-Y-1  a supersede of another agent's PASS by main writes the OLD owner on the pass_superseded row
R3-Y-2  duplicate check ignores closed claims; ext_ref lineage cap defaults to the cap
R3-Y-3  a spool write that fails is never silent: take_failures and a visible HOOK-ERROR

Run with:
    python3 -I .claude/hooks/tests/claim_audit/test_claim_s1_review_round3.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_s1_review_round3.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for p in (HERE, TESTS_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _hook_errors as HE  # noqa: E402
from test_claim_gate_decision import Led, OWNER, decide, entry, kinds, passed, skill  # noqa: E402
from test_claim_s1_review_round2 import HookCase, reg_payload  # noqa: E402

FUNNEL = os.path.join(REPO_ROOT, ".laiath", "scripts", "claim_funnel.py")
OBSERVER = os.path.join(HOOKS_DIR, "claim-write-observer.py")
HANG_S = 12


def run_funnel(*args):
    try:
        r = subprocess.run([sys.executable, "-I", FUNNEL, *args], capture_output=True, timeout=HANG_S)
    except subprocess.TimeoutExpired:
        raise AssertionError("claim_funnel hung on a special file (killed after %d s)" % HANG_S)
    return r.returncode, r.stdout.decode(), r.stderr.decode()


class TestX1FunnelReaders(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.d = self._td.name

    def test_replay_over_a_fifo_entry_is_one_mismatch_and_no_hang(self):
        os.mkfifo(os.path.join(self.d, "pipe.json"))
        code, out, _err = run_funnel("replay", self.d)
        self.assertEqual(code, 1)
        rep = json.loads(out)
        self.assertEqual([m["name"] for m in rep["mismatches"]], ["pipe.json"])

    def test_kill_switch_file_that_is_a_fifo_is_refused_by_flag_and_never_read_as_empty(self):
        os.makedirs(os.path.join(self.d, ".laiath"))
        p = os.path.join(self.d, ".laiath", ".claim-gates-off")
        os.mkfifo(p)
        code, _out, err = run_funnel("flag", "S1", "--root", self.d)
        self.assertEqual(code, 2)
        self.assertIn("claim_funnel flag", err)
        self.assertTrue(os.path.exists(p) and not os.path.isfile(p))                  # still the FIFO, nothing written
        code, _out, _err = run_funnel("flag", "off", "S1", "--root", self.d)
        self.assertEqual(code, 2)


class TestX2FunnelWriters(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.d = self._td.name
        os.makedirs(os.path.join(self.d, ".laiath"))
        self.p = os.path.join(self.d, ".laiath", ".claim-gates-off")
        self.other = os.path.join(self.d, "elsewhere.txt")
        with open(self.other, "w", encoding="utf-8") as f:
            f.write("S0:9999999999\nS1:9999999999\n")
        os.symlink(self.other, self.p)

    def test_flag_replaces_a_symlink_and_never_writes_through_it(self):
        code, _out, _err = run_funnel("flag", "S1", "--minutes", "5", "--root", self.d)
        self.assertEqual(code, 0)
        self.assertFalse(os.path.islink(self.p))
        with open(self.other, encoding="utf-8") as f:
            self.assertEqual(f.read(), "S0:9999999999\nS1:9999999999\n")                # the target is untouched

    def test_flag_off_of_one_slice_replaces_a_symlink_and_never_writes_through_it(self):
        code, _out, _err = run_funnel("flag", "off", "S1", "--root", self.d)
        self.assertEqual(code, 0)
        self.assertFalse(os.path.islink(self.p))
        with open(self.other, encoding="utf-8") as f:
            self.assertEqual(f.read(), "S0:9999999999\nS1:9999999999\n")
        with open(self.p, encoding="utf-8") as f:
            self.assertEqual(f.read(), "S0:9999999999\n")


class TestX3NonFinite(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name

    def test_a_spool_line_with_a_non_finite_ts_is_mirrored_with_the_write_time(self):
        os.makedirs(L.ledger_dir(self.root))
        with open(os.path.join(L.ledger_dir(self.root), "gaps.jsonl"), "w", encoding="utf-8") as f:
            f.write('{"ts": Infinity, "session": "s1", "kind": "lock_timeout"}\n'
                    '{"ts": NaN, "session": "s1", "kind": "append_error", "attempted": "x"}\n'
                    '{"ts": -Infinity, "session": "s1", "kind": "append_error", "attempted": "y"}\n')
        errs = []
        _r, written = L.transact(self.root, "s1", lambda rows, fold: (1, []), errors=errs)
        self.assertEqual(errs, [])
        self.assertEqual(len(written), 3)
        for row in written:
            self.assertTrue(row["at"] == row["at"] and abs(row["at"]) != float("inf"), row)

    def test_a_row_with_a_non_finite_at_is_malformed_never_applied(self):
        for at in (float("inf"), float("-inf"), float("nan")):
            self.assertEqual(F.row_problem({"kind": "declared", "at": at}), "malformed_row")
        self.assertIsNone(F.row_problem({"kind": "declared", "at": 5.5}))
        f = F.fold([{"seq": 1, "kind": "declared", "claim_id": "c1", "owner": OWNER, "at": float("inf"),
                     "data": {"text": "t", "evidence": [], "claim_kind": "other", "label": "l1"}}], 1100.0)
        self.assertEqual(f.claims, {})
        self.assertEqual(f.problems, ["malformed_row:seq1"])


class TestX4HookErrorLogBound(unittest.TestCase):
    def test_a_full_log_refuses_the_record_and_stops_growing(self):
        with tempfile.TemporaryDirectory() as d:
            log = os.path.join(d, "log.jsonl")
            old = HE._LOG_MAX
            HE._LOG_MAX = 600
            try:
                os.environ["LAIATH_HOOK_ERROR_LOG"] = log
                for _ in range(20):
                    rec = HE.record_hook_error("h", ValueError("x"), None, "open")
                size = os.path.getsize(log)
                self.assertLess(size, 600 + 1500)                                    # the bound plus one record at most
                self.assertIn("full", rec.get("_record_failed", ""))
                self.assertEqual(HE._visible(rec["count"]) or bool(rec.get("_record_failed")), True)
                HE.record_hook_error("h", ValueError("x"), None, "open")
                self.assertEqual(os.path.getsize(log), size)                         # nothing more is written
            finally:
                HE._LOG_MAX = old
                os.environ.pop("LAIATH_HOOK_ERROR_LOG", None)


class TestY1Y2SurvivingMutants(unittest.TestCase):
    def test_y1_main_superseding_another_agents_pass_writes_the_old_owner_on_pass_superseded(self):
        other = passed(Led().declare("c1", "l1", owner="s1:agent-x"))
        sup = dict(label="l9", claim="follow-up", supersedes="c1", reason_pass_wrong="was wrong")
        r, specs = decide(skill([entry(**sup)]), other)
        self.assertEqual(r["kind"], "superseded")
        row = next(s for s in specs if s[0] == "pass_superseded")
        self.assertEqual((row[1], row[2], row[3]), ("c1", "s1:agent-x", {"by": next(s for s in specs if s[0] == "declared")[1]}))
        self.assertNotEqual(row[2], OWNER)

    def test_y2a_a_closed_claim_with_the_same_text_and_evidence_is_no_duplicate(self):
        led = passed(Led().declare())                                              # c1 is a PASS (closed & judged)
        r, specs = decide(skill([entry(label="l2")]), led)                         # same text and evidence, a fresh label -> not_material
        self.assertEqual((r["kind"], kinds(specs)), ("not_material", ["reg_denied"]))
        wd = Led().declare().add("withdrawn", "c1", reason="withdrawn before review")   # closed & never judged -> allowed
        r2, specs2 = decide(skill([entry(label="l2")]), wd)
        self.assertEqual((r2["kind"], kinds(specs2)), ("registered", ["declared"]))

    def test_y2b_an_ext_ref_inherit_without_lineage_len_is_at_the_lineage_cap(self):
        other = passed(Led().declare("c1", "o1", owner="o:main"))
        of = other.fold()
        ext = {"o:c1": (of.dossier("c1"), {}, None)}
        r, specs = decide(skill([entry(ext_ref="o:c1", reason_pass_wrong="the old claim was wrong")]), ext=ext)
        self.assertEqual((r["kind"], kinds(specs)), ("lineage_cap", ["lineage_cap"]))


class TestY3SpoolFailureIsNotSilent(unittest.TestCase):
    """Every `_gap` call site, with gaps.jsonl a FIFO: the write fails and the failure is remembered."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(L.ledger_dir(self.root))
        os.mkfifo(os.path.join(L.ledger_dir(self.root), "gaps.jsonl"))
        L.take_failures()

    def tearDown(self):
        L.take_failures()

    def lost(self):
        out = L.take_failures()
        self.assertTrue(out, "the failed spool write left no trace")
        self.assertIsInstance(out[0], L.GapNotRecorded)
        return out

    def test_unreadable_session_id(self):
        L.unreadable(self.root, None, "session_id")
        self.lost()

    def test_append_with_no_session(self):
        self.assertIsNone(L.append(self.root, None, "declared"))
        self.lost()

    def test_append_lock_timeout(self):
        with L._Lock(os.path.join(L.ledger_dir(self.root), "s1.lock"), 1):
            self.assertIsNone(L.append(self.root, "s1", "declared", wait=0.1))
        self.lost()

    def test_append_error(self):
        os.mkfifo(L.ledger_path(self.root, "s1"))
        self.assertIsNone(L.append(self.root, "s1", "declared", wait=0.5))
        self.lost()

    def test_transact_nested(self):
        def inner(rows, fold):
            self.assertEqual(L.transact(self.root, "s1", lambda r, f: (1, []), wait=0.1), (None, None))
            return 1, []
        L.transact(self.root, "s1", inner)
        self.lost()

    def test_transact_lock_timeout(self):
        with L._Lock(os.path.join(L.ledger_dir(self.root), "s1.lock"), 1):
            self.assertEqual(L.transact(self.root, "s1", lambda r, f: (1, []), wait=0.1), (None, None))
        self.lost()

    def test_transact_fail_open(self):
        errs = []

        def boom(rows, fold):
            raise RuntimeError("decide failed")
        self.assertEqual(L.transact(self.root, "s1", boom, errors=errs), (None, None))
        self.assertEqual(len(errs), 1)
        self.lost()

    def test_drain_restore_that_cannot_put_the_lines_back_is_remembered(self):
        gp = os.path.join(L.ledger_dir(self.root), "gaps.jsonl")
        os.unlink(gp)
        with open(gp, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ts": 5, "session": "s1", "kind": "lock_timeout"}) + "\n")
        _specs, restore = L._drain(self.root, "s1", [], [])
        self.assertFalse(os.path.exists(gp))                                       # the spool was taken
        os.mkfifo(gp)                                                              # and the way back is blocked
        restore()
        self.lost()

    def test_drain_put_back_that_fails_is_remembered(self):
        gp = os.path.join(L.ledger_dir(self.root), "gaps.jsonl")
        os.unlink(gp)
        with open(gp, "w", encoding="utf-8") as f:
            f.write(json.dumps({"ts": 5, "session": "s1", "kind": "lock_timeout"}) + "\n")
        real_replace, real_read, calls = os.replace, L.IO.read_text, []

        def replace(a, b):
            calls.append(a)
            if len(calls) > 1:
                raise OSError("put back refused")
            return real_replace(a, b)

        def read(path, n):
            if ".drain" in str(path):
                raise OSError("read refused")
            return real_read(path, n)
        os.replace, L.IO.read_text = replace, read
        try:
            L._drain(self.root, "s1", [], [])
        finally:
            os.replace, L.IO.read_text = real_replace, real_read
        self.lost()

    def test_a_writable_spool_leaves_no_failure(self):
        os.unlink(os.path.join(L.ledger_dir(self.root), "gaps.jsonl"))
        L.unreadable(self.root, None, "session_id")
        self.assertEqual(L.take_failures(), [])


class TestY3Hooks(HookCase):
    def setUp(self):
        super().setUp()
        d = L.ledger_dir(self.root)
        os.makedirs(d)
        os.mkfifo(os.path.join(d, "gaps.jsonl"))

    def test_dispatch_gate_unreadable_session_id_with_a_fifo_spool_is_a_visible_hook_error(self):
        bad = {"session_id": [1], "tool_use_id": "t1", "tool_name": "Skill",
               "tool_input": {"skill": "claim-audit", "args": "[]"}}
        out = self.run_hook(bad)
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(out, "")
        self.assertEqual(len(self.records()), 1)

    def test_dispatch_gate_unreadable_session_id_with_a_full_spool_is_a_visible_hook_error(self):
        os.unlink(os.path.join(L.ledger_dir(self.root), "gaps.jsonl"))
        with open(os.path.join(L.ledger_dir(self.root), "gaps.jsonl"), "w", encoding="utf-8") as f:
            f.write("x" * (L.GAPS_MAX_BYTES + 10))
        bad = {"session_id": [1], "tool_use_id": "t1", "tool_name": "Skill",
               "tool_input": {"skill": "claim-audit", "args": "[]"}}
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "'HOOK-ERROR claim-dispatch-gate' not found in ''"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(self.run_hook(bad), "")
        self.assertEqual([(r["hook"], r["mode"]) for r in self.records()], [("claim-dispatch-gate", "open")])   # the full spool is in the fault log

    def test_dispatch_gate_registration_still_denies_over_a_fifo_spool(self):
        out = json.loads(self.run_hook(reg_payload()))
        self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")

    def hold_lock(self, name):
        return L._Lock(os.path.join(L.ledger_dir(self.root), name + ".lock"), 1)

    def test_dispatch_gate_lock_timeout_with_a_fifo_spool_is_a_visible_hook_error(self):
        with self.hold_lock("s1"):
            out = self.run_hook(reg_payload())
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "'HOOK-ERROR claim-dispatch-gate' not found in ''"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(out, "")
        self.assertEqual([(r["hook"], r["mode"]) for r in self.records()], [("claim-dispatch-gate", "open")])   # the lock timeout is in the fault log

    def test_write_observer_lock_timeout_with_a_fifo_spool_is_a_visible_hook_error(self):
        with self.hold_lock("s1"):
            out = self.run_observer({"session_id": "s1", "tool_name": "Bash",
                                     "tool_input": {"command": "rm .laiath/.claim-ledger/x"}})
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "'HOOK-ERROR claim-write-observer' not found in ''"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(out, "")
        self.assertEqual([(r["hook"], r["mode"]) for r in self.records()], [("claim-write-observer", "open")])

    def run_observer(self, payload=None, raw=None):
        e = {k: v for k, v in os.environ.items() if k not in ("CLAIM_GATE_BYPASS", "CLAUDE_PROJECT_DIR")}
        e["CLAUDE_PROJECT_DIR"] = self.root
        e["LAIATH_HOOK_ERROR_LOG"] = self.log
        try:
            r = subprocess.run([sys.executable, "-I", "-S", OBSERVER],
                               input=(raw if raw is not None else json.dumps(payload)).encode(),
                               capture_output=True, env=e, timeout=HANG_S)
        except subprocess.TimeoutExpired:
            self.fail("the observer hung")
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        return r.stdout.decode()

    def test_write_observer_unreadable_session_id_with_a_fifo_spool_is_a_visible_hook_error(self):
        out = self.run_observer({"session_id": [1], "tool_name": "Bash", "tool_input": {"command": "rm .laiath/.claim-ledger/x"}})
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "'HOOK-ERROR claim-write-observer' not found in ''"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(out, "")
        self.assertEqual([(r["hook"], r["mode"]) for r in self.records()], [("claim-write-observer", "open")])

    def test_write_observer_non_object_body_is_a_visible_hook_error(self):
        for raw in ("[1]", "null", "5"):
            if os.path.exists(self.log):
                os.unlink(self.log)                      # the visible signal is rate limited per key: count 1 only
            # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
            # failure was "'HOOK-ERROR claim-write-observer' not found in ''"; verdict: TEST-WRONG;
            # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
            self.assertEqual(self.run_observer(raw=raw), "", raw)
            self.assertEqual([(r["hook"], r["mode"]) for r in self.records()], [("claim-write-observer", "open")], raw)


if __name__ == "__main__":
    unittest.main(verbosity=2)
