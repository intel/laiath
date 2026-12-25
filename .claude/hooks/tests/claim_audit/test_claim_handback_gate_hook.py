#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
claim-handback-gate.py as the harness runs it (`python -I -S`, PreToolUse payload of SubagentHandback on stdin, exit 0): the deny JSON and
its ledger row, silent allow for every non-author caller, the once-per-owner canary event, fail open on garbage input and a held lock
. Every subprocess runs with cwd and CLAUDE_PROJECT_DIR = a temp root.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_handback_gate_hook.py
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

try:  # POSIX
    import fcntl
except ImportError:  # Windows: msvcrt byte-range lock, as _claim_ledger.py does
    fcntl = None
    import msvcrt
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "claim-handback-gate.py")
OWNER = "s1:a1"
FINDING = {"scope": "core", "impact": "part", "cost": "S"}
EVENT = "claim.handback_gate_checked"


class HookCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath", "telemetry"))
        self.errlog = os.path.join(self.root, "hook-errors.jsonl")
        self.t0 = time.time() - 100

    # ---- ledger fixtures
    def add(self, kind, cid, at, data, owner=OWNER):
        L.append(self.root, "s1", kind, cid, owner, data, at=at)

    def pending(self, cid="c1"):
        self.add("declared", cid, self.t0, {"text": "the cache is bounded", "evidence": ["cmd:pytest -q"], "claim_kind": "other", "label": cid})
        self.add("dispatched", cid, self.t0 + 1, {"round": 1})
        self.add("reviewer_launched", cid, self.t0 + 1, {"round": 1, "revision": 1, "launcher": "claim-audit-dispatcher", "vote": True})

    def passed(self, cid="c1"):
        self.pending(cid)
        for i in range(2):
            self.add("verdict", cid, self.t0 + 2 + i, {"round": 1, "revision": 1, "seat": f"s{i}", "verdict": "CONFIRM", "prompt_ok": True})

    # ---- running the hook
    def payload(self, **kw):
        p = {"session_id": "s1", "hook_event_name": "PreToolUse", "tool_name": "SubagentHandback", "agent_type": "plan",
             "agent_id": "a1", "cwd": self.root, "tool_input": {"message": "All done, nothing else to add."}}
        p.update(kw)
        return p

    def env(self, extra=None):
        e = {k: v for k, v in os.environ.items() if k not in ("CLAIM_GATE_BYPASS", "CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT",
                                                                 "LAIATH_HOOK_TEST_CHECKOUT")}
        e["CLAUDE_PROJECT_DIR"] = self.root
        e["LAIATH_HOOK_ERROR_LOG"] = self.errlog
        e.update(extra or {})
        return e

    def run_hook(self, payload=None, env=None, raw=None, timeout=30):
        data = raw if raw is not None else json.dumps(payload)
        r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=data.encode() if isinstance(data, str) else data,
                           capture_output=True, env=self.env(env), timeout=timeout)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        self.assertNotIn("Traceback", r.stderr.decode())
        return r.stdout.decode()

    def rows(self):
        return L.read_rows(self.root, "s1")[0]

    def kinds(self):
        return [r["kind"] for r in self.rows()]

    def events(self):
        out = []
        ep = os.path.join(self.root, ".laiath", "telemetry", "events.ndjson")
        if os.path.isfile(ep):
            with open(ep, encoding="utf-8") as f:
                out = [json.loads(x) for x in f if x.strip()]
        return [e for e in out if e.get("event_name") == EVENT]

    def errors(self):
        if not os.path.isfile(self.errlog):
            return []
        with open(self.errlog, encoding="utf-8") as f:
            return [x for x in f if x.strip()]

    def assert_deny(self, out):
        obj = json.loads(out)
        self.assertEqual(list(obj), ["hookSpecificOutput"], out)
        h = obj["hookSpecificOutput"]
        self.assertEqual(h["hookEventName"], "PreToolUse")
        self.assertEqual(h["permissionDecision"], "deny")
        self.assertNotIn("additionalContext", out)
        return h["permissionDecisionReason"]

    def only_hook_error_output(self, out):
        if out:
            obj = json.loads(out)
            self.assertNotIn("permissionDecision", json.dumps(obj), out)
            self.assertIn("HOOK-ERROR", obj.get("systemMessage", ""), out)


class TestDeny(HookCase):
    def test_deny_an_own_pending_claim_prints_the_deny_json_and_appends_one_row(self):
        self.pending()
        n = len(self.rows())
        reason = self.assert_deny(self.run_hook(self.payload()))
        self.assertIn("c1", reason)
        self.assertEqual(self.kinds().count("handback_denied"), 1)
        self.assertEqual(len(self.rows()), n + 1)
        row = self.rows()[-1]
        self.assertEqual((row["kind"], row["owner"], row["data"]["ids"]), ("handback_denied", OWNER, ["c1"]))

    def test_deny_ceiling_allows_after_the_bound_with_a_gap_row(self):
        self.pending()
        self.assert_deny(self.run_hook(self.payload()))
        for _ in range(8):
            out = self.run_hook(self.payload())
            if not out:
                break
            self.assert_deny(out)
        else:
            self.fail("the C10 bound never allowed the call")
        self.assertIn("handback_gate_ceiling", json.dumps(self.rows()))


class TestAllow(HookCase):
    def test_allow_every_caller_kind_prints_nothing_and_appends_nothing(self):
        self.pending()
        n = len(self.rows())
        main_p = self.payload()
        for k in ("agent_id", "agent_type"):
            main_p.pop(k)
        cases = {
            "main payload": main_p,
            "main with agent_type only": self.payload(agent_id=None),
            "reviewer": self.payload(agent_type="claim-reviewer"),
            "no sidechain fields": {"session_id": "s1", "tool_name": "SubagentHandback", "cwd": self.root, "tool_input": {"message": "x"}},
            "other tool": self.payload(tool_name="Read"),
        }
        for name, p in cases.items():
            with self.subTest(name):
                self.assertEqual(self.run_hook(p), "")
        self.assertEqual(len(self.rows()), n)

    def test_allow_an_author_with_only_passed_claims(self):
        self.passed()
        n = len(self.rows())
        self.assertEqual(self.run_hook(self.payload()), "")
        self.assertEqual(len(self.rows()), n)

    def test_allow_an_author_with_an_empty_ledger(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: verdict: TEST-WRONG. An author hand-back with zero claims is denied (`handback_open`), no longer allowed.
        out = self.run_hook(self.payload())
        self.assertIn("handback_open", out)
        self.assertIn("you registered no claim", out)

    def test_allow_with_the_kill_switch_s3(self):
        self.pending()
        env = {"CLAIM_GATE_BYPASS": f"S3:{int(time.time()) + 600}"}
        self.assertEqual(self.run_hook(self.payload(), env=env), "")
        self.assertEqual(self.kinds().count("handback_denied"), 0)
        self.assert_deny(self.run_hook(self.payload(), env={"CLAIM_GATE_BYPASS": f"S1:{int(time.time()) + 600}"}))   # another slice: still denied


class TestCanary(HookCase):
    def test_canary_event_is_appended_once_per_owner_for_two_calls(self):
        self.passed()
        self.run_hook(self.payload())
        self.run_hook(self.payload())
        ev = self.events()
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["data"], {"agent_type": "plan"})
        self.run_hook(self.payload(agent_id="a2"))
        self.assertEqual(len(self.events()), 2)

    def test_canary_is_not_written_for_a_non_author_caller(self):
        self.run_hook(self.payload(agent_type="claim-reviewer"))
        self.run_hook(self.payload(agent_id=None))
        self.assertEqual(self.events(), [])

    def test_canary_write_failure_leaves_the_decision_unchanged(self):
        self.pending()
        tel = os.path.join(self.root, ".laiath", "telemetry")
        ev = os.path.join(tel, "events.ndjson")
        if os.path.isfile(ev):                                           # the fixture's own ledger appends already created the file
            os.remove(ev)
        os.makedirs(ev)                                                  # a directory where the file goes: the append fails
        self.assert_deny(self.run_hook(self.payload()))
        self.assertEqual(self.kinds().count("handback_denied"), 1)


class TestFailOpen(HookCase):
    def test_failopen_malformed_and_empty_stdin(self):
        self.pending()
        for name, raw in (("garbage", "{not json"), ("empty", ""), ("list", "[1, 2]")):
            with self.subTest(name):
                out = self.run_hook(raw=raw)
                self.only_hook_error_output(out)
        self.assertGreaterEqual(len(self.errors()), 1)
        self.assertEqual(self.kinds().count("handback_denied"), 0)

    def test_failopen_a_lock_held_past_the_timeout(self):
        self.pending()
        n = len(self.rows())
        lock = os.path.join(L.ledger_dir(self.root), "s1.lock")
        fd = os.open(lock, os.O_CREAT | os.O_RDWR)
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_EX)
            else:
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            t = time.time()
            out = self.run_hook(self.payload())
            self.assertLess(time.time() - t, 12)
        finally:
            os.close(fd)
        self.only_hook_error_output(out)
        self.assertEqual(len(self.rows()), n)
        self.assertGreaterEqual(len(self.errors()), 1)                    # the hook_error row of the open exit

    def test_failopen_an_unreadable_root_and_a_bad_session(self):
        missing = os.path.join(self.root, "no-such-dir")
        for name, p, env in (("root", self.payload(cwd=missing), {"CLAUDE_PROJECT_DIR": missing}),
                             ("session", self.payload(session_id=None), None)):
            with self.subTest(name):
                out = self.run_hook(p, env=env)
                if out:
                    self.assertNotIn("permissionDecision", out)
        self.assertEqual(self.kinds().count("handback_denied"), 0)


class TestHandbackLockWait(HookCase):
    """The gate waits `HANDBACK_LOCK_WAIT_S` for the ledger lock, longer than the shared `lock_wait_s`, as
    `test_verdict_recorder_lock_wait.py` pins for the recorder."""

    @staticmethod
    def _gate():
        spec = importlib.util.spec_from_file_location("claim_handback_gate_under_test", HOOK)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_wait_exceeds_shared_lock_wait_and_fits_the_hook_timeout(self):
        # HOOK-CHANGE-TRIAGE 2026-11-29 handback-lock-wait: claim-handback-gate.py HANDBACK_LOCK_WAIT_S pinned above the shared wait and inside the hook timeout;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: .claude/hooks/tests/claim_audit/test_verdict_recorder_lock_wait.py:37-44; action: test added.
        gate = self._gate()
        self.assertGreater(gate.HANDBACK_LOCK_WAIT_S, S.const("lock_wait_s"))
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            st = json.load(f)
        t = [h["timeout"] for g in st["hooks"]["PreToolUse"] if "SubagentHandback" in g.get("matcher", "")
             for h in g["hooks"] if "claim-handback-gate" in json.dumps(h)]
        self.assertEqual(len(t), 1)
        self.assertLessEqual(gate.HANDBACK_LOCK_WAIT_S + 4, t[0])

    def test_main_passes_the_longer_wait_to_transact(self):
        gate = self._gate()
        seen = {}

        def fake(root, session, decide, wait=None, now=None, errors=None):
            seen["wait"] = wait
            return {"decision": "allow", "why": "not-author"}, None      # a successful transact result: main() then neither exits nor denies

        old_tx, old_stdin = L.transact, sys.stdin
        try:
            L.transact = fake
            sys.stdin = io.TextIOWrapper(io.BytesIO(json.dumps(self.payload()).encode()))
            with mock.patch.dict(os.environ, self.env({"LAIATH_CLAIM_AUDIT": "full"}), clear=True), \
                    contextlib.redirect_stdout(io.StringIO()):
                gate.main()
        finally:
            L.transact, sys.stdin = old_tx, old_stdin
        # HOOK-CHANGE-TRIAGE 2026-11-29 handback-lock-wait: claim-handback-gate.py passes wait=HANDBACK_LOCK_WAIT_S to transact;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: .claude/hooks/tests/claim_audit/test_verdict_recorder_lock_wait.py:46-63; action: test added.
        self.assertEqual(seen.get("wait"), gate.HANDBACK_LOCK_WAIT_S)

    def test_a_lock_held_past_the_shared_wait_still_lets_the_decision_run(self):
        # HOOK-CHANGE-TRIAGE 2026-11-29 handback-lock-wait: a ledger lock held 5 s (past the shared 3 s wait) still lets the gate decide, with a control;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: .claude/hooks/tests/claim_audit/test_verdict_recorder_lock_wait.py:65-85; action: test added.
        self.pending()
        hold = 5.0
        got = threading.Event()

        def holder():
            with L._Lock(os.path.join(L.ledger_dir(self.root), L._safe("s1") + ".lock"), 1.0):
                got.set()
                time.sleep(hold)

        th = threading.Thread(target=holder)
        th.start()
        # HOOK-CHANGE-TRIAGE 2026-11-29 handback-lock-wait: claim-handback-gate.py: a lock held past the shared wait still lets the decision run (holder and positive control);
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: .claude/hooks/tests/claim_audit/test_verdict_recorder_lock_wait.py:65-85; action: test added.
        self.assertTrue(got.wait(5), "the holder never took the lock")
        try:
            # positive control: the shared wait times out under this hold, as the old gate did
            r, w = L.transact(self.root, "s1", lambda rows, fold: ("x", []), wait=S.const("lock_wait_s"))
            self.assertIsNone(w, "the shared wait times out under a 5 s hold")
            out = self.run_hook(self.payload())
        finally:
            th.join()
        # HOOK-CHANGE-TRIAGE 2026-11-29 handback-lock-wait: claim-handback-gate.py: the denial still names c1 and is logged once after the long lock hold;
        # failure was "none (new coverage)"; verdict: ADDED;
        # evidence: .claude/hooks/tests/claim_audit/test_verdict_recorder_lock_wait.py:65-85; action: test added.
        reason = self.assert_deny(out)
        self.assertIn("c1", reason)
        self.assertEqual(self.kinds().count("handback_denied"), 1)


class TestNoLaiathRoot(HookCase):
    def test_allow_a_root_without_laiath_passes_silently_and_writes_no_ledger(self):
        """A root with no `.laiath` has no ledger directory to write a row into, so an author's
        hand-back passes in silence (no deny, no fault record, no ledger dir created). Positive control: the same payload and env deny
        while `.laiath` and the open claim are present."""
        self.pending()
        env = {"LAIATH_CLAIM_AUDIT": "full"}
        # HOOK-CHANGE-TRIAGE handback-no-laiath-root: a root without .laiath passes silently and writes no ledger, with a deny control while .laiath exists;
        # failure was "the silent-pass branch was unpinned"; verdict: TEST-WRONG;
        # evidence: a root without `.laiath` has no ledger directory, so the hand-back passes in silence.
        self.assert_deny(self.run_hook(self.payload(), env=env))
        shutil.rmtree(os.path.join(self.root, ".laiath"))
        out = self.run_hook(self.payload(), env=env)
        self.assertEqual(out, "")
        self.assertFalse(os.path.exists(os.path.join(self.root, ".laiath")))
        self.assertEqual(self.errors(), [])


class TestHandbackBlockText(unittest.TestCase):
    def test_handback_block_text_keeps_its_key_sentences(self):
        """`_claim_stop._HANDBACK_BLOCK_TEXT` (the (cause, fix) pair of a hand-back block) names the cause, the `[claim-result]` lines
        to read, the three ways to clear a claim and the once-per-(owner, end state) rule."""
        import _claim_stop as STOP
        cause, fix = STOP._HANDBACK_BLOCK_TEXT
        # HOOK-CHANGE-TRIAGE handback-block-text: the hand-back block text keeps its key sentences, with a split-pair negative control;
        # failure was "the block text sentences were unpinned"; verdict: TEST-WRONG;
        # evidence: the hand-back block text must keep the cause, the lines to read and the ways to clear a claim.
        self.assertIn("unverified or non-PASS claim hand-back", cause)
        for needle in ("[claim-result] hand-back lines below", "resolve, decide, or register the claims",
                       "each (owner, end state) is blocked once", "stop again"):
            self.assertIn(needle, fix)
        self.assertNotIn("stop again", cause)                                  # negative control: the pair is split, the needle is the fix's


if __name__ == "__main__":
    unittest.main()
