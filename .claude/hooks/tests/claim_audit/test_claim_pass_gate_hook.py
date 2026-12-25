#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
claim-pass-gate.py as the harness runs it (`python -I -S`, PreToolUse payload on stdin, exit 0): the deny JSON of a dispatch that lists
no standing claim and of the one-time supplement fallback (`hookSpecificOutput.permissionDecision = "deny"`, `systemMessage`, the exact
block in the reason), the allow JSON with `updatedInput` where that delivery is proved, a plain allow printing nothing, the rows reaching
the real ledger, the fast path (an unguarded dispatch: nothing created), the kill switch, fail open on a crash, a lock timeout, a kill by
the timeout (at the lock, inside the lock before any read, in the middle of an append, after the append and before the print), a
tampered ledger (hash-chain break), garbage and invalid UTF-8 on stdin, a deny whose spool write failed (printed once), a closed stdout,
the other gate of the same call (`claim-step-gate.py`: both gates must allow, W4), and the canary registration (never default
settings). The hook-level rows of the S7 outcome table (P02 spool, P03, P05, P06, P07, P08, P09, P10, P23) are named by id here; the
rest of the table is in `test_claim_pass_gate_decision.py`; the 50 MB payload and the stdin cap are in `test_claim_stdin_cap.py`. The
kills are real process kills (a wrapper that stalls at the named point, then SIGKILL); the real `claude -p` kill by the timeout is a
manual canary, not run here.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_pass_gate_hook.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_pass_gate_hook.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, LIVE_HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "claim-pass-gate.py")
STEP_HOOK = os.path.join(HOOKS_DIR, "claim-step-gate.py")
OWNER = "s1:a1"
MAIN = "s1:main"
TYP = "kernel-design-impl"
PROVE = "main:Agent,subagent:Agent"
FINDING = {"scope": "core", "impact": "part", "cost": "S"}


class HookCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))
        self.t0 = time.time() - 100

    def add(self, kind, cid, at, data, owner=OWNER):
        L.append(self.root, "s1", kind, cid, owner, data, at=at)

    def passed(self, cid="c1", typ=TYP, **kw):
        """A claim that passed its audit for downstream type `typ`."""
        self.add("declared", cid, self.t0, {"text": "the cache is bounded", "evidence": ["cmd:pytest -q"], "claim_kind": "other",
                                            "label": cid, "downstream": typ, **kw})
        self.add("dispatched", cid, self.t0 + 1, {"round": 1})
        for i in range(2):
            self.add("verdict", cid, self.t0 + 2 + i, {"round": 1, "revision": 1, "seat": f"s{i}", "verdict": "CONFIRM", "prompt_ok": True})

    def failed(self, cid="c2", typ=TYP):
        self.add("declared", cid, self.t0, {"text": "a failing claim", "claim_kind": "other", "label": cid, "critical": True, "downstream": typ})
        self.add("dispatched", cid, self.t0 + 1, {"round": 1})
        for i in range(2):
            self.add("verdict", cid, self.t0 + 2 + i, {"round": 1, "revision": 1, "seat": f"s{i}", "verdict": "REFUTE", "prompt_ok": True,
                                                       "finding": FINDING})

    def payload(self, typ=TYP, prompt="claim_ids: c1\nimplement the design", **kw):
        p = {"session_id": "s1", "hook_event_name": "PreToolUse", "cwd": self.root, "tool_name": "Agent", "tool_use_id": "tu1",
             "tool_input": {"subagent_type": typ, "prompt": prompt}}
        p.update(kw)
        return p

    def env(self, extra=None, prove=PROVE, update=None):
        e = {k: v for k, v in os.environ.items() if k not in ("CLAIM_GATE_BYPASS", "CLAIM_GATE_PROVE", "CLAIM_GATE_PROVE_UPDATE",
                                                              "CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT", "LAIATH_HEADLESS_GOAL")}
        e["CLAUDE_PROJECT_DIR"] = self.root
        e["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        if prove:
            e["CLAIM_GATE_PROVE"] = prove
        if update:
            e["CLAIM_GATE_PROVE_UPDATE"] = update
        e.update(extra or {})
        return {k: v for k, v in e.items() if v is not None}

    def run_hook(self, payload, env=None, raw=None, timeout=30, prove=PROVE, update=None, cwd=None, hook=HOOK):
        data = raw if isinstance(raw, bytes) else (raw if raw is not None else json.dumps(payload)).encode()
        r = subprocess.run([sys.executable, "-I", "-S", hook], input=data, cwd=cwd, capture_output=True, env=self.env(env, prove, update),
                           timeout=timeout)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        return r.stdout.decode()

    def deny_of(self, out, kind=None, lost_note=False):
        obj = json.loads(out)
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-pass-gate.py no longer prints a user-only systemMessage on a deny (only a closed fault note rides along);
        # failure was "Lists differ: ['hookSpecificOutput'] != ['hookSpecificOutput', 'systemMessage']"; verdict: TEST-WRONG (key set now asserts no systemMessage; M1 head kept on the reason);
        # evidence: SID-009 M3; action: test edited.
        self.assertEqual(sorted(obj), ["hookSpecificOutput", "systemMessage"] if lost_note else ["hookSpecificOutput"], out)
        hso = obj["hookSpecificOutput"]
        self.assertEqual(sorted(hso), ["hookEventName", "permissionDecision", "permissionDecisionReason"], out)
        self.assertEqual((hso["hookEventName"], hso["permissionDecision"]), ("PreToolUse", "deny"))
        self.assertTrue(hso["permissionDecisionReason"].startswith("claim-pass-gate: denied (" + (kind or "")), out)
        self.assertNotIn("decision", obj)
        return obj

    def only_system_message(self, out):
        """A fail-open answer: empty (an open-mode fault prints nothing; the fault record is the visibility)."""
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "'' is not true : a fail-open error prints its HOOK-ERROR message"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (the fault record is asserted by the callers); action: test edited.
        self.assertEqual(out, "", out)
        return {}

    def error_records(self):
        path = os.path.join(self.root, "hook-errors.jsonl")
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]

    def assert_fail_open(self, out, msg_part, payload=None):
        """The answer fails open visibly AND the one record in a fresh error log names this hook, mode `open`, `msg_part` and the payload the
        call site passed (None where the call site has none); the ledger holds no S7 row."""
        self.only_system_message(out)
        recs = self.error_records()
        self.assertEqual(len(recs), 1, recs)
        r = recs[0]
        self.assertEqual((r["hook"], r["mode"]), ("claim-pass-gate", "open"))
        self.assertIn(msg_part, r["msg"])
        self.assertEqual(r["payload"], payload)
        self.assertEqual(self.s7_rows(), [])
        return r

    def rows(self):
        return L.read_rows(self.root, "s1")[0]

    def kinds(self):
        return [r["kind"] for r in self.rows()]

    def s7_rows(self):
        return [r for r in self.rows() if r["kind"] in ("pass_denied", "supplement_injected", "supplement_fallback")]


class TestStdout(HookCase):
    def test_a_header_without_standing_denies_with_the_json_and_writes_one_row(self):
        self.passed("c1", "kernel-implement")                                              # a PASS of the other guarded type
        obj = self.deny_of(self.run_hook(self.payload()), "pass_denied")
        self.assertEqual(obj["hookSpecificOutput"]["permissionDecisionReason"].split(" \u2014 ")[0], "claim-pass-gate: denied (pass_denied)")   # HOOK-CHANGE-TRIAGE hook-message-contract: head asserted on the reason (no systemMessage; SID-009 M3); verdict: TEST-WRONG
        self.assertIn("c1: PASS is for kernel-implement", obj["hookSpecificOutput"]["permissionDecisionReason"])
        r = self.rows()[-1]
        self.assertEqual((r["kind"], r["owner"], r["claim_id"], r["data"]),
                         ("pass_denied", MAIN, None, {"downstream": TYP, "why": "no_standing", "listed": ["c1"]}))
        self.assertNotIn("call", r["data"])
        self.deny_of(self.run_hook(self.payload()), "pass_denied")                          # each deny writes its row, no dedupe
        self.assertEqual(self.kinds().count("pass_denied"), 2)

    def test_p17_p18_the_fallback_denies_once_with_the_block_then_allows_without_it(self):
        self.passed()
        out = self.run_hook(self.payload())
        obj = self.deny_of(out, "supplement_fallback")
        reason = obj["hookSpecificOutput"]["permissionDecisionReason"]
        self.assertIn("\nVERIFIED CLAIMS (render_version", reason)
        self.assertTrue(reason.endswith("END VERIFIED CLAIMS"))
        self.assertIn("the cache is bounded", reason)
        self.assertEqual(out.count("\n"), 1)
        row = self.rows()[-1]
        self.assertEqual((row["kind"], row["data"]["outcome"], row["data"]["ids"]), ("supplement_fallback", "denied", ["c1"]))
        self.assertEqual(self.run_hook(self.payload()), "")                                 # the second dispatch: allowed, nothing printed
        self.assertEqual(self.rows()[-1]["data"]["outcome"], "allowed_without")
        block = reason[reason.index("VERIFIED CLAIMS (render_version"):]
        self.assertEqual(self.run_hook(self.payload(prompt="claim_ids: c1\nwork\n\n" + block)), "")     # pasted: allowed unchanged
        self.assertEqual(self.rows()[-1]["data"], {**self.rows()[-1]["data"], "mode": "pasted"})
        self.assertEqual(self.rows()[-1]["kind"], "supplement_injected")

    def test_p15_the_update_proof_delivers_the_block_by_updated_input(self):
        self.passed()
        p = self.payload()
        p["tool_input"].update({"description": "d", "run_in_background": True})
        out = self.run_hook(p, update="main:Agent")
        obj = json.loads(out)
        self.assertEqual(sorted(obj), ["hookSpecificOutput"], out)
        hso = obj["hookSpecificOutput"]
        self.assertEqual((hso["hookEventName"], hso["permissionDecision"]), ("PreToolUse", "allow"))
        new = hso["updatedInput"]
        self.assertEqual({k: v for k, v in new.items() if k != "prompt"}, {"subagent_type": TYP, "description": "d", "run_in_background": True})
        self.assertTrue(new["prompt"].startswith(p["tool_input"]["prompt"] + "\n\n" + "VERIFIED CLAIMS (render_version"))
        self.assertTrue(new["prompt"].endswith("END VERIFIED CLAIMS"))
        row = self.rows()[-1]
        self.assertEqual((row["kind"], row["data"]["mode"]), ("supplement_injected", "updated_input"))
        import _claim_pass_gate as PG
        self.assertEqual(row["data"]["block_sha"], PG.block_sha(new["prompt"].split("\n\n", 1)[1]))
        self.assertEqual(row["data"]["chars"], len(new["prompt"].split("\n\n", 1)[1]))

    def test_an_allow_prints_nothing_for_every_unguarded_call_and_creates_no_ledger(self):
        for p in (self.payload("implement"), self.payload("check"), self.payload("claim-reviewer"), self.payload(tool_name="Skill"),
                  self.payload(tool_name="Bash"), self.payload(tool_input="x"), self.payload(tool_input=None), self.payload(tool_name=None),
                  self.payload(" " + TYP), self.payload(TYP.upper())):
            self.assertEqual(self.run_hook(p), "")
        self.assertFalse(os.path.exists(L.ledger_dir(self.root)) and os.listdir(L.ledger_dir(self.root)))   # P01: nothing created
        self.assertIn('"permissionDecision": "deny"', self.run_hook(self.payload(tool_name="Task")))        # the alias is gated

    def test_a_subagent_caller_gets_its_own_owner(self):
        self.passed()
        self.deny_of(self.run_hook(self.payload(agent_id="a9")), "supplement_fallback")
        self.assertEqual(self.rows()[-1]["owner"], "s1:a9")

    def test_p10_an_unproved_combination_allows_and_records_one_gap(self):
        import shutil
        self.passed()
        sub = dict(self.payload(), agent_id="a1")
        hooks_copy = os.path.join(self.root, "_unproved_hooks")
        shutil.copytree(HOOKS_DIR, hooks_copy, ignore=shutil.ignore_patterns("tests", "__pycache__"))
        sp = os.path.join(hooks_copy, "claim_schema.json")
        with open(sp, encoding="utf-8") as f:
            sc = json.load(f)
        sc["deny_delivery_proved"] = [x for x in sc["deny_delivery_proved"] if x != "subagent:Agent"]
        with open(sp, "w", encoding="utf-8") as f:
            json.dump(sc, f)
        unprov_hook = os.path.join(hooks_copy, "claim-pass-gate.py")
        for _ in range(2):
            self.assertEqual(self.run_hook(sub, prove=None, hook=unprov_hook), "")
        self.assertEqual([r["data"] for r in self.rows() if r["kind"] == "hook_gap"],
                         [{"kind": "combo_unproved", "combo": "subagent:Agent", "slice": "S7"}])
        self.assertEqual(self.s7_rows(), [])
        self.assertEqual(self.run_hook(sub, prove=None, update="subagent:Agent", hook=unprov_hook), "")  # the update proof alone proves no deny
        self.assertEqual(self.s7_rows(), [])

    def test_p09_a_missing_tool_use_id_records_one_gap_and_still_decides(self):
        p = self.payload()
        del p["tool_use_id"]
        self.deny_of(self.run_hook(p), "pass_denied")
        self.deny_of(self.run_hook(p), "pass_denied")
        self.assertEqual([r["data"] for r in self.rows() if r["kind"] == "hook_gap"],
                         [{"kind": "field_unreadable", "what": "tool_use_id", "slice": "S7"}])

    def test_the_listed_header_forms_through_the_hook(self):
        self.passed()
        for prompt in ("", "no header", "claim_ids: []", 'claim_ids: ["c1",\n"c2"]', "claim_ids: " + ",".join("c%d" % i for i in range(1, S.const("cite_cap") + 2))):
            self.deny_of(self.run_hook(self.payload(prompt=prompt)), "pass_denied")
        whys = [r["data"]["why"] for r in self.rows() if r["kind"] == "pass_denied"]
        self.assertEqual(whys, ["no_header", "no_header", "no_standing", "bad_header", "bad_header"])


class TestEntry(HookCase):
    def test_p02_session_id_unreadable_is_spooled_never_in_a_ledger(self):
        self.passed()
        n = len(self.rows())
        for sid in (None, "", 5, ["x"]):
            self.assertEqual(self.run_hook(self.payload(session_id=sid)), "")
        self.assertEqual(len(self.rows()), n)
        names = os.listdir(L.ledger_dir(self.root))
        self.assertFalse([x for x in names if x.startswith("None") or x.startswith("nosession")], names)
        with open(os.path.join(L.ledger_dir(self.root), "gaps.jsonl"), encoding="utf-8") as f:
            gaps = [json.loads(x) for x in f if x.strip()]
        self.assertTrue([g for g in gaps if g.get("kind") == "field_unreadable" and g.get("what") == "session_id" and g.get("session") is None], gaps)

    def test_p03_p05_the_kill_switch_allows_records_flag_off_once_and_an_invalid_value_is_recorded(self):
        self.passed("c2", "kernel-implement")
        env = {"CLAIM_GATE_BYPASS": f"S7:{int(time.time()) + 600}"}
        for _ in range(2):
            self.assertEqual(self.run_hook(self.payload(), env=env), "")
        k = self.kinds()
        self.assertEqual((k.count("flag_off"), k.count("pass_denied")), (1, 0))
        self.assertEqual(self.rows()[-1]["data"]["slice"], "S7")
        self.deny_of(self.run_hook(self.payload(), env={"CLAIM_GATE_BYPASS": f"S1:{int(time.time()) + 600}"}), "pass_denied")
        self.deny_of(self.run_hook(self.payload(), env={"CLAIM_GATE_BYPASS": "S7:not-a-time"}), "pass_denied")
        self.assertIn("bypass", self.kinds())
        self.assertEqual(self.run_hook(self.payload(), env={"CLAIM_GATE_BYPASS": f"*:{int(time.time()) + 600}"}), "")

    def test_p08_a_tampered_ledger_allows_and_writes_only_the_mirror_gap(self):
        self.passed("c1")
        self.deny_of(self.run_hook(self.payload()), "supplement_fallback")                 # a chained ledger with an S7 row in it
        path = L.ledger_path(self.root, "s1")
        with open(path, "r+", encoding="utf-8") as f:
            txt = f.read()
            f.seek(0)
            f.write(txt.replace("the cache is bounded", "the cache is unbounded"))
        n_s7 = len(self.s7_rows())
        self.assertEqual(self.run_hook(self.payload()), "")                                # a standing PASS is no longer trusted: allow
        self.assertEqual(self.run_hook(self.payload(prompt="no header")), "")              # and a missing header is not denied either
        self.assertEqual(len(self.s7_rows()), n_s7)                                         # no S7 row is written on a broken chain
        gaps = [r["data"] for r in self.rows() if r["kind"] == "hook_gap" and r["data"].get("kind") != "chain_break_failopen"]
        self.assertTrue(gaps and all(str(g.get("problem")).startswith("chain_break") for g in gaps), gaps)      # the library mirror, once per string
        bounded = [r["data"] for r in self.rows() if r["kind"] == "hook_gap" and r["data"].get("kind") == "chain_break_failopen"]
        self.assertEqual([(g.get("what"), g.get("slice"), g.get("n")) for g in bounded], [("pass_gate", "S7", 1), ("pass_gate", "S7", 2)])   # each fail-open is recorded with its exact number
        self.assertEqual(len({json.dumps(g, sort_keys=True) for g in gaps}), len(gaps))

    def test_r1_ca4_6_hook_shell_denies_a_chain_break_past_the_bound(self):
        # through the hook shell (a process per call, the counter file the only memory between them) a tampered ledger lets
        # `chain_break_failopen_max` dispatches through, one gap row each with n = 1, 2, 3, and the next dispatch is the printed deny.
        cap = S.const("chain_break_failopen_max")
        self.passed("c1")
        self.deny_of(self.run_hook(self.payload()), "supplement_fallback")
        path = L.ledger_path(self.root, "s1")
        with open(path, "r+", encoding="utf-8") as f:
            txt = f.read()
            f.seek(0)
            f.write(txt.replace("the cache is bounded", "the cache is unbounded"))
        for n in range(1, cap + 1):
            self.assertEqual(self.run_hook(self.payload()), "", n)
        out = self.run_hook(self.payload())
        obj = self.deny_of(out, "chain_break_denied")
        self.assertIn("start a new session", obj["hookSpecificOutput"]["permissionDecisionReason"])
        bounded = [r["data"] for r in self.rows() if r["kind"] == "hook_gap" and r["data"].get("kind") == "chain_break_failopen"]
        self.assertEqual([g["n"] for g in bounded], list(range(1, cap + 1)))
        self.deny_of(self.run_hook(self.payload()), "chain_break_denied")                   # and it stays a deny: no row, no new count past the bound
        self.assertEqual(len([r for r in self.rows() if r["kind"] == "hook_gap" and r["data"].get("kind") == "chain_break_failopen"]), cap)


class TestFailOpen(HookCase):
    def test_garbage_stdin_fails_open_visibly_and_records_no_payload(self):
        """Call site 1 (stdin read fails) and 2 (payload not an object): each is visible and recorded with payload None."""
        for raw in (b"not json", b"\xff\xfe\x00", b'{"session_id": "s1"', b"{" * 100000):
            self.fresh_log()
            self.assert_fail_open(self.run_hook(None, raw=raw), "")
# HOOK-CHANGE-TRIAGE 2026-12-09 blank stdin: failure was "0 != 1" (the empty-stdin row of the fault list: an empty stdin is no payload, not a fault); verdict: TEST-WRONG;
# evidence: the EmptyPayload docstring of the claim stdin reader (hand run `</dev/null`); action: "" moved to a blank-stdin no-op assertion (ADDED).
        for raw in (b"", b" \n\t"):
            self.fresh_log()
            out = self.run_hook(None, raw=raw)
            self.assertEqual(self.error_records(), [])
            self.assertEqual(self.s7_rows(), [])
        for raw, typ in ((b"[1]", "list"), (b"null", "NoneType"), (b"5", "int"), (b'"s"', "str")):
            self.fresh_log()
            self.assert_fail_open(self.run_hook(None, raw=raw), "hook payload is not a JSON object: " + typ)

    def fresh_log(self):
        """A repeated error is silent after its third occurrence; each case starts from an empty log so its first one is visible."""
        path = os.path.join(self.root, "hook-errors.jsonl")
        if os.path.exists(path):
            os.remove(path)

    def test_p23_an_injected_fault_fails_open_with_a_system_message_only(self):
        self.passed("c2", "kernel-implement")
        out = self.run_hook(self.payload(), env={"LAIATH_HOOK_FAULT": "claim-pass-gate"})
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value" (json.loads of empty output); verdict: TEST-WRONG;
        # evidence: SID-009 M3; the record asserted below is the visibility; action: test edited.
        self.assertEqual(out, "")
        self.assertEqual(self.s7_rows(), [])
        self.assertEqual([(r["hook"], r["mode"], r["injected"]) for r in self.error_records()], [("claim-pass-gate", "open", True)])

    def test_p23_a_crash_inside_the_decision_fails_open_and_writes_nothing(self):
        self.passed()
        pl = self.payload()
        out = self.run_wrapper(CRASH_WRAPPER, pl)
        self.assertNotIn("permissionDecision", out)
        self.assert_fail_open(out, "decision-crash-xyz", pl)                 # call site 3 (transact errs): the payload dict is recorded

    def test_an_exception_outside_the_transaction_reaches_the_outer_handler_with_the_payload(self):
        """Call site 5 (the outer except): the kill-switch read raises before the lock; the hook still fails open and records the payload."""
        self.passed()
        pl = self.payload()
        out = self.run_wrapper(OUTER_WRAPPER, pl)
        self.assertNotIn("permissionDecision", out)
        self.assert_fail_open(out, "ks-crash-xyz", pl)

    def test_a_ledger_that_is_a_directory_fails_open_visibly(self):
        os.makedirs(L.ledger_path(self.root, "s1"))
        self.only_system_message(self.run_hook(self.payload()))

    def test_p06_a_lock_timeout_allows_writes_no_row_and_is_spooled(self):
        self.passed()
        n = len(self.rows())
        lock = os.path.join(L.ledger_dir(self.root), "s1.lock")
        fd = os.open(lock, os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            t = time.time()
            self.assertEqual(self.run_hook(self.payload()), "")
            self.assertLess(time.time() - t, 12)
        finally:
            os.close(fd)
        self.assertEqual(len(self.rows()), n)
        self.deny_of(self.run_hook(self.payload()), "supplement_fallback")
        self.assertIn("lock_timeout", self.kinds())

    def test_p07_a_kill_while_it_waits_for_the_lock_leaves_no_deny_and_prints_nothing(self):
        self.passed()
        n = len(self.rows())
        lock = os.path.join(L.ledger_dir(self.root), "s1.lock")
        fd = os.open(lock, os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            proc = subprocess.Popen([sys.executable, "-I", "-S", HOOK], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, env=self.env())
            proc.stdin.write(json.dumps(self.payload()).encode())
            proc.stdin.close()
            time.sleep(1)
            self.assertIsNone(proc.poll())
            proc.kill()
            out = proc.stdout.read().decode()
            proc.wait()
            proc.stdout.close()
            proc.stderr.close()
        finally:
            os.close(fd)
        self.assertEqual(out, "")
        self.assertEqual(len(self.rows()), n)
        self.deny_of(self.run_hook(self.payload()), "supplement_fallback")

    def test_invalid_utf8_on_stdin_is_replaced_not_refused(self):
        self.passed()
        raw = json.dumps(self.payload()).encode().replace(b"implement the design", b"implement\xff\xfe the design")
        self.assertIn(b"\xff", raw)
        self.deny_of(self.run_hook(None, raw=raw), "supplement_fallback")

    def test_the_cwd_field_finds_the_project_when_no_project_dir_is_set(self):
        self.passed()
        sub = os.path.join(self.root, "a", "b")
        os.makedirs(sub)
        with tempfile.TemporaryDirectory() as elsewhere:
            walk, found = elsewhere, False
            while True:
                found = found or os.path.isdir(os.path.join(walk, ".laiath"))
                if os.path.dirname(walk) == walk:
                    break
                walk = os.path.dirname(walk)
            if found:
                self.skipTest("the temporary directory sits below a .laiath directory")
            out = self.run_hook(self.payload(cwd=sub), env={"CLAUDE_PROJECT_DIR": None}, cwd=elsewhere)
            self.deny_of(out, "supplement_fallback")                                        # the payload cwd, not the process cwd

    def test_a_failed_spool_write_rides_with_a_deny_and_is_printed_once(self):
        self.passed()
        out = self.run_wrapper(SPOOL_WRAPPER, self.payload())
        self.assertEqual(out.count("\n"), 1, out)
        obj = self.deny_of(out, "supplement_fallback", lost_note=True)
        # HOOK-CHANGE-TRIAGE hook-message-contract: emit_deny prints the stripped fault note alone as systemMessage; failure was "False is not true" on endswith(" HOOK-ERROR ...");
        # verdict: TEST-WRONG; evidence: SID-009 M3; action: test edited to equality.
        self.assertEqual(obj["systemMessage"], "HOOK-ERROR claim-pass-gate record-lost: probe: OSError: spool-probe-xyz", obj)
        self.assertEqual(self.rows()[-1]["kind"], "supplement_fallback")

    def test_a_failed_spool_write_rides_with_an_updated_input_allow_and_is_printed_once(self):
        self.passed()
        out = self.run_wrapper(SPOOL_WRAPPER, self.payload(), update="main:Agent")
        self.assertEqual(out.count("\n"), 1, out)
        obj = json.loads(out)
        self.assertEqual(obj["hookSpecificOutput"]["permissionDecision"], "allow")
        self.assertIsInstance(obj["hookSpecificOutput"]["updatedInput"], dict)
        self.assertTrue(obj["systemMessage"].endswith("HOOK-ERROR claim-pass-gate record-lost: probe: OSError: spool-probe-xyz"), obj)

    def test_a_failed_spool_write_with_a_plain_allow_is_a_visible_hook_error(self):
        out = self.run_wrapper(SPOOL_WRAPPER, self.payload(typ=TYP), env_extra={"CLAIM_GATE_BYPASS": f"S7:{int(time.time()) + 600}"})
        self.assert_fail_open(out, "spool-probe-xyz", self.payload(typ=TYP))        # call site 4 (_lost_records, plain allow): the payload dict is recorded

    def test_a_closed_stdout_exits_zero_and_the_failure_is_recorded(self):
        self.passed()
        r = subprocess.run(["bash", "-c", 'exec 1>&-; exec "$@"', "bash", sys.executable, "-I", "-S", HOOK], input=json.dumps(self.payload()).encode(),
                           capture_output=True, env=self.env(), timeout=30)
        self.assertEqual((r.returncode, r.stdout), (0, b""), r.stderr.decode())
        with open(os.path.join(self.root, "hook-errors.jsonl"), encoding="utf-8") as f:
            recs = [json.loads(x) for x in f if x.strip()]
        self.assertTrue([x for x in recs if x["hook"] == "claim-pass-gate" and x["mode"] == "open"], recs)

    def run_wrapper(self, source, payload, update=None, env_extra=None):
        wrapper = os.path.join(self.root, "wrapper.py")
        with open(wrapper, "w", encoding="utf-8") as f:
            f.write(source)
        r = subprocess.run([sys.executable, "-I", "-S", wrapper, HOOKS_DIR, HOOK], input=json.dumps(payload).encode(),
                           capture_output=True, env=self.env(env_extra, PROVE, update), timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        return r.stdout.decode()

    def kill_at(self, point):
        """Run the hook with a stall at `point` ('decide': inside the lock before any read; 'append': after a torn half row was written;
        'print': after the append, before the decision is printed), SIGKILL it while it stalls there, return what it had printed."""
        wrapper = os.path.join(self.root, "kill_wrapper.py")
        marker = os.path.join(self.root, "stalled-" + point)
        with open(wrapper, "w", encoding="utf-8") as f:
            f.write(KILL_WRAPPER)
        proc = subprocess.Popen([sys.executable, "-I", "-S", wrapper, HOOKS_DIR, HOOK, point, marker], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=self.env())
        try:
            proc.stdin.write(json.dumps(self.payload()).encode())
            proc.stdin.close()
            for _ in range(300):
                if os.path.exists(marker) or proc.poll() is not None:
                    break
                time.sleep(0.1)
            self.assertTrue(os.path.exists(marker), proc.stderr.read().decode() if proc.poll() is not None else "no stall reached")
            self.assertIsNone(proc.poll())
            proc.kill()
            out = proc.stdout.read().decode()
            proc.wait()
        finally:
            for pipe in (proc.stdout, proc.stderr):
                pipe.close()
        return out

    def test_p07_a_kill_inside_the_lock_leaves_no_decision_and_the_ledger_intact(self):
        self.passed()
        n = len(self.rows())
        self.assertEqual(self.kill_at("decide"), "")
        self.assertEqual(len(self.rows()), n)
        self.deny_of(self.run_hook(self.payload()), "supplement_fallback")                 # the lock was released by the kill

    def test_p07_a_kill_in_the_middle_of_the_append_leaves_a_torn_tail_the_next_call_cuts(self):
        self.passed()
        n = len(self.rows())
        self.assertEqual(self.kill_at("append"), "")
        with open(L.ledger_path(self.root, "s1"), "rb") as f:
            self.assertIn(b'"seq": 99', f.read())
        self.assertEqual(len(self.rows()), n)
        self.deny_of(self.run_hook(self.payload()), "supplement_fallback")
        with open(L.ledger_path(self.root, "s1"), "rb") as f:
            self.assertNotIn(b'"seq": 99', f.read())

    def test_p07_a_kill_after_the_append_before_the_print_leaves_the_row_and_the_next_call_is_the_second_dispatch(self):
        self.passed()
        self.assertEqual(self.kill_at("print"), "")                                          # nothing printed: the harness sees no decision, an allow
        self.assertEqual(self.rows()[-1]["data"]["outcome"], "denied")                       # the row was already appended
        self.assertEqual(self.run_hook(self.payload()), "")                                  # so the retry is the allowed-without dispatch
        self.assertEqual(self.rows()[-1]["data"]["outcome"], "allowed_without")

    def test_a_torn_ledger_tail_is_cut_and_the_gate_still_decides(self):
        self.passed()
        with open(L.ledger_path(self.root, "s1"), "ab") as f:
            f.write(b'{"seq": 99, "kind": "decl')
        self.deny_of(self.run_hook(self.payload()), "supplement_fallback")

    def test_the_helper_import_failure_exits_zero_and_says_so(self):
        import shutil
        d = os.path.join(self.root, "lonely")
        os.mkdir(d)
        lone = os.path.join(d, "claim-pass-gate.py")
        shutil.copy(HOOK, lone)
        r = subprocess.run([sys.executable, "-I", "-S", lone], input=b"{}", capture_output=True, env=self.env(), timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        msg = json.loads(r.stdout.decode())["systemMessage"]
        self.assertTrue(msg.startswith("HOOK-ERROR claim-pass-gate helper-import "), msg)

    def test_a_failed_append_is_named_in_the_hook_error_and_prints_no_deny(self):
        self.passed()
        pl = self.payload()
        out = self.run_wrapper(FAIL_WRAPPER, pl)
        self.assertNotIn("permissionDecision", out)
        self.assert_fail_open(out, "boom-xyz", pl)

    def test_emit_deny_and_emit_allow_updated_shapes(self):
        import contextlib
        import importlib.util
        import io
        spec = importlib.util.spec_from_file_location("claim_pass_gate_under_test", HOOK)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-pass-gate.py emit_deny sets systemMessage only for a fault note; failure was "KeyError: 'systemMessage'";
        # verdict: TEST-WRONG (new contract: no key without a note, the stripped note otherwise); evidence: SID-009 M3; action: test edited.
        for result, note, want in (({"text": "r", "kind": "pass_denied"}, "", None),
                                   ({"text": "r", "kind": "pass_denied", "system": "claim-audit: special"}, " tail", "tail")):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                mod.emit_deny(result, note)
            self.assertEqual(json.loads(buf.getvalue()).get("systemMessage"), want)
            self.assertEqual(json.loads(buf.getvalue())["hookSpecificOutput"]["permissionDecisionReason"], "r")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mod.emit_allow_updated({"updated_input": {"prompt": "p"}}, "")
        self.assertEqual(json.loads(buf.getvalue()), {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "allow",
                                                                           "updatedInput": {"prompt": "p"}}})
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mod.emit_allow_updated({"updated_input": {"prompt": "p"}}, " note ")
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-pass-gate.py emit_allow_updated sets systemMessage only for a
        # HOOK-ERROR fault note (cap 200 chars); failure was "KeyError: 'systemMessage'" on a plain note; verdict: TEST-WRONG (a plain note is not a
        # fault and the allow already carries updatedInput; SID-009 M3); the fault-note path stays asserted below; action: test edited.
        self.assertNotIn("systemMessage", json.loads(buf.getvalue()))
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            mod.emit_allow_updated({"updated_input": {"prompt": "p"}}, " HOOK-ERROR claim-pass-gate record-lost: x ")
        self.assertEqual(json.loads(buf.getvalue())["systemMessage"], "HOOK-ERROR claim-pass-gate record-lost: x")


SPOOL_WRAPPER = """
import runpy, sys
sys.path.insert(0, sys.argv[1])
import _claim_ledger as L
L.note_failure("probe", OSError("spool-probe-xyz"))
hook = sys.argv[2]
sys.argv = [hook]
runpy.run_path(hook, run_name="__main__")
"""

KILL_WRAPPER = """
import os, runpy, sys, time
sys.path.insert(0, sys.argv[1])
hook, point, marker = sys.argv[2], sys.argv[3], sys.argv[4]


def stall():
    open(marker, "w").close()
    time.sleep(120)


if point == "decide":
    import _claim_pass_gate as PG

    def pass_gate_decision(*a, **k):
        stall()
    PG.pass_gate_decision = pass_gate_decision
elif point == "append":
    import _claim_ledger as L

    def _write_batch(root, session, last, specs):
        with open(L.ledger_path(root, session), "ab") as f:
            f.write(b'{"seq": 99, "kind": "supplement_fal')
        stall()
    L._write_batch = _write_batch
elif point == "print":
    import _claim_ledger as L

    def take_failures():
        stall()
    L.take_failures = take_failures
sys.argv = [hook]
runpy.run_path(hook, run_name="__main__")
"""

FAIL_WRAPPER = """
import runpy, sys
sys.path.insert(0, sys.argv[1])
import _claim_ledger as L
def _write_batch(*a, **k):
    raise RuntimeError("boom-xyz")
L._write_batch = _write_batch
hook = sys.argv[2]
sys.argv = [hook]
runpy.run_path(hook, run_name="__main__")
"""

OUTER_WRAPPER = """
import runpy, sys
sys.path.insert(0, sys.argv[1])
import _claim_ledger as L
def kill_switch_eval(*a, **k):
    raise RuntimeError("ks-crash-xyz")
L.kill_switch_eval = kill_switch_eval
hook = sys.argv[2]
sys.argv = [hook]
runpy.run_path(hook, run_name="__main__")
"""

CRASH_WRAPPER = """
import runpy, sys
sys.path.insert(0, sys.argv[1])
import _claim_pass_gate as PG
def pass_gate_decision(*a, **k):
    raise RuntimeError("decision-crash-xyz")
PG.pass_gate_decision = pass_gate_decision
hook = sys.argv[2]
sys.argv = [hook]
runpy.run_path(hook, run_name="__main__")
"""


class TestTwoGates(HookCase):
    def test_w4_both_gates_must_allow_and_neither_reads_the_others_rows(self):
        """A blocking FAIL claim of the guarded type and a standing PASS of it: S4 holds the dispatch for the blocker, S7 asks for the supplement
        (or allows with it); each writes its own rows and the answer of one does not change when the other's rows are in the ledger."""
        self.failed("c2")
        self.passed("c1")
        p = self.payload(prompt="claim_ids: c1\nwork")
        s4 = self.run_hook(p, hook=STEP_HOOK)
        self.assertIn('"permissionDecision": "deny"', s4)
        s7 = self.run_hook(p)
        self.deny_of(s7, "supplement_fallback")
        self.assertEqual(self.run_hook(p, hook=STEP_HOOK).count("claim-step-gate: denied (step_"), s4.count("claim-step-gate: denied (step_"))
        self.assertEqual(json.loads(self.run_hook(p, hook=STEP_HOOK))["hookSpecificOutput"]["permissionDecisionReason"].split("\n")[0],
                         json.loads(s4)["hookSpecificOutput"]["permissionDecisionReason"].split("\n")[0])      # S4's answer is its own, S7 rows or not
        self.assertEqual(self.run_hook(p), "")                                                                 # and S7's second dispatch is allowed
        k = self.kinds()
        self.assertIn("step_denied", k)
        self.assertEqual(k.count("supplement_fallback"), 2)


class TestRegistration(unittest.TestCase):
    def _canary(self):
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            return json.load(f)

    def test_settings_register_the_pass_gate_once(self):
        canary = self._canary()
        pre = canary["hooks"]["PreToolUse"]
        entries = [(g["matcher"], h) for g in pre for h in g["hooks"] if "claim-pass-gate.py" in _reg_text(h)]
        self.assertEqual(len(entries), 1)
        matcher, h = entries[0]
        self.assertEqual(matcher, "Agent|Task")
        self.assertEqual(h["timeout"], S.schema()["constants"]["hook_timeouts_s"]["claim-pass-gate"])
        self.assertEqual(h["timeout"], 15)
        self.assertEqual(_reg_text(h), 'python -I -S ${CLAUDE_PROJECT_DIR}/.claude/hooks/claim-pass-gate.py')
        self.assertIn("claim-integrity-guard", json.dumps(canary))

    def test_the_registered_claim_hook_names_are_exactly_the_slices_built_so_far(self):
        names = sorted({os.path.basename(_reg_text(h).split("/")[-1].strip('"')).replace(".py", "")
                        for part in self._canary()["hooks"].values() for g in part for h in g["hooks"]
                        if "/claim-" in _reg_text(h)})
        # HOOK-CHANGE-TRIAGE 2026-11-29 guard-registration: claim-concurrency-guard.py registered as one more PreToolUse Agent|Task group (commit a23aa6708); failure was "registered names include claim-concurrency-guard, the pinned list does not"; verdict: TEST-WRONG; evidence: .claude/settings.json:727 registers claim-concurrency-guard.py, a hook the pinned name list predate; action: test edited.
        self.assertEqual(names, sorted(["claim-write-observer", "claim-dispatch-gate", "claim-verdict-recorder", "claim-author-hold",
                                        "claim-main-stop", "claim-step-gate", "claim-pass-gate", "claim-integrity-guard",
                                        "claim-author-register-gate", "claim-seal-key-provision",      # CA-5 (G38): the SessionStart provisioner of the per-session seal key
                                        "claim-handback-ledger",       # the UserPromptSubmit ledger table of a dispatcher hand-back
                                        "claim-bypass-approval",
                                        "claim-handback-gate", "claim-seat-isolation",
                                        "claim-concurrency-guard"]))      # claim-concurrency-guard: the audit-seat reserve guard (Agent|Task); claim-seat-isolation: reviewer-seat isolation (Read|Glob|Grep|Bash|SendMessage); the SubagentHandback PreToolUse gate; the AskUserQuestion sibling of option-pipeline-auq

    def test_the_hook_is_a_regular_file_beside_the_decision_module_and_the_readme_lists_it(self):
        for name in ("claim-pass-gate.py", "_claim_pass_gate.py"):
            self.assertTrue(os.path.isfile(os.path.join(LIVE_HOOKS_DIR, name)), name)
        with open(os.path.join(LIVE_HOOKS_DIR, "README.md"), encoding="utf-8") as f:
            self.assertIn("claim-pass-gate.py", f.read())


def _reg_text(h):
    """Command plus args of one settings.json registration: the merge of the claim-audit and option-pipeline series into the
    exec-form series registers every hook as `"command": "python"` with `"args": ["-I", "-S", "<hook path>"]`."""
    return " ".join([h.get("command", "")] + [str(a) for a in h.get("args", [])])


if __name__ == "__main__":
    unittest.main()
