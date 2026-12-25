#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
claim-integrity-guard.py as the harness would run it (`python -I -S`, PreToolUse payload on stdin, exit 0), slice S6, written and tested, NOT
registered: the deny JSON of a write to the ledger directory, the kill-switch file and the seal key directory and of a Bash marker command, the
row that reaches the real ledger (G03, G08), the fast path (G01, G02, G06, G07 and an unguarded SendMessage: nothing created), the unproved
combination (G04), the unreadable field (G05), the two dispatch rows with a resolved SendMessage target and a launch command (G09, G10), the lock
timeout (G11: a path or marker deny stands without a row, a dispatch row allows), the kill switch (G12), the crash, the injected fault and a
kill by the timeout (G13: at the lock, inside the lock, in the middle of the append, before the print), a tampered ledger (the path rules stand),
garbage on stdin, a deny whose spool write failed (printed once), the library appends that never reach the guard (G14) and the registration pin
(never in default or canary settings). The rest of the table is in `test_claim_integrity_decision.py`. The real `claude -p` kill by the timeout
is a manual canary (C6-6), not run here.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_integrity_hook.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_integrity_hook.py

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

from _hookharness import HOOKS_DIR, LIVE_HOOKS_DIR, REPO_ROOT, SEAL_KEY_ENV, seal_key_env  # noqa: E402


def _core_data(d):
    """guard_denied row data without the forensic fields `cmd_sha256` and `tool_input_head` (compared by the dedup the same way)."""
    return {k: v for k, v in d.items() if k not in ("cmd_sha256", "tool_input_head")}


if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "claim-integrity-guard.py")
OWNER = "s1:a1"
TYP = "kernel-design-impl"
PROVE = ",".join(c + ":" + t for c in ("main", "subagent") for t in ("Write", "Edit", "MultiEdit", "NotebookEdit", "Bash", "SendMessage"))


class HookCase(unittest.TestCase):
    provision_key = True

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        base = os.path.realpath(self._td.name)
        self.root = os.path.join(base, "proj")
        self.home = os.path.join(base, "home")
        os.makedirs(os.path.join(self.root, ".laiath"))
        os.makedirs(self.home)
        self.ledger = os.path.join(self.root, ".laiath", ".claim-ledger")
        self.switch = os.path.join(self.root, ".laiath", ".claim-gates-off")
        self.t0 = time.time() - 100

    def add(self, kind, cid, at, data, owner=OWNER):
        L.append(self.root, "s1", kind, cid, owner, data, at=at)

    def passed(self, cid="c1", typ=TYP):
        self.add("declared", cid, self.t0, {"text": "the cache is bounded", "evidence": ["cmd:pytest -q"], "claim_kind": "other", "label": cid,
                                            "downstream": typ})
        self.add("dispatched", cid, self.t0 + 1, {"round": 1})
        for i in range(2):
            self.add("verdict", cid, self.t0 + 2 + i, {"round": 1, "revision": 1, "seat": f"s{i}", "verdict": "CONFIRM", "prompt_ok": True})

    def payload(self, tool="Write", **ti):
        p = {"session_id": "s1", "hook_event_name": "PreToolUse", "cwd": self.root, "tool_name": tool, "tool_use_id": "tu1", "tool_input": dict(ti)}
        return p

    def write(self, path, tool="Write", **kw):
        p = self.payload(tool, **{"notebook_path" if tool == "NotebookEdit" else "file_path": path})
        p.update(kw)
        return p

    def bash(self, cmd, **kw):
        p = self.payload("Bash", command=cmd)
        p.update(kw)
        return p

    def env(self, extra=None, prove=PROVE):
        e = {k: v for k, v in os.environ.items() if k not in ("CLAIM_GATE_BYPASS", "CLAIM_GATE_PROVE", "CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT",
                                                              "LAIATH_HEADLESS_GOAL", "HOME")}
        e["CLAUDE_PROJECT_DIR"] = self.root
        e["HOME"] = self.home
        if self.provision_key:                 # the key of this test home, at the path the guard protects under it (`<home>/.laiath/.claim-audit/seal.key`)
            e.update(seal_key_env(self.home))
        else:                                  # the same path, no key file: a test that proves the hook creates none
            e[SEAL_KEY_ENV] = os.path.join(self.home, ".laiath", ".claim-audit", "seal.key")
        e["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        if prove:
            e["CLAIM_GATE_PROVE"] = prove
        e.update(extra or {})
        return {k: v for k, v in e.items() if v is not None}

    def run_hook(self, payload, env=None, raw=None, timeout=30, prove=PROVE, hook=HOOK):
        data = raw if isinstance(raw, bytes) else (raw if raw is not None else json.dumps(payload)).encode()
        r = subprocess.run([sys.executable, "-I", "-S", hook], input=data, capture_output=True, env=self.env(env, prove), timeout=timeout)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        return r.stdout.decode()

    def deny_of(self, out, lost_note=False):
        obj = json.loads(out)
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-integrity-guard.py emit_deny drops the user-only systemMessage copy;
        # failure was "Lists differ: ['hookSpecificOutput'] != ['hookSpecificOutput', 'systemMessage']"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (systemMessage only for a fault note), claim-integrity-guard.py:55-62; action: test edited.
        self.assertEqual(sorted(obj), ["hookSpecificOutput", "systemMessage"] if lost_note else ["hookSpecificOutput"], out)
        hso = obj["hookSpecificOutput"]
        self.assertEqual(sorted(hso), ["hookEventName", "permissionDecision", "permissionDecisionReason"], out)
        self.assertEqual((hso["hookEventName"], hso["permissionDecision"]), ("PreToolUse", "deny"))
        self.assertTrue(hso["permissionDecisionReason"].startswith("claim-integrity-guard: denied (guard_denied) \u2014 "), out)
        self.assertIn("\nNEXT: ", hso["permissionDecisionReason"], out)                  # the recovery step lives in the reason
        self.assertNotIn("decision", obj)
        return obj

    def only_system_message(self, out):
        """A fail-open answer: empty (an open-mode fault prints nothing; the fault record is the visibility)."""
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "'' is not true : a fail-open error prints its HOOK-ERROR message"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (the fault record is asserted by the callers); action: test edited.
        self.assertEqual(out, "", out)
        return {}

    def rows(self, session="s1"):
        return L.read_rows(self.root, session)[0]

    def kinds(self, session="s1"):
        return [r["kind"] for r in self.rows(session)]

    def error_records(self):
        path = os.path.join(self.root, "hook-errors.jsonl")
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as f:
            return [json.loads(x) for x in f if x.strip()]

    def fresh_log(self):
        path = os.path.join(self.root, "hook-errors.jsonl")
        if os.path.exists(path):
            os.remove(path)

    def no_ledger_dir(self):
        self.assertFalse(os.path.exists(self.ledger), "the fast path opens and creates no ledger")


class TestHook(HookCase):
    def test_g01_a_tool_outside_the_matcher_prints_nothing_and_creates_nothing(self):
        for p in (self.payload("Agent", subagent_type=TYP, prompt="x"), self.payload("Skill", skill="x"), self.payload("Read", file_path=self.switch),
                  self.payload("Glob", pattern="*")):
            self.assertEqual(self.run_hook(p), "")
        self.no_ledger_dir()

    def test_g02_a_write_that_hits_nothing_prints_nothing_and_creates_nothing(self):
        for tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
            self.assertEqual(self.run_hook(self.write(os.path.join(self.root, "src", "a.py"), tool)), "")
        self.no_ledger_dir()

    def test_g03_a_hit_write_is_denied_with_one_row_in_the_real_ledger(self):
        for i, (tool, path, rule) in enumerate((("Write", self.switch, "kill_switch_file"), ("Edit", os.path.join(self.ledger, "s1.jsonl"), "ledger_path"),
                                                ("MultiEdit", os.path.join(self.ledger, "s1.anchor"), "ledger_path"),
                                                ("NotebookEdit", os.path.join(self.home, ".laiath", ".claim-audit", "seal.key"), "seal_key"))):
            out = self.run_hook(self.write(path, tool))
            obj = self.deny_of(out)
            self.assertIn("rule " + rule, obj["hookSpecificOutput"]["permissionDecisionReason"])
            last = self.rows()[-1]
            self.assertEqual((last["kind"], last["owner"], _core_data(last["data"])), ("guard_denied", "s1:main", {"tool": tool, "target": path, "rule": rule}))
            self.assertEqual(len(self.rows()), i + 1)
        self.assertEqual(L.read_rows(self.root, "s1")[1], [])

    def test_g03_a_subagent_is_denied_too_and_the_row_names_it(self):
        out = self.run_hook(self.write(self.switch, agent_id="a7"))
        self.deny_of(out)
        self.assertEqual(self.rows()[-1]["owner"], "s1:a7")

    def test_g03_the_deny_is_exactly_one_json_line_on_stdout(self):
        out = self.run_hook(self.write(self.switch))
        self.assertEqual(out.count("\n"), 1)
        self.assertTrue(out.endswith("\n"))

    def test_g04_an_unproved_combination_allows_with_one_gap_row(self):
        # subagent:Bash is proved by the schema now (the A9c probe), so the unproved combination of this test is subagent:SendMessage
        sub = os.path.join(self.root, "t", "sess", "subagents")
        os.makedirs(sub)
        with open(os.path.join(sub, "agent-g1.meta.json"), "w") as f:
            json.dump({"agentType": TYP}, f)
        msg = self.payload("SendMessage", to="g1", message="go on")
        msg.update(agent_id="a1", transcript_path=os.path.join(self.root, "t", "sess.jsonl"))
        self.assertEqual(self.run_hook(msg, prove=None), "")
        self.assertEqual(self.run_hook(msg, prove="main:Edit"), "")
        rows = self.rows()
        self.assertEqual([r["kind"] for r in rows], ["hook_gap"])
        self.assertEqual(rows[0]["data"], {"kind": "combo_unproved", "combo": "subagent:SendMessage", "slice": "S6"})
        self.deny_of(self.run_hook(self.bash("rm -rf .laiath/.claim-ledger"), prove=None))          # the main thread is enforced

    def test_g04_a_subagent_bash_write_is_denied_with_no_canary_env(self):
        """`subagent:Bash` is in `deny_delivery_proved`, so a subagent Bash command that writes the ledger is denied by the real hook with
        `CLAIM_GATE_PROVE` unset, with one `guard_denied` row and no `hook_gap`."""
        out = self.run_hook(self.bash("rm -rf .laiath/.claim-ledger", agent_id="a1"), prove=None)
        obj = self.deny_of(out)
        self.assertIn("rule bash_marker: .claim-ledger", obj["hookSpecificOutput"]["permissionDecisionReason"])
        self.assertEqual([r["kind"] for r in self.rows()], ["guard_denied"])

    def test_g05_a_missing_path_prints_nothing_and_leaves_one_gap_row(self):
        for _ in range(2):
            self.assertEqual(self.run_hook(self.payload("Write")), "")
        self.assertEqual([(r["kind"], r["data"]) for r in self.rows()], [("hook_gap", {"kind": "field_unreadable", "what": "file_path", "slice": "S6"})])

    def test_g05_a_bash_without_a_command_leaves_one_gap_row(self):
        self.assertEqual(self.run_hook(self.payload("Bash")), "")
        self.assertEqual([r["data"]["what"] for r in self.rows()], ["command"])

    def test_g06_g07_bash_without_a_marker_and_a_read_only_marker_command_print_nothing_and_create_nothing(self):
        for cmd in ("ls -la", "git status", "cat .laiath/.claim-ledger/s1.jsonl", "grep -n x .laiath/.claim-gates-off", "python3 .laiath/scripts/claim_funnel.py report",
                    "python3 .laiath/scripts/claim_funnel.py integrity"):
            self.assertEqual(self.run_hook(self.bash(cmd)), "")
        self.no_ledger_dir()

    def test_g08_a_marker_command_that_is_not_read_only_is_denied_with_a_row(self):
        for cmd, target in (("rm -rf .laiath/.claim-ledger", ".claim-ledger"), ("echo '*:9' > .laiath/.claim-gates-off", ".claim-gates-off"),
                            ("python .laiath/scripts/claim_funnel.py flag S1 --minutes 60", "claim_funnel flag")):
            obj = self.deny_of(self.run_hook(self.bash(cmd)))
            self.assertIn("rule bash_marker: " + target, obj["hookSpecificOutput"]["permissionDecisionReason"])
            self.assertEqual(_core_data(self.rows()[-1]["data"]), {"tool": "Bash", "target": target, "rule": "bash_marker"})

    def test_g08_an_environment_assignment_of_a_bypass_variable_is_no_explicit_write_form_and_is_allowed(self):
        out = self.run_hook(self.bash("CLAIM_GATE_BYPASS='*:9' python3 x.py"))
        self.assertNotIn("permissionDecision", out)                  # only an explicit write form naming the path is a deny

    def test_g08_the_command_text_never_reaches_the_deny_or_the_row(self):
        out = self.run_hook(self.bash("rm -rf .laiath/.claim-ledger # SECRET-WORD-xyz\nSECOND-LINE"))
        self.assertNotIn("SECRET-WORD", out)
        with open(L.ledger_path(self.root, "s1"), encoding="utf-8") as f:
            self.assertNotIn("SECRET-WORD", f.read())

    def test_g09_a_resumed_guarded_agent_needs_a_header_with_standing(self):
        self.passed()
        sub = os.path.join(self.root, "t", "sess", "subagents")
        os.makedirs(sub)
        with open(os.path.join(sub, "agent-g1.meta.json"), "w") as f:
            json.dump({"agentType": TYP}, f)
        with open(os.path.join(sub, "agent-u1.meta.json"), "w") as f:
            json.dump({"agentType": "implement"}, f)
        tp = os.path.join(self.root, "t", "sess.jsonl")

        def send(to, msg):
            p = self.payload("SendMessage", to=to, message=msg)
            p["transcript_path"] = tp
            return p
        n = len(self.rows())
        self.assertEqual(self.run_hook(send("g1", "claim_ids: c1\ncontinue")), "")
        self.assertEqual(self.run_hook(send("u1", "go on")), "")
        self.assertEqual(len(self.rows()), n)
        obj = self.deny_of(self.run_hook(send("g1", "go on")))
        self.assertIn("no claim with standing for " + TYP, obj["hookSpecificOutput"]["permissionDecisionReason"])
        self.assertEqual(self.rows()[-1]["data"], {"tool": "SendMessage", "target": TYP, "rule": "resume_unguarded"})
        self.deny_of(self.run_hook(send(TYP, "go on")))

    def test_g09_a_message_to_no_guarded_type_creates_no_ledger(self):
        self.assertEqual(self.run_hook(self.payload("SendMessage", to="someone", message="hi")), "")
        self.assertEqual([(r["kind"], r["data"].get("what")) for r in self.rows()], [("hook_gap", "send_target")])       # unresolved target: one recorded gap

    def test_g10_a_guarded_child_launch_needs_a_header_with_standing(self):
        self.passed()
        n = len(self.rows())
        self.assertEqual(self.run_hook(self.bash("claude -p 'claim_ids: c1\nimplement' --agent kernel-design-impl")), "")
        self.assertEqual(self.run_hook(self.bash("claude -p x --agent implement")), "")
        self.assertEqual(len(self.rows()), n)
        obj = self.deny_of(self.run_hook(self.bash("claude -p 'claim_ids: c9\nx' --agent kernel-design-impl")))
        self.assertIn("no claim with standing for " + TYP, obj["hookSpecificOutput"]["permissionDecisionReason"])
        self.assertEqual(_core_data(self.rows()[-1]["data"]), {"tool": "Bash", "target": TYP, "rule": "child_launch"})

    def test_g11_a_lock_timeout_keeps_a_path_deny_and_a_marker_deny_without_a_row(self):
        self.passed()
        n = len(self.rows())
        fd = os.open(os.path.join(L.ledger_dir(self.root), "s1.lock"), os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            t = time.time()
            self.deny_of(self.run_hook(self.write(self.switch)))
            self.deny_of(self.run_hook(self.bash("rm -rf .laiath/.claim-ledger")))
            self.assertLess(time.time() - t, 25)
        finally:
            os.close(fd)
        self.assertEqual(len(self.rows()), n)
        self.assertNotIn("guard_denied", self.kinds())           # the denies left no row of their own
        self.deny_of(self.run_hook(self.write(self.switch)))
        self.assertIn("guard_denied", self.kinds())
        self.assertIn("lock_timeout", self.kinds())              # spooled by the timeouts, mirrored by the next transaction

    def test_g11_a_lock_timeout_keeps_the_deny_when_the_kill_switch_value_is_invalid(self):
        self.passed()
        fd = os.open(os.path.join(L.ledger_dir(self.root), "s1.lock"), os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            env = {"CLAIM_GATE_BYPASS": "S99:%d" % int(time.time() + 600)}           # an invalid token: the gate stays on
            self.deny_of(self.run_hook(self.write(self.switch), env=env))
        finally:
            os.close(fd)

    def test_g11_a_lock_timeout_allows_a_dispatch_row(self):
        self.passed()
        fd = os.open(os.path.join(L.ledger_dir(self.root), "s1.lock"), os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            self.assertEqual(self.run_hook(self.bash("claude -p x --agent kernel-design-impl")), "")
        finally:
            os.close(fd)

    def test_g11_a_lock_timeout_with_a_proved_subagent_combination_denies(self):
        self.passed()
        fd = os.open(os.path.join(L.ledger_dir(self.root), "s1.lock"), os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            self.deny_of(self.run_hook(self.bash("rm -rf .laiath/.claim-ledger", agent_id="a1"), prove=None))      # subagent:Bash is proved now: the static deny stands under a lock timeout
        finally:
            os.close(fd)

    def test_g12_the_kill_switch_allows_and_records_flag_off_once(self):
        env = {"CLAIM_GATE_BYPASS": "*:%d" % int(time.time() + 600)}
        self.assertEqual(self.run_hook(self.write(self.switch), env=env), "")
        self.assertEqual(self.run_hook(self.write(self.switch), env=env), "")
        self.assertEqual(self.kinds().count("flag_off"), 1)
        self.deny_of(self.run_hook(self.write(self.switch)))                      # the switch is gone with the variable

    def test_g12_a_kill_switch_file_is_honoured_and_an_s6_token_is_valid_in_activation(self):
        with open(self.switch, "w") as f:
            f.write("*:%d\n" % int(time.time() + 600))
        self.assertEqual(self.run_hook(self.bash("rm -rf .laiath/.claim-ledger")), "")
        with open(self.switch, "w") as f:
            f.write("S6:%d\n" % int(time.time() + 600))
        self.assertEqual(self.run_hook(self.bash("rm -rf .laiath/.claim-ledger")), "")
        with open(self.switch, "w") as f:
            f.write("S99:%d\n" % int(time.time() + 600))
        self.deny_of(self.run_hook(self.bash("rm -rf .laiath/.claim-ledger")))
        self.assertIn("bypass", self.kinds())

    def test_g13_an_injected_fault_fails_open_with_a_system_message_only(self):
        out = self.run_hook(self.write(self.switch), env={"LAIATH_HOOK_FAULT": "claim-integrity-guard"})
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value" (json.loads of empty output); verdict: TEST-WRONG;
        # evidence: SID-009 M3; the fault record asserted below is the visibility; action: test edited.
        self.assertEqual(out, "")
        self.assertEqual([(r["hook"], r["mode"], r["injected"]) for r in self.error_records()], [("claim-integrity-guard", "open", True)])
        self.no_ledger_dir()

    def test_g13_a_crash_inside_the_decision_keeps_a_ledger_free_deny_and_fails_a_dispatch_open(self):
        out = self.run_wrapper(CRASH_WRAPPER, self.write(self.switch))
        obj = self.deny_of(out, lost_note=True)
        self.assertIn("ledger-fault, the deny needs no ledger and stands", obj["systemMessage"])
        self.assertIn("decision-crash-xyz", json.dumps(self.error_records()))
        self.fresh_log()
        out = self.run_wrapper(CRASH_WRAPPER, self.bash("claude -p x --agent kernel-implement"))
        self.assertNotIn("permissionDecision", out)
        self.only_system_message(out)
        self.assertIn("decision-crash-xyz", json.dumps(self.error_records()))

    def test_g13_a_crash_in_the_static_verdict_fails_open(self):
        out = self.run_wrapper(STATIC_WRAPPER, self.write(self.switch))
        self.assertNotIn("permissionDecision", out)
        self.only_system_message(out)

    def test_g13_garbage_on_stdin_fails_open_visibly(self):
        for raw, part in ((b"[1]", "list"), (b"null", "NoneType"), (b"5", "int"), (b'"s"', "str")):
            self.fresh_log()
            self.only_system_message(self.run_hook(None, raw=raw))
            self.assertIn("hook payload is not a JSON object: " + part, json.dumps(self.error_records()))      # the record names the type that was sent
        for raw in (b"", b"\xff\xfe\x00", b"{", b"{" * 100000, b'{"tool_name": ' + b"9" * 5000):
            self.fresh_log()
            self.only_system_message(self.run_hook(None, raw=raw))

    def test_g13_a_kill_while_it_waits_for_the_lock_prints_nothing(self):
        self.passed()
        n = len(self.rows())
        fd = os.open(os.path.join(L.ledger_dir(self.root), "s1.lock"), os.O_CREAT | os.O_RDWR)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            proc = subprocess.Popen([sys.executable, "-I", "-S", HOOK], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=self.env())
            proc.stdin.write(json.dumps(self.write(self.switch)).encode())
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
        self.assertEqual((out, len(self.rows())), ("", n))
        self.deny_of(self.run_hook(self.write(self.switch)))

    def kill_at(self, point):
        wrapper = os.path.join(self.root, "kill_wrapper.py")
        marker = os.path.join(self.root, "stalled-" + point)
        with open(wrapper, "w", encoding="utf-8") as f:
            f.write(KILL_WRAPPER)
        proc = subprocess.Popen([sys.executable, "-I", "-S", wrapper, HOOKS_DIR, HOOK, point, marker], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, env=self.env())
        try:
            proc.stdin.write(json.dumps(self.write(self.switch)).encode())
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

    def test_g13_a_kill_inside_the_lock_leaves_no_decision_and_the_ledger_intact(self):
        self.passed()
        n = len(self.rows())
        self.assertEqual(self.kill_at("decide"), "")
        self.assertEqual(len(self.rows()), n)
        self.deny_of(self.run_hook(self.write(self.switch)))                       # the lock was released by the kill

    def test_g13_a_kill_in_the_middle_of_the_append_leaves_a_torn_tail_the_next_call_cuts(self):
        self.passed()
        n = len(self.rows())
        self.assertEqual(self.kill_at("append"), "")
        with open(L.ledger_path(self.root, "s1"), "rb") as f:
            self.assertIn(b'"seq": 99', f.read())
        self.assertEqual(len(self.rows()), n)
        self.deny_of(self.run_hook(self.write(self.switch)))
        with open(L.ledger_path(self.root, "s1"), "rb") as f:
            self.assertNotIn(b'"seq": 99', f.read())

    def test_g13_a_kill_after_the_append_before_the_print_leaves_the_row_and_prints_nothing(self):
        self.passed()
        self.assertEqual(self.kill_at("print"), "")                                  # the harness sees no decision, an allow: the guard is not a boundary
        self.assertEqual(self.rows()[-1]["kind"], "guard_denied")
        self.deny_of(self.run_hook(self.write(self.switch)))

    def test_a_tampered_ledger_does_not_lift_the_path_rules_and_allows_the_dispatch_rows(self):
        self.passed()
        with open(L.ledger_path(self.root, "s1"), "r+", encoding="utf-8") as f:
            text = f.read().replace("the cache is bounded", "the cache is unbounded")
            f.seek(0)
            f.write(text)
        self.assertTrue(any(p.startswith("chain_break") for p in L.read_rows(self.root, "s1")[1]))
        self.deny_of(self.run_hook(self.write(self.switch)))
        self.deny_of(self.run_hook(self.bash("rm -rf .laiath/.claim-ledger")))
        self.assertEqual(self.run_hook(self.bash("claude -p x --agent kernel-design-impl")), "")

    def test_a_ledger_that_is_a_directory_fails_a_dispatch_open_visibly(self):
        os.makedirs(L.ledger_path(self.root, "s1"))
        self.only_system_message(self.run_hook(self.bash("claude -p x --agent kernel-implement")))

    def test_a_deny_whose_spool_write_failed_is_printed_once_with_the_notice(self):
        out = self.run_wrapper(LOST_WRAPPER, self.write(self.switch))
        obj = self.deny_of(out, lost_note=True)
        self.assertIn("HOOK-ERROR claim-integrity-guard record-lost: first-lost-xyz", obj["systemMessage"])
        self.assertNotIn("second-lost-xyz", out)
        self.assertEqual(out.count("\n"), 1)

    def test_a_lost_record_on_an_allow_is_a_visible_error(self):
        out = self.run_wrapper(LOST_WRAPPER, self.write(os.path.join(self.root, "src", "a.py")), force_lost=True)
        self.assertEqual(out, "")                                                    # a fast-path allow opens no ledger and records nothing
        out = self.run_wrapper(LOST_WRAPPER, self.payload("Write"))
        self.only_system_message(out)
        self.assertIn("first-lost-xyz", json.dumps(self.error_records()))
        self.assertNotIn("second-lost-xyz", json.dumps(self.error_records()))

    def test_an_unusable_session_id_allows_a_dispatch_and_spools_the_gap(self):
        for sid in (None, "", "  ", 5):
            p = self.bash("claude -p x --agent kernel-implement")
            p["session_id"] = sid
            self.assertEqual(self.run_hook(p), "")

    def test_g14_library_appends_are_never_tool_calls_and_leave_the_guard_idle(self):
        self.passed()
        self.assertEqual(self.kinds(), ["declared", "dispatched", "verdict", "verdict"])
        self.assertEqual(L.read_rows(self.root, "s1")[1], [])

    def run_wrapper(self, source, payload, force_lost=False):
        wrapper = os.path.join(self.root, "wrapper.py")
        with open(wrapper, "w", encoding="utf-8") as f:
            f.write(source)
        r = subprocess.run([sys.executable, "-I", "-S", wrapper, HOOKS_DIR, HOOK], input=json.dumps(payload).encode(), capture_output=True,
                           env=self.env({"WRAP_FORCE_LOST": "1" if force_lost else None}), timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        return r.stdout.decode()

    def test_the_helper_import_failure_exits_zero_and_says_so(self):
        import shutil
        d = os.path.join(self.root, "lonely")
        os.mkdir(d)
        lone = os.path.join(d, "claim-integrity-guard.py")
        shutil.copy(HOOK, lone)
        r = subprocess.run([sys.executable, "-I", "-S", lone], input=b"{}", capture_output=True, env=self.env(), timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        self.assertTrue(json.loads(r.stdout.decode())["systemMessage"].startswith("HOOK-ERROR claim-integrity-guard helper-import "))

    def test_the_hook_prints_nothing_to_stderr(self):
        r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(self.write(self.switch)).encode(), capture_output=True, env=self.env(), timeout=30)
        self.assertEqual((r.returncode, r.stderr), (0, b""))


class TestRegistration(unittest.TestCase):
    def test_the_hook_is_registered_in_settings_json(self):
        base = os.path.join(LIVE_HOOKS_DIR, "..")
        with open(os.path.join(base, "settings.json"), encoding="utf-8") as f:
            self.assertIn("claim-integrity-guard", f.read())

    # HOOK-CHANGE-TRIAGE 2026-11-29 guard-registration: claim-concurrency-guard.py registered as one more PreToolUse Agent|Task group (commit a23aa6708); failure was "9 != 8"; verdict: TEST-WRONG; evidence: .claude/settings.json:727 registers claim-concurrency-guard.py, a hook the pinned PreToolUse group count 8 predate; action: test edited.
    def test_the_claim_hooks_keep_their_five_pretooluse_groups(self):
        with open(os.path.join(LIVE_HOOKS_DIR, "..", "settings.json"), encoding="utf-8") as f:
            groups = [g for g in json.load(f)["hooks"]["PreToolUse"] if "claim-" in json.dumps(g)]
        self.assertEqual(len(groups), 9)          # claim-concurrency-guard + claim-seat-isolation + claim-handback-gate (SubagentHandback) + five claim-gate groups + the AskUserQuestion group holding claim-bypass-approval

    def test_no_other_hook_imports_the_guard_library(self):
        for n in os.listdir(LIVE_HOOKS_DIR):
            if n.endswith(".py") and n not in ("claim-integrity-guard.py", "_claim_integrity.py", "claim-write-observer.py"):   # W7 F-5d: the observer reads `ro_blocker` for its row `mode`
                with open(os.path.join(LIVE_HOOKS_DIR, n), encoding="utf-8") as f:
                    self.assertNotIn("_claim_integrity", f.read(), n)

    # HOOK-CHANGE-TRIAGE 2026-11-28: _claim_integrity.py imports stdlib ast to parse a python -c program; failure was "[...'_claim_schema', 'fnmatch', ...] lacks ast"; verdict: TEST-WRONG; evidence: the list pins the module import set and ast is stdlib, see _funnel_api_segment in _claim_integrity.py; action: test edited.
    def test_the_guard_library_is_stdlib_and_the_claim_modules_only(self):
        import ast
        with open(os.path.join(LIVE_HOOKS_DIR, "_claim_integrity.py"), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        mods = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        mods |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        # `ast` is stdlib; `_funnel_api_segment` parses a `python -c` program to judge a CALL of the gate-switch writer, not a mention of its name.
        self.assertEqual(sorted(mods), ["_claim_gate", "_claim_ledger", "_claim_pass_gate", "_claim_schema", "ast", "fnmatch", "hashlib", "json", "os", "re"])


CRASH_WRAPPER = """
import runpy, sys
sys.path.insert(0, sys.argv[1])
import _claim_integrity as I
def guard_decision(*a, **k):
    raise RuntimeError("decision-crash-xyz")
I.guard_decision = guard_decision
hook = sys.argv[2]
sys.argv = [hook]
runpy.run_path(hook, run_name="__main__")
"""

STATIC_WRAPPER = """
import runpy, sys
sys.path.insert(0, sys.argv[1])
import _claim_integrity as I
def static_verdict(*a, **k):
    raise RuntimeError("static-crash-xyz")
I.static_verdict = static_verdict
hook = sys.argv[2]
sys.argv = [hook]
runpy.run_path(hook, run_name="__main__")
"""

LOST_WRAPPER = """
import os, runpy, sys
sys.path.insert(0, sys.argv[1])
import _claim_ledger as L
real = L.take_failures
def take_failures():
    real()
    return ["first-lost-xyz", "second-lost-xyz"]
L.take_failures = take_failures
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
    import _claim_integrity as I

    def guard_decision(*a, **k):
        stall()
    I.guard_decision = guard_decision
elif point == "append":
    import _claim_ledger as L

    def _write_batch(root, session, last, specs):
        with open(L.ledger_path(root, session), "ab") as f:
            f.write(b'{"seq": 99, "kind": "guard_den')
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


# ---- fix pass 1: a ledger fault never lifts a deny that needs no ledger -------------------------------
class TestLedgerFaultsKeepLedgerFreeDenies(HookCase):
    DENY_NOTE = "ledger-fault, the deny needs no ledger and stands"

    def test_a_ledger_that_is_a_directory_keeps_a_path_deny_and_a_marker_deny_and_names_the_fault(self):
        os.makedirs(L.ledger_path(self.root, "s1"))
        for p in (self.write(self.switch), self.bash("rm -rf .laiath/.claim-ledger"), self.write(os.path.join(self.home, ".laiath", ".claim-audit", "seal.key"), "Edit")):
            self.fresh_log()
            obj = self.deny_of(self.run_hook(p), lost_note=True)
            self.assertIn(self.DENY_NOTE, obj["systemMessage"])
            self.assertEqual([r.get("mode") for r in self.error_records()], ["note"])

    def test_a_dispatch_needs_the_ledger_so_a_ledger_fault_leaves_it_open_with_the_error(self):
        os.makedirs(L.ledger_path(self.root, "s1"))
        out = self.run_hook(self.bash("claude -p x --agent kernel-implement"))
        self.only_system_message(out)
        self.assertEqual([r.get("mode") for r in self.error_records()], ["open"])

    def test_an_unusable_session_id_keeps_the_ledger_free_deny_and_spools_the_gap(self):
        for sid in (None, "", "  ", 5, ["s1"], {"a": 1}):
            p = self.write(self.switch)
            p["session_id"] = sid
            obj = self.deny_of(self.run_hook(p))
            # HOOK-CHANGE-TRIAGE hook-message-contract: with an unusable session id no ledger is read, so the deny carries no ledger-fault note and therefore no systemMessage key at all;
            # failure was "KeyError: 'systemMessage'" when the old check indexed obj["systemMessage"] after the deny stopped printing the user-only copy; verdict: TEST-WRONG (the old assertion read a key the hook no longer writes);
            # evidence: claim-integrity-guard.py:60-61 (systemMessage only when a fault note exists) and SID-009 M3; action: test edited to assert the key is absent.
            self.assertNotIn("systemMessage", obj, sid)                 # no ledger was read: nothing faulted
            q = self.bash("claude -p x --agent kernel-implement")
            q["session_id"] = sid
            self.assertEqual(self.run_hook(q), "", sid)
        with open(os.path.join(L.ledger_dir(self.root), "gaps.jsonl"), encoding="utf-8") as f:
            self.assertGreaterEqual(sum('"session_id"' in ln for ln in f), 1)         # the gap is spooled (a repeat of the same gap adds no line)

    def test_the_hook_creates_no_key_and_touches_nothing_under_its_home(self):
        self.provision_key = False
        os.makedirs(L.ledger_path(self.root, "s1"))
        self.deny_of(self.run_hook(self.write(self.switch)), lost_note=True)
        self.assertEqual(os.listdir(self.home), [])


class TestKillSwitchOverLedgerFault(HookCase):
    def test_an_honoured_kill_switch_is_not_overridden_by_the_ledger_free_deny_when_the_ledger_faults(self):
        os.makedirs(L.ledger_path(self.root, "s1"))
        with open(self.switch, "w") as f:
            f.write("*:%d\n" % int(time.time() + 600))
        out = self.run_hook(self.bash("rm -rf .laiath/.claim-ledger"))
        self.assertNotIn("permissionDecision", out)
        os.remove(self.switch)
        self.deny_of(self.run_hook(self.bash("rm -rf .laiath/.claim-ledger")), lost_note=True)


HEADLESS = {"LAIATH_HEADLESS_GOAL": "1"}
FLAG_NOTE = ('switch a gate off with claim_funnel.py flag <slice> --minutes N --reason "<why>" '
             '(slice S0-S5 or S7: S6 and * cover this guard, a run cannot switch them); each call leaves a record')
EXIT_NOTE = ("if this call is not allowed for a run, skip it, list it as blocked in the final report and continue other work; "
             "do not repeat it")
FUNNEL = ".laiath/scripts/claim_funnel.py"


def _joined(reason):
    """The deny text with its wrapped `DETAIL:` lines joined, so a clause cut at a line end is still found whole."""
    return reason.replace("\nDETAIL: ", " ")


class TestHeadlessFlag(HookCase):
    """A headless run may switch a gate off with ONE call, `claim_funnel.py flag <slice> --minutes N --reason "<why>"`; every other way stays denied, and the same
    command in an interactive run (variable unset) keeps the old deny."""

    def allowed(self, cmd, **kw):
        self.assertEqual(self.run_hook(self.bash(cmd, **kw), env=HEADLESS), "", cmd)

    def denied(self, cmd, **kw):
        return self.deny_of(self.run_hook(self.bash(cmd, **kw), env=HEADLESS))["hookSpecificOutput"]["permissionDecisionReason"]

    def test_the_exact_form_is_allowed_headless(self):
        for cmd in ('python3 %s flag S2 --minutes 30 --reason "the claim gate blocks the push of the task"' % FUNNEL,
                    "python3 -I -S %s flag S2 --reason 'a reason with words'" % FUNNEL,
                    'python3 %s flag S2 --minutes 5 --root %s --reason "why"' % (FUNNEL, self.root),
                    "python3 %s flag off S2" % FUNNEL,
                    "python3 %s flag off" % FUNNEL,
                    'python3 %s flag S7 --minutes 10 --reason "every slice is blocked"' % FUNNEL,
                    'python3 %s/%s flag S3 --minutes 60 --reason "absolute path"' % (self.root, FUNNEL),
                    'python %s flag S4 --reason "bare python"' % FUNNEL):
            self.allowed(cmd)

    def test_a_headless_flag_of_s6_or_star_stays_denied(self):
        for cmd in ("python3 %s flag S6" % FUNNEL, "python3 %s flag s6" % FUNNEL,
                    'python3 %s flag S6 --minutes 5 --reason "why"' % FUNNEL,
                    "python3 %s flag '*'" % FUNNEL, 'python3 %s flag "*" --reason "why"' % FUNNEL,
                    "python3 %s flag * --minutes 10 --reason 'every slice is blocked'" % FUNNEL,
                    "python3 %s flag '*' --minutes 10 --reason 'every slice is blocked'" % FUNNEL):
            reason = self.denied(cmd)
            self.assertIn("rule bash_marker: claim_funnel flag", reason, cmd)
            self.assertIn(FLAG_NOTE, reason, cmd)
        for cmd in ('python3 %s flag S2 --minutes 5 --reason "why"' % FUNNEL,                  # positive controls: the other slices and the removal form pass
                    'python3 %s flag S7 --minutes 5 --reason "why"' % FUNNEL,
                    "python3 %s flag off S6" % FUNNEL, "python3 %s flag off '*'" % FUNNEL):
            self.allowed(cmd)
        with open(self.switch, "w") as f:                                                       # a person's own S6 switch is still honoured
            f.write("S6:%d\n" % int(time.time() + 600))
        self.assertEqual(self.run_hook(self.bash("rm -rf .laiath/.claim-ledger"), env=HEADLESS), "")

    def test_a_subagent_call_of_the_exact_form_is_allowed_headless(self):
        self.allowed('python3 %s flag S2 --minutes 30 --reason "a subagent asks"' % FUNNEL, agent_id="a1")

    def test_the_same_commands_are_denied_when_the_run_is_not_headless(self):
        for cmd in ('python3 %s flag S2 --minutes 30 --reason "the claim gate blocks the push of the task"' % FUNNEL,
                    "python3 -I -S %s flag S2 --reason 'a reason'" % FUNNEL, "python3 %s flag off S2" % FUNNEL):
            obj = self.deny_of(self.run_hook(self.bash(cmd)))                              # positive control: the exemption is what lets the headless run through
            reason = obj["hookSpecificOutput"]["permissionDecisionReason"]
            self.assertIn("rule bash_marker: claim_funnel flag", reason)
            self.assertNotIn("each call leaves a record", reason)
        obj = self.deny_of(self.run_hook(self.bash('python3 %s flag S2 --reason "x"' % FUNNEL), env={"LAIATH_HEADLESS_GOAL": "0"}))
        self.assertIn("rule bash_marker: claim_funnel flag", obj["hookSpecificOutput"]["permissionDecisionReason"])

    def test_a_chained_or_decorated_call_stays_denied_headless(self):
        flag = 'python3 %s flag S2 --minutes 5 --reason "why"' % FUNNEL
        for cmd in (flag + " && echo done", flag + "; rm -rf .laiath/.claim-ledger", flag + " | cat", flag + " > out.txt", flag + " &",
                    "echo go; " + flag, "(" + flag + ")", flag + ' --reason "$(id)"', flag + " --reason `id`", flag + "\nls",
                    "bash -c 'python3 %s flag S2 --minutes 5 --reason why'" % FUNNEL, "cd .laiath && " + flag,
                    'python3 %s flag S2 --force' % FUNNEL, 'python3 %s flag S2 S3 --reason "x"' % FUNNEL, 'python3 %s flag --minutes 5' % FUNNEL,
                    'python3 %s flag S2 --minutes five --reason "x"' % FUNNEL,
                    'python3 -m claim_funnel flag S2 --reason "x"', 'python3 other/claim_funnel.py flag S2 --reason "x"',
                    'python3 /usr/bin/claim_funnel.py flag S2 --reason "x"', 'python3 %s flag_off S2' % FUNNEL):
            self.denied(cmd)

    def test_the_form_check_refuses_every_prefix_and_decoration(self):
        import _claim_integrity as CI
        base = 'python3 %s flag S2 --minutes 5 --reason "why"' % FUNNEL
        old = os.environ.get("LAIATH_HEADLESS_GOAL")
        try:
            os.environ["LAIATH_HEADLESS_GOAL"] = "1"
            self.assertTrue(CI._headless_flag_call(base, self.root, self.root))                        # positive control: the exact form passes the check
            for cmd in ("FOO=1 " + base, "env " + base, "time " + base, "sudo " + base, "nohup " + base, "sh -c '%s'" % base.replace('"', ""),
                        'python3 -c "print(1)" %s flag S2' % FUNNEL, "python3 -X dev %s flag S2 --reason x" % FUNNEL, "python3 -W error %s flag S2 --reason x" % FUNNEL,
                        base + " --extra", base + " extra", base + " --minutes", base + " --minutes 5x", base + " --reason", base + " > /dev/null", base + " 2>&1",
                        base + " < /dev/null", base.replace("flag S2", "flag S2 S3"), base.replace("flag", "mode"), base.replace("flag S2", "flag"),
                        base.replace("S2", "x;y"), base.replace("S2", "9"), base.replace("S2", "$X"), base.replace("python3", "./python3"),
                        base.replace("python3", "/tmp/x/python3"), base.replace("python3", "python3 -E -q"), "python3 " + base,
                        base.replace("S2", "S6"), base.replace("S2", "s6"), base.replace("S2", "'*'"), base.replace("S2", "*")):
                self.assertFalse(CI._headless_flag_call(cmd, self.root, self.root), cmd)
            os.environ.pop("LAIATH_HEADLESS_GOAL")
            self.assertFalse(CI._headless_flag_call(base, self.root, self.root))                       # not headless
            os.environ["LAIATH_HEADLESS_GOAL"] = "true"
            self.assertFalse(CI._headless_flag_call(base, self.root, self.root))                       # only the value 1
        finally:
            if old is None:
                os.environ.pop("LAIATH_HEADLESS_GOAL", None)
            else:
                os.environ["LAIATH_HEADLESS_GOAL"] = old

    def test_the_other_ways_to_switch_a_gate_off_stay_denied_headless(self):
        os.makedirs(os.path.join(self.root, ".claude"))
        for cmd in ("echo '*:9999999999' > .laiath/.claim-gates-off", "rm -f .laiath/.claim-gates-off", "tee .laiath/.claim-gates-off",
                    "echo 'CLAIM_GATE_BYPASS=*:9' >> .claude/settings.local.json",
                    "python3 %s mode off" % FUNNEL, "python3 %s mode full --reason x" % FUNNEL,
                    "rm -rf .laiath/.claim-ledger", "echo x > .laiath/.claim-ledger/s1.jsonl",
                    "rm -f %s" % os.path.join(self.home, ".laiath", ".claim-audit", "seal.key")):
            self.denied(cmd)

    def test_a_glob_spelling_of_the_script_stays_denied_headless(self):
        for cmd in ('python3 .laiath/scripts/claim_f*.py flag S2 --minutes 5 --reason "why"',):
            self.denied(cmd)
            self.deny_of(self.run_hook(self.bash(cmd)))                                    # and interactive

    def test_the_python_api_call_has_the_same_verdict_headless_and_interactive(self):
        cmd = 'python3 -c "import claim_funnel; claim_funnel.flag(\'.\', \'*\', 60)"'
        self.assertEqual(self.run_hook(self.bash(cmd), env=HEADLESS) == "", self.run_hook(self.bash(cmd)) == "")

    def test_the_deny_text_names_the_headless_way_and_the_interactive_text_is_unchanged(self):
        flag = 'python3 %s flag S2 --minutes 5 --reason "why"' % FUNNEL
        reason = self.denied(flag + " && echo done")
        self.assertIn(FLAG_NOTE, reason)
        for line in reason.splitlines():
            self.assertLessEqual(len(line.encode("utf-8")), 400, line)
        self.assertIn(FLAG_NOTE, self.denied("echo '*:9' > .laiath/.claim-gates-off"))
        self.assertNotIn(FLAG_NOTE, self.denied("python3 %s mode off" % FUNNEL))
        self.assertNotIn(FLAG_NOTE, self.denied("rm -rf .laiath/.claim-ledger"))
        plain = self.deny_of(self.run_hook(self.bash(flag + " && echo done")))["hookSpecificOutput"]["permissionDecisionReason"]
        self.assertNotIn(FLAG_NOTE, plain)
        self.assertNotIn("each call leaves a record", plain)

    def test_every_headless_deny_family_names_the_exit_once_and_the_interactive_text_does_not(self):
        os.makedirs(os.path.join(self.root, ".claude"))
        self.passed()
        flag = 'python3 %s flag S2 --minutes 5 --reason "why"' % FUNNEL
        families = {
            "bash marker": (self.bash("rm -rf .laiath/.claim-ledger"), None),
            "bash marker, gate switch": (self.bash(flag + " && echo done"), FLAG_NOTE),
            "protected path write": (self.write(os.path.join(self.ledger, "s1.jsonl")), None),
            "launch": (self.bash("claude -p 'claim_ids: c9\nx' --agent kernel-design-impl"), None),
        }
        for name, (payload, note) in families.items():
            reason = _joined(self.deny_of(self.run_hook(payload, env=HEADLESS))["hookSpecificOutput"]["permissionDecisionReason"])
            self.assertEqual(reason.count(EXIT_NOTE), 1, (name, reason))
            if note:
                self.assertIn(note, reason, name)                                                  # the gate-switch note stays beside it
            plain = _joined(self.deny_of(self.run_hook(payload))["hookSpecificOutput"]["permissionDecisionReason"])
            self.assertNotIn("skip it, list it as blocked", plain, name)                           # positive control: the clause is the headless variable's
            self.assertLessEqual(len(reason.encode("utf-8")), 1300, name)

    def test_bash_verdict_lifts_only_the_flag_marker_and_only_headless(self):
        import _claim_integrity as CI
        ok = 'python3 %s flag S2 --minutes 30 --reason "why"' % FUNNEL
        old = os.environ.get("LAIATH_HEADLESS_GOAL")
        try:
            os.environ.pop("LAIATH_HEADLESS_GOAL", None)
            self.assertEqual(CI.bash_verdict(ok, self.root, self.root)["marker"], "claim_funnel flag")          # positive control: not headless, the marker stands
            os.environ["LAIATH_HEADLESS_GOAL"] = "1"
            self.assertEqual(CI.bash_verdict(ok, self.root, self.root), {"marker": None, "ro": True})
            self.assertEqual(CI.bash_verdict(ok, None, None)["marker"], "claim_funnel flag")                      # no project root: no exemption
            self.assertEqual(CI.bash_verdict("python3 %s flag S2 --reason x && rm -rf .laiath/.claim-ledger" % FUNNEL, self.root, self.root)["marker"],
                             "claim_funnel flag")
            self.assertEqual(CI.bash_verdict("rm -rf .laiath/.claim-ledger", self.root, self.root)["marker"], ".claim-ledger")
            self.assertEqual(CI.bash_verdict("python3 %s mode off" % FUNNEL, self.root, self.root)["marker"], "claim_funnel mode")
        finally:
            if old is None:
                os.environ.pop("LAIATH_HEADLESS_GOAL", None)
            else:
                os.environ["LAIATH_HEADLESS_GOAL"] = old


if __name__ == "__main__":
    unittest.main()
