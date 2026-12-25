#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
claim-step-gate.py as the harness runs it (`python -I -S`, PreToolUse payload on stdin, exit 0): the deny JSON of a held dispatch
(`hookSpecificOutput.permissionDecision = "deny"`, `systemMessage`) and nothing else on stdout, an allow printing nothing, the rows
reaching the real ledger, the fast path (out of scope or no ledger file: nothing created), the kill switch, fail open on a crash,
a lock timeout, a kill by the timeout (A07: at the lock, after the lock is held, in the middle of an append, after the append and
before the print), a ledger that is a directory, garbage and invalid UTF-8 on stdin, the `cwd` field when `CLAUDE_PROJECT_DIR` is
unset, a deny whose spool write failed (printed once, the loss named in its systemMessage), a closed stdout, the second gate that
denies the same call (`implement-dispatch-gate.py`), and the canary registration next to S1, S2, S3 and S5. The hook-level rows of
the S4 outcome table (A01 spool, A03, A06, A07, A09, A10, A11, A12, D02) are named by id here; the rest of the table is in
`test_claim_step_gate.py`; the 50 MB payload and the stdin cap are in `test_claim_stdin_cap.py`. The kills are real process kills
(a wrapper that stalls at the named point, then SIGKILL), not a simulated exception; the real `claude -p` kill by the timeout is a
manual canary, not run here.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_step_gate_hook.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_step_gate_hook.py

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
import _claim_fold as F  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "claim-step-gate.py")
OWNER = "s1:a1"
MAIN = "s1:main"
FINDING = {"scope": "core", "impact": "part", "cost": "S"}
T3 = S.const("T3_hold_step_s")
PROVE = "main:Agent,subagent:Agent"


class HookCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))
        self.t0 = time.time() - 100

    def add(self, kind, cid, at, data, owner=OWNER):
        L.append(self.root, "s1", kind, cid, owner, data, at=at)

    def blocker(self, cid="c1", typ="implement", **kw):
        """A FAIL claim, declared critical, that gates `typ`."""
        self.add("declared", cid, self.t0, {"text": "the cache is bounded", "evidence": ["cmd:pytest -q"], "claim_kind": "other",
                                            "label": cid, "critical": True, "downstream": typ, **kw})
        self.add("dispatched", cid, self.t0 + 1, {"round": 1})
        for i in range(2):
            self.add("verdict", cid, self.t0 + 2 + i, {"round": 1, "revision": 1, "seat": f"s{i}", "verdict": "REFUTE", "prompt_ok": True,
                                                       "finding": FINDING})

    def standing(self, typ="implement", cid="c900"):
        """CA-2 (G3): the null check is default-on, so an allow needs one PASS claim of the dispatched type, cited in the prompt."""
        self.add("declared", cid, self.t0 - 5, {"text": f"standing claim {cid}", "evidence": ["cmd:pytest -q"], "claim_kind": "other",
                                                 "label": cid, "critical": False, "downstream": typ})
        self.add("dispatched", cid, self.t0 - 4, {"round": 1})
        for i in range(2):
            self.add("verdict", cid, self.t0 - 3 + i, {"round": 1, "revision": 1, "seat": f"s{i}", "verdict": "CONFIRM", "prompt_ok": True})

    def payload(self, typ="implement", **kw):
        p = {"session_id": "s1", "hook_event_name": "PreToolUse", "cwd": self.root, "tool_name": "Agent", "tool_use_id": "tu1",
             "tool_input": {"subagent_type": typ, "prompt": "claim_ids: c900\ndo the work"}}
        p.update(kw)
        return p

    def fault_recs(self, frag=None, mode="open"):
        """The `claim-step-gate` records of the fault log under the test root (the proof the fault happened, now that open mode prints nothing)."""
        with open(os.path.join(self.root, "hook-errors.jsonl"), encoding="utf-8") as fh:
            recs = [json.loads(ln) for ln in fh if ln.strip()]
        return [r for r in recs if r["hook"] == "claim-step-gate" and r["mode"] == mode and (frag is None or frag in r["msg"] or frag in r["exc_type"])]

    def env(self, extra=None, prove=PROVE):
        e = {k: v for k, v in os.environ.items() if k not in ("CLAIM_GATE_BYPASS", "CLAIM_GATE_PROVE", "CLAUDE_PROJECT_DIR",
                                                              "LAIATH_HOOK_FAULT", "LAIATH_HEADLESS_GOAL")}
        e["CLAUDE_PROJECT_DIR"] = self.root
        e["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        if prove:
            e["CLAIM_GATE_PROVE"] = prove
        e.update(extra or {})
        return {k: v for k, v in e.items() if v is not None}                    # an extra value None removes the variable

    def run_hook(self, payload, env=None, raw=None, timeout=30, prove=PROVE, cwd=None):
        data = raw if isinstance(raw, bytes) else (raw if raw is not None else json.dumps(payload)).encode()
        r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=data, cwd=cwd,
                           capture_output=True, env=self.env(env, prove), timeout=timeout)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        return r.stdout.decode()

    def deny_of(self, out, lost_note=False):
        obj = json.loads(out)
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-step-gate.py dropped the user-only systemMessage companion on a deny;
        # failure was "Lists differ: ['hookSpecificOutput'] != ['hookSpecificOutput', 'systemMessage']"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (systemMessage only for a closed fault); action: test edited (key set and the reason's M1 head are still asserted).
        self.assertEqual(sorted(obj), ["hookSpecificOutput", "systemMessage"] if lost_note else ["hookSpecificOutput"], out)
        hso = obj["hookSpecificOutput"]
        self.assertEqual(sorted(hso), ["hookEventName", "permissionDecision", "permissionDecisionReason"], out)
        self.assertEqual((hso["hookEventName"], hso["permissionDecision"]), ("PreToolUse", "deny"))
        self.assertTrue(hso["permissionDecisionReason"].startswith("claim-step-gate: denied (step_"), out)
        self.assertNotIn("decision", obj)
        return obj

    def only_system_message(self, out):
        if out:
            obj = json.loads(out)
            self.assertEqual(obj["systemMessage"][:10], "HOOK-ERROR", out)
            self.assertNotIn("permissionDecision", out)              # a visible failure, never a deny (the helper adds `additionalContext`)

    def rows(self):
        return L.read_rows(self.root, "s1")[0]

    def kinds(self):
        return [r["kind"] for r in self.rows()]

    def hold(self, now=None):
        return F.fold(self.rows(), now or time.time()).step_hold("c1", "implement")


class TestStdout(HookCase):
    def test_a_blocking_claim_denies_with_the_json_and_writes_the_hold_rows(self):
        self.blocker()
        obj = self.deny_of(self.run_hook(self.payload()))
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-step-gate.py no longer prints a user-only systemMessage on a deny; failure was "KeyError: 'systemMessage'";
        # verdict: TEST-WRONG (the same head is asserted on permissionDecisionReason; deny_of asserts no systemMessage); evidence: SID-009 M3; action: test edited.
        self.assertEqual(obj["hookSpecificOutput"]["permissionDecisionReason"].split(" \u2014 ")[0], "claim-step-gate: denied (step_hold)")
        self.assertIn("c1 (FAIL", obj["hookSpecificOutput"]["permissionDecisionReason"])
        self.assertEqual(self.kinds()[-2:], ["step_denied", "hold_opened_step"])
        sd = self.rows()[-2]
        self.assertEqual((sd["owner"], sd["data"]), (MAIN, {"type": "implement", "blockers": ["c1"], "standing": False, "caller": "main", "kind": "step_hold"}))
        self.assertEqual(self.hold()["state"], "open")
        self.deny_of(self.run_hook(self.payload()))                                             # a repeat: only `step_denied`
        self.assertEqual(self.kinds()[-1], "step_denied")
        self.assertEqual(self.kinds().count("hold_opened_step"), 1)

    def test_s4_G_an_allow_prints_nothing(self):
        self.assertEqual(self.run_hook(self.payload("not-a-downstream-type")), "")              # no ledger at all, a type the hook does not decide
        self.blocker("c1", "check")
        self.standing("implement")
        self.assertEqual(self.run_hook(self.payload("implement")), "")                          # a blocker of another type
        self.add("declared", "c2", self.t0, {"text": "x", "claim_kind": "other", "downstream": "implement"})
        self.assertEqual(self.run_hook(self.payload("implement")), "")                          # a routine claim of the type
        self.assertEqual(self.run_hook(self.payload("implement"), env={"CLAIM_GATE_BYPASS": f"S4:{int(time.time()) + 600}"}), "")

    def test_a_subagent_caller_gets_the_sub_text_and_its_own_owner(self):
        self.blocker()
        obj = self.deny_of(self.run_hook(self.payload(agent_id="a9")))
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-step-gate.py no longer prints a user-only systemMessage on a deny; failure was "KeyError: 'systemMessage'";
        # verdict: TEST-WRONG (the same head is asserted on permissionDecisionReason; deny_of asserts no systemMessage); evidence: SID-009 M3; action: test edited.
        self.assertTrue(obj["hookSpecificOutput"]["permissionDecisionReason"].startswith("claim-step-gate: denied (step_hold_sub"), obj)
        self.assertEqual(self.rows()[-2]["owner"], "s1:a9")
        self.assertEqual(self.rows()[-2]["data"]["caller"], "subagent")

    def test_s4_A12_an_unproved_combination_allows_and_records_one_gap(self):
        import shutil
        self.blocker()
        sub = dict(self.payload(), agent_id="a1")
        # Live schema proves subagent:Agent, so create a temporary hooks copy with subagent:Agent removed from deny_delivery_proved
        hooks_copy = os.path.join(self.root, "_unproved_hooks")
        shutil.copytree(HOOKS_DIR, hooks_copy, ignore=shutil.ignore_patterns("tests", "__pycache__"))
        sp = os.path.join(hooks_copy, "claim_schema.json")
        with open(sp, encoding="utf-8") as f:
            sc = json.load(f)
        sc["deny_delivery_proved"] = [x for x in sc["deny_delivery_proved"] if x != "subagent:Agent"]
        with open(sp, "w", encoding="utf-8") as f:
            json.dump(sc, f)
        unprov_hook = os.path.join(hooks_copy, "claim-step-gate.py")
        for _ in range(2):
            r = subprocess.run([sys.executable, "-I", "-S", unprov_hook], input=json.dumps(sub).encode(),
                               capture_output=True, env=self.env(prove=None), timeout=30)
            self.assertEqual((r.returncode, r.stdout.decode()), (0, ""))
        gaps = [r for r in self.rows() if r["kind"] == "hook_gap"]
        self.assertEqual([g["data"] for g in gaps], [{"kind": "combo_unproved", "combo": "subagent:Agent", "slice": "S4"}])
        self.assertNotIn("step_denied", self.kinds())
        self.assertNotIn("hold_opened_step", self.kinds())

    def test_s4_A11_a_missing_tool_use_id_records_one_gap_and_still_decides(self):
        self.blocker()
        p = self.payload()
        del p["tool_use_id"]
        self.deny_of(self.run_hook(p))
        self.deny_of(self.run_hook(p))
        gaps = [r["data"] for r in self.rows() if r["kind"] == "hook_gap"]
        self.assertEqual(gaps, [{"kind": "field_unreadable", "what": "tool_use_id", "slice": "S4"}])

    def test_the_lazy_rows_of_an_expired_hold_join_the_allow(self):
        self.t0 = time.time() - T3 - 300                                            # a ledger old enough for T3 to have passed
        self.blocker()
        self.standing()
        opened = self.t0 + 10
        self.add("step_denied", "c1", opened, {"type": "implement", "blockers": ["c1"], "standing": False, "caller": "main"}, MAIN)
        self.add("hold_opened_step", "c1", opened, {"type": "implement", "source": "deny"}, MAIN)
        self.assertEqual(self.run_hook(self.payload()), "")                                     # T3 passed: released
        k = self.kinds()
        self.assertEqual((k.count("hold_expired"), k.count("gate_released")), (1, 1))
        self.assertEqual(self.run_hook(self.payload()), "")
        self.assertEqual(self.kinds().count("hold_expired"), 1)                                  # idempotent
        self.assertEqual(self.hold()["state"], "released")

    def test_s4_G_an_irreversible_claim_stays_denied_after_t3_through_the_hook(self):
        self.t0 = time.time() - T3 - 300
        self.blocker(irrev=True)
        opened = self.t0 + 10
        self.add("hold_opened_step", "c1", opened, {"type": "implement", "source": "deny"}, MAIN)
        obj = self.deny_of(self.run_hook(self.payload()))
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-step-gate.py no longer prints a user-only systemMessage on a deny; failure was "KeyError: 'systemMessage'";
        # verdict: TEST-WRONG (the same head is asserted on permissionDecisionReason; deny_of asserts no systemMessage); evidence: SID-009 M3; action: test edited.
        self.assertTrue(obj["hookSpecificOutput"]["permissionDecisionReason"].startswith("claim-step-gate: denied (step_dropped"), obj)
        self.assertEqual(self.kinds().count("step_dropped"), 1)
        self.assertTrue(self.rows()[-1]["data"]["standing"])
        self.deny_of(self.run_hook(self.payload()))
        self.assertEqual(self.kinds().count("step_dropped"), 1)

    def test_r15_step_gate_per_type_in_the_hook(self):
        self.blocker("c1", "implement")
        self.blocker("c2", "kernel-implement")
        self.standing("plan")
        self.deny_of(self.run_hook(self.payload("implement")))
        self.assertEqual(self.rows()[-2]["data"]["blockers"], ["c1"])
        self.deny_of(self.run_hook(self.payload("kernel-implement")))
        self.assertEqual(self.rows()[-2]["data"]["blockers"], ["c2"])
        self.assertEqual(self.run_hook(self.payload("plan")), "")

    def test_r16_standing_deny_exit_text_names_a_decision_in_the_hook(self):
        self.t0 = time.time() - T3 - 300
        self.blocker(irrev=True)
        self.add("hold_opened_step", "c1", self.t0 + 10, {"type": "implement", "source": "deny"}, MAIN)
        reason = self.deny_of(self.run_hook(self.payload()))["hookSpecificOutput"]["permissionDecisionReason"]
        self.assertIn("record a decision for the claim at your next stop", reason)

    def test_r17_reversible_hold_released_at_t3_in_the_hook(self):
        self.t0 = time.time() - T3 + 100
        self.blocker()
        self.add("hold_opened_step", "c1", self.t0 + 10, {"type": "implement", "source": "deny"}, MAIN)
        self.deny_of(self.run_hook(self.payload()))                                             # 90 s before T3
        self.assertEqual(self.hold()["opened"], self.t0 + 10)                                    # the repeat deny kept the first opening
        self.t0 = time.time() - T3 - 300                                                        # the same shape, T3 passed
        os.remove(L.ledger_path(self.root, "s1"))
        self.blocker()
        self.standing()
        self.add("hold_opened_step", "c1", self.t0 + 10, {"type": "implement", "source": "deny"}, MAIN)
        self.assertEqual(self.run_hook(self.payload()), "")
        self.assertEqual(self.hold()["state"], "released")

    def test_r38_close_releases_in_the_hook(self):
        self.blocker()
        self.deny_of(self.run_hook(self.payload()))
        self.standing()
        self.add("amended", "c1", time.time() - 50, {"text": "fixed text", "reason": "fixed it"})
        self.add("dispatched", "c1", time.time() - 49, {"round": 1})
        for i in range(2):
            self.add("verdict", "c1", time.time() - 48 + i, {"round": 1, "revision": 2, "seat": f"s{i}", "verdict": "CONFIRM", "prompt_ok": True})
        self.assertEqual(self.run_hook(self.payload()), "")
        self.assertIn("step_released", self.kinds())

    def test_r41_headerless_denied_with_a_hold_when_blockers_exist(self):
        self.blocker()
        p = self.payload()
        p["tool_input"]["prompt"] = ""
        self.deny_of(self.run_hook(p))
        self.assertEqual(self.hold()["state"], "open")


class TestEntry(HookCase):
    def test_s4_A01_session_id_unreadable_is_spooled_never_in_a_ledger(self):
        self.blocker()
        n = len(self.rows())
        for sid in (None, "", 5, ["x"]):
            self.assertEqual(self.run_hook(self.payload(session_id=sid)), "")
        self.assertEqual(len(self.rows()), n)
        names = os.listdir(L.ledger_dir(self.root))
        self.assertFalse([x for x in names if x.startswith("None") or x.startswith("nosession")], names)
        with open(os.path.join(L.ledger_dir(self.root), "gaps.jsonl"), encoding="utf-8") as f:
            gaps = [json.loads(x) for x in f if x.strip()]
        self.assertTrue([g for g in gaps if g.get("kind") == "field_unreadable" and g.get("what") == "session_id" and g.get("session") is None], gaps)

    def test_s4_A02_out_of_scope_calls_are_untouched_and_read_no_ledger(self):
        self.blocker()
        n = len(self.rows())
        for p in (self.payload(tool_name="Skill"), self.payload(tool_name="Bash"), self.payload("nope"), self.payload(" implement"),
                  self.payload(tool_input="x"), self.payload(tool_input=None), self.payload(tool_name=None)):
            self.assertEqual(self.run_hook(p), "")
        self.assertEqual(len(self.rows()), n)
        self.assertIn('"permissionDecision": "deny"', self.run_hook(self.payload(tool_name="Task")))      # the alias is gated

    def test_s4_A10_a_call_the_hook_does_not_decide_writes_nothing_and_creates_no_ledger(self):
        self.assertEqual(self.run_hook(self.payload("not-a-downstream-type")), "")
        self.assertFalse(os.path.exists(L.ledger_path(self.root, "s1")))
        self.assertFalse(os.path.exists(os.path.join(L.ledger_dir(self.root), "s1.lock")))

    def test_ca5b_the_hook_entry_reaches_the_null_check_with_no_ledger_file_and_no_env(self):
        """CA-5b item 5 (G3, G8): a session with no ledger file and no `CLAIM_ENFORCE_NULL_CHECK` is denied for `kernel-implement` (a null-check
        type the old early return never reached) and for `implement` run with an empty HOME; a type that is not downstream is never blocked."""
        self.assertFalse(os.path.exists(L.ledger_path(self.root, "s1")))
        env_free = self.env()
        self.assertNotIn("CLAIM_ENFORCE_NULL_CHECK", env_free)
        out = self.run_hook(self.payload("kernel-implement"))
        obj = self.deny_of(out)
        self.assertTrue(obj["hookSpecificOutput"]["permissionDecisionReason"].startswith("claim-step-gate: denied (step_null_claims"), out)
        self.assertEqual(self.kinds(), ["step_denied"])
        self.assertEqual(self.rows()[0]["data"]["type"], "kernel-implement")
        with tempfile.TemporaryDirectory() as empty_home, tempfile.TemporaryDirectory() as root2:
            os.makedirs(os.path.join(root2, ".laiath"))
            pl = dict(self.payload("implement"), cwd=root2)
            out = self.run_hook(pl, env={"HOME": empty_home, "USERPROFILE": empty_home, "CLAUDE_PROJECT_DIR": root2})
            obj = self.deny_of(out)
            self.assertTrue(obj["hookSpecificOutput"]["permissionDecisionReason"].startswith("claim-step-gate: denied (step_null_claims"), out)
            self.assertEqual([r["kind"] for r in L.read_rows(root2, "s1")[0]], ["step_denied"])
        before = sorted(os.listdir(L.ledger_dir(self.root)))
        for typ in ("claim-reviewer", "claim-audit-dispatcher", "not-a-downstream-type"):
            self.assertEqual(self.run_hook(self.payload(typ)), "", typ)             # never blocked
        self.assertEqual(sorted(os.listdir(L.ledger_dir(self.root))), before)

    def test_ca5b_the_null_deny_text_says_a_claim_is_mandatory_and_names_the_two_ways_out(self):
        """CA-5b item 6: the schema text of `step_null_claims` matches CA-2's real deny (a claim is mandatory: register one with
        claim-audit-dispatcher, or cite a standing PASS id), not the old "no confirmed design claims in the claim ledger"."""
        reason = self.deny_of(self.run_hook(self.payload("kernel-implement")))["hookSpecificOutput"]["permissionDecisionReason"]
        self.assertIn("a claim is mandatory", reason)
        self.assertIn("register one with claim-audit-dispatcher", reason)
        self.assertIn("standing PASS", reason)
        self.assertNotIn("no confirmed design claims", reason)
        self.assertNotIn("code-modifying agent", reason)                            # every downstream type is gated, not only a code-modifying one

    def test_ca5b_every_null_check_type_is_denied_by_the_hook_entry_with_no_ledger_file(self):
        import _claim_schema as S
        types = S.schema()["null_check_types"]
        self.assertEqual(len(types), 3, types)
        for i, typ in enumerate(types):
            sid = "sess%d" % i
            out = self.run_hook(dict(self.payload(typ), session_id=sid))
            self.assertTrue(self.deny_of(out)["hookSpecificOutput"]["permissionDecisionReason"].startswith("claim-step-gate: denied (step_null_claims"), (typ, out))
            self.assertEqual([r["data"]["type"] for r in L.read_rows(self.root, sid)[0]], [typ])

    def test_s4_A03_the_kill_switch_allows_and_records_flag_off_once(self):
        self.blocker()
        env = {"CLAIM_GATE_BYPASS": f"S4:{int(time.time()) + 600}"}
        for _ in range(2):
            self.assertEqual(self.run_hook(self.payload(), env=env), "")
        k = self.kinds()
        self.assertEqual((k.count("flag_off"), k.count("step_denied")), (1, 0))
        self.assertEqual(self.rows()[-1]["data"]["slice"], "S4")
        self.deny_of(self.run_hook(self.payload(), env={"CLAIM_GATE_BYPASS": f"S1:{int(time.time()) + 600}"}))
        self.deny_of(self.run_hook(self.payload(), env={"CLAIM_GATE_BYPASS": "S4:not-a-time"}))
        self.assertIn("bypass", self.kinds())
        self.assertEqual(self.run_hook(self.payload(), env={"CLAIM_GATE_BYPASS": f"*:{int(time.time()) + 600}"}), "")


class TestFailOpen(HookCase):
    def test_garbage_stdin_fails_open_visibly_or_silently_never_with_context(self):
        for raw in (b"", b"not json", b"[1]", b"null", b"5", b"\xff\xfe\x00", b'{"session_id": "s1"', b"{" * 100000):
            self.only_system_message(self.run_hook(None, raw=raw))

    def test_s4_A09_an_injected_fault_fails_open_with_a_system_message_only(self):
        self.blocker()
        out = self.run_hook(self.payload(), env={"LAIATH_HOOK_FAULT": "claim-step-gate"})
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(out, "")
        self.assertEqual(len(self.fault_recs("HookFault")), 1)          # the injected fault happened: one open record (a silent pass leaves none)
        self.assertEqual(self.kinds().count("step_denied"), 0)

    def test_a_ledger_that_is_a_directory_fails_open_visibly(self):
        os.makedirs(L.ledger_path(self.root, "s1"))
        out = self.run_hook(self.payload())
        self.only_system_message(out)

    def test_s4_A06_a_lock_timeout_allows_writes_no_row_and_is_spooled(self):
        self.blocker()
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
        self.deny_of(self.run_hook(self.payload()))
        self.assertIn("lock_timeout", self.kinds())

    def test_s4_A07_a_kill_while_it_waits_for_the_lock_leaves_no_deny_and_prints_nothing(self):
        self.blocker()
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
            self.assertIsNone(proc.poll())                                      # waiting for the lock inside its budget
            proc.kill()
            out = proc.stdout.read().decode()
            proc.wait()
            proc.stdout.close()
            proc.stderr.close()
        finally:
            os.close(fd)
        self.assertEqual(out, "")
        self.assertEqual(len(self.rows()), n)
        self.deny_of(self.run_hook(self.payload()))                              # the next call starts from an intact ledger

    def test_null_claims_denies_implement_on_empty_ledger(self):
        env = {"CLAIM_ENFORCE_NULL_CHECK": "1"}
        out = self.run_hook(self.payload("implement"), env=env)
        obj = self.deny_of(out)
        self.assertTrue(obj["hookSpecificOutput"]["permissionDecisionReason"].startswith("claim-step-gate: denied (step_null_claims"), out)
        self.assertEqual(self.kinds()[-1], "step_denied")

    def test_r1_c4_invalid_utf8_on_stdin_is_replaced_not_refused(self):
        self.blocker()
        raw = json.dumps(self.payload()).encode().replace(b"do the work", b"do\xff\xfe the work")      # bytes that are no UTF-8, inside valid JSON
        self.assertIn(b"\xff", raw)
        obj = self.deny_of(self.run_hook(None, raw=raw))
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-step-gate.py no longer prints a user-only systemMessage on a deny; failure was "KeyError: 'systemMessage'";
        # verdict: TEST-WRONG (the same head is asserted on permissionDecisionReason; deny_of asserts no systemMessage); evidence: SID-009 M3; action: test edited.
        self.assertTrue(obj["hookSpecificOutput"]["permissionDecisionReason"].startswith("claim-step-gate: denied (step_hold"), obj)
        self.assertEqual(self.kinds()[-2:], ["step_denied", "hold_opened_step"])

    def test_r1_c4_the_cwd_field_finds_the_project_when_no_project_dir_is_set(self):
        self.blocker()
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
            self.assertTrue(self.deny_of(out)["hookSpecificOutput"]["permissionDecisionReason"].startswith("claim-step-gate: denied (step_hold"))        # the payload cwd, not the process cwd
            n = len(self.rows())
            self.assertEqual(self.run_hook(self.payload(cwd=elsewhere), env={"CLAUDE_PROJECT_DIR": None}, cwd=sub), "")   # a cwd with no project
            self.assertEqual(len(self.rows()), n)

    def test_r1_c4_a_failed_spool_write_rides_with_a_deny_and_is_printed_once(self):
        self.blocker()
        out = self.run_wrapper(SPOOL_WRAPPER, self.payload())
        self.assertEqual(out.count("\n"), 1, out)                                                    # one JSON line: the deny is not printed twice
        obj = self.deny_of(out, lost_note=True)
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-step-gate.py emit_deny prints the stripped fault note alone (no decision text before it); failure was "False is not true" on endswith(" HOOK-ERROR ...");
        # verdict: TEST-WRONG; evidence: SID-009 M3 (a closed fault line is the only systemMessage); action: test edited to equality on the whole message.
        self.assertEqual(obj["systemMessage"], "HOOK-ERROR claim-step-gate record-lost: probe: OSError: spool-probe-xyz", obj)
        self.assertEqual(self.kinds()[-2:], ["step_denied", "hold_opened_step"])                      # the decision and its rows are kept

    def test_r1_c4_a_failed_spool_write_with_an_allow_is_a_visible_hook_error(self):
        self.blocker("c1", "check")                                                                   # a blocker of another type: allow
        self.standing("implement")
        out = self.run_wrapper(SPOOL_WRAPPER, self.payload("implement"))
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "'GapNotRecorded' not found in ''"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); the lost spool write stays in the fault log and telemetry; action: test edited.
        self.assertEqual(out, "")
        self.assertEqual(len(self.fault_recs("spool-probe-xyz")), 1)    # the swallowed spool write is in the fault log
        self.assertEqual(len(self.fault_recs("GapNotRecorded")), 1)

    def test_r1_c6_a_closed_stdout_exits_zero_and_the_failure_is_recorded(self):
        self.blocker()
        r = subprocess.run(["bash", "-c", 'exec 1>&-; exec "$@"', "bash", sys.executable, "-I", "-S", HOOK], input=json.dumps(self.payload()).encode(),
                           capture_output=True, env=self.env(), timeout=30)
        self.assertEqual((r.returncode, r.stdout), (0, b""), r.stderr.decode())
        with open(os.path.join(self.root, "hook-errors.jsonl"), encoding="utf-8") as f:
            recs = [json.loads(x) for x in f if x.strip()]
        self.assertTrue([x for x in recs if x["hook"] == "claim-step-gate" and x["mode"] == "open"], recs)       # recorded, never silent

    def run_wrapper(self, source, payload, extra_args=()):
        wrapper = os.path.join(self.root, "wrapper.py")
        with open(wrapper, "w", encoding="utf-8") as f:
            f.write(source)
        r = subprocess.run([sys.executable, "-I", "-S", wrapper, HOOKS_DIR, HOOK, *extra_args], input=json.dumps(payload).encode(),
                           capture_output=True, env=self.env(), timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        return r.stdout.decode()

    def kill_at(self, point):
        """Run the hook with a stall at `point` ('decide': inside the lock before any read; 'append': after a torn half row was written;
        'print': after the append, before the deny is printed), SIGKILL it while it stalls there, return what it had printed."""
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
            self.assertIsNone(proc.poll())                                          # alive: stalled at the point, holding what it holds there
            proc.kill()
            out = proc.stdout.read().decode()
            proc.wait()
        finally:
            for pipe in (proc.stdout, proc.stderr):
                pipe.close()
        return out

    def test_s4_A07_a_kill_after_the_hook_holds_the_lock_leaves_no_deny_and_the_ledger_intact(self):
        self.blocker()
        n = len(self.rows())
        t = time.time()
        self.assertEqual(self.kill_at("decide"), "")                                 # killed inside the lock, before it read or wrote anything
        self.assertEqual(len(self.rows()), n)
        self.deny_of(self.run_hook(self.payload()))                                  # the lock was released by the kill: no wait out of lock_wait_s
        self.assertLess(time.time() - t, 20)
        self.assertEqual(self.kinds()[-2:], ["step_denied", "hold_opened_step"])

    def test_s4_A07_a_kill_in_the_middle_of_the_append_leaves_a_torn_tail_the_next_call_cuts(self):
        self.blocker()
        n = len(self.rows())
        self.assertEqual(self.kill_at("append"), "")
        with open(L.ledger_path(self.root, "s1"), "rb") as f:
            self.assertIn(b'"seq": 99', f.read())                                    # the half row is on disk
        self.assertEqual(len(self.rows()), n)                                        # a torn tail is no row
        self.deny_of(self.run_hook(self.payload()))
        with open(L.ledger_path(self.root, "s1"), "rb") as f:
            self.assertNotIn(b'"seq": 99', f.read())                                 # cut by the next call
        self.assertEqual(self.kinds()[-2:], ["step_denied", "hold_opened_step"])

    def test_s4_A07_a_kill_after_the_append_before_the_print_leaves_the_rows_and_no_output(self):
        self.blocker()
        self.assertEqual(self.kill_at("print"), "")                                  # nothing printed: the harness sees no decision, an allow
        self.assertEqual(self.kinds()[-2:], ["step_denied", "hold_opened_step"])     # the rows were already appended
        self.assertEqual(self.hold()["state"], "open")
        self.deny_of(self.run_hook(self.payload()))                                  # the next call: the deny is printed, the hold is not opened twice
        self.assertEqual(self.kinds()[-1], "step_denied")
        self.assertEqual(self.kinds().count("hold_opened_step"), 1)

    def test_a_torn_ledger_tail_is_cut_and_the_hold_still_decides(self):
        self.blocker()
        with open(L.ledger_path(self.root, "s1"), "ab") as f:
            f.write(b'{"seq": 99, "kind": "decl')
        self.deny_of(self.run_hook(self.payload()))

    def test_a_failed_spool_write_of_a_spooled_field_gap_is_said_visibly_and_the_next_deny_is_whole(self):
        self.blocker()
        os.makedirs(L.ledger_dir(self.root), exist_ok=True)
        p = self.payload()
        del p["tool_use_id"]                                                      # the shell records a field gap (a ledger row, not a spool line)
        os.mkdir(os.path.join(L.ledger_dir(self.root), "gaps.jsonl"))
        out = self.run_hook(self.payload(session_id=5))                           # a spool line that cannot be written
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(out, "")
        self.assertEqual(len(self.fault_recs("gap field_unreadable")), 1)
        self.deny_of(self.run_hook(p))                                            # the deny itself is whole

    def test_the_helper_import_failure_exits_zero_and_says_so(self):
        import shutil
        d = os.path.join(self.root, "lonely")
        os.mkdir(d)
        lone = os.path.join(d, "claim-step-gate.py")
        shutil.copy(HOOK, lone)                                                   # no _hook_errors.py beside it: the import fails
        r = subprocess.run([sys.executable, "-I", "-S", lone], input=b"{}", capture_output=True, env=self.env(), timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        msg = json.loads(r.stdout.decode())["systemMessage"]
        self.assertTrue(msg.startswith("HOOK-ERROR claim-step-gate helper-import "), msg)

    def test_a_failed_append_is_named_in_the_hook_error_and_prints_no_deny(self):
        self.blocker()
        wrapper = os.path.join(self.root, "fail_wrapper.py")
        with open(wrapper, "w", encoding="utf-8") as f:
            f.write(FAIL_WRAPPER)
        r = subprocess.run([sys.executable, "-I", "-S", wrapper, HOOKS_DIR, HOOK], input=json.dumps(self.payload()).encode(),
                           capture_output=True, env=self.env(), timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
        # failure was "JSONDecodeError: Expecting value"; verdict: TEST-WRONG;
        # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
        self.assertEqual(r.stdout.decode().strip(), "")                                # fail open: no deny, no text
        self.assertEqual(len(self.fault_recs("boom-xyz")), 1)                          # the failed append is in the fault log

    def test_emit_deny_says_the_system_message_of_the_decision_else_one_from_the_kind(self):
        import contextlib
        import importlib.util
        import io
        spec = importlib.util.spec_from_file_location("claim_step_gate_under_test", HOOK)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-step-gate.py emit_deny puts a systemMessage only for a fault note (HOOK-ERROR line), never the decision's own text;
        # failure was "KeyError: 'systemMessage'"; verdict: TEST-WRONG (new contract: no key without a note, the stripped note otherwise);
        # evidence: SID-009 M3; action: test edited.
        for result, note, want in (({"text": "r", "kind": "step_hold"}, "", None),
                                   ({"text": "r", "kind": "step_hold", "system": "claim-audit: special"}, " tail", "tail")):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                mod.emit_deny(result, note)
            self.assertEqual(json.loads(buf.getvalue()).get("systemMessage"), want)
            self.assertEqual(json.loads(buf.getvalue())["hookSpecificOutput"]["permissionDecisionReason"], "r")


SPOOL_WRAPPER = """
import runpy, sys
sys.path.insert(0, sys.argv[1])
import _claim_ledger as L
L.note_failure("probe", OSError("spool-probe-xyz"))               # a swallowed spool write, as `_gap` leaves one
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
    import _claim_step as ST

    def step_decision(*a, **k):
        stall()
    ST.step_decision = step_decision
elif point == "append":
    import _claim_ledger as L

    def _write_batch(root, session, last, specs):
        with open(L.ledger_path(root, session), "ab") as f:
            f.write(b'{"seq": 99, "kind": "step_den')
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


class TestTwoGates(HookCase):
    def test_s4_D02_two_gates_may_deny_one_dispatch(self):
        """`implement-dispatch-gate.py` (R9: an implement dispatch without a ) and S4 both deny the same call: each writes its
        own record, the order is irrelevant and neither reads the other's."""
        self.blocker()
        wp = os.path.join(self.root, ".laiath", "tasks", "t1", "wp")
        os.makedirs(wp)
        for name, text in ((os.path.join(self.root, ".laiath", "tasks", "t1", "task.json"), "{}"), (os.path.join(wp, "WP1.md"), "# WP1\n\nest_calls: 30\n")):
            with open(name, "w", encoding="utf-8") as f:
                f.write(text)
        p = self.payload()
        p["tool_input"]["prompt"] = "work on .laiath/tasks/t1/wp/WP1.md"                               # names a task that uses per-package briefs, cites none
        impl = os.path.join(LIVE_HOOKS_DIR, "implement-dispatch-gate.py")     # live: it finds `.laiath/scripts` from its own place
        env = dict(self.env(), LAIATH_SUBTASKS_FILE=os.path.join(self.root, "subtasks.json"))
        r = subprocess.run([sys.executable, impl], input=json.dumps(p).encode(), capture_output=True, env=env, timeout=30, cwd=self.root)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        first = r.stdout.decode()
        self.assertIn("deny", first)                                                  # the other gate denies this call too
        self.deny_of(self.run_hook(p))
        self.assertEqual(self.kinds()[-2:], ["step_denied", "hold_opened_step"])
        r = subprocess.run([sys.executable, impl], input=json.dumps(p).encode(), capture_output=True, env=env, timeout=30, cwd=self.root)
        self.assertEqual(r.stdout.decode(), first)                                    # S4's rows do not change the other gate's answer


class TestRegistration(unittest.TestCase):
    def _canary(self):
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            return json.load(f)

    def test_settings_register_the_step_gate_next_to_the_other_slices(self):
        canary = self._canary()
        pre = canary["hooks"]["PreToolUse"]
        entries = [(g["matcher"], h) for g in pre for h in g["hooks"] if "claim-step-gate.py" in _reg_text(h)]
        self.assertEqual(len(entries), 1)
        matcher, h = entries[0]
        self.assertEqual(matcher, "Agent|Task")
        self.assertEqual(h["timeout"], S.schema()["constants"]["hook_timeouts_s"]["claim-step-gate"])
        self.assertEqual(h["timeout"], 15)
        self.assertEqual(_reg_text(h), 'python -I -S ${CLAUDE_PROJECT_DIR}/.claude/hooks/claim-step-gate.py')

    def test_s1_s2_s3_s5_and_s7_registrations_stay_beside_it(self):
        canary = self._canary()
        groups = [(ev, g.get("matcher"), [_reg_text(h) for h in g["hooks"] if "/claim-" in _reg_text(h)])   # a list: two groups may share a matcher (the step and pass gates both match Agent|Task)
                  for ev, part in canary["hooks"].items() for g in part if any("/claim-" in _reg_text(h) for h in g["hooks"])]
        text = json.dumps(canary)
        all_hooks = ("claim-write-observer", "claim-dispatch-gate", "claim-verdict-recorder", "claim-author-hold", "claim-main-stop",
                     "claim-step-gate", "claim-pass-gate", "claim-integrity-guard", "claim-handback-ledger", "claim-handback-gate",
                     "claim-concurrency-guard")
        expected_counts = {"claim-handback-ledger": 2}
        for name in all_hooks:
            self.assertEqual(text.count(name + ".py"), expected_counts.get(name, 1), name)
            self.assertTrue(os.path.exists(os.path.join(LIVE_HOOKS_DIR, name + ".py")), name)
        prov = [g for g in groups if any("claim-seal-key-provision.py" in c for c in g[2])]
        # HOOK-CHANGE-TRIAGE 2026-11-29 guard-registration: claim-concurrency-guard.py registered as one more PreToolUse Agent|Task group (commit a23aa6708); failure was "group count (20, 4, {SessionStart}) != pinned (19, 4, ...)"; verdict: TEST-WRONG; evidence: .claude/settings.json:727 registers claim-concurrency-guard.py, a hook the pinned counts (19 groups, 15 non-provisioner groups, 8 PreToolUse groups) predate; action: test edited.
        self.assertEqual((len(groups), len(prov), {g[0] for g in prov}), (20, 4, {"SessionStart"}))   # 12 single-group hooks (adds claim-concurrency-guard; claim-handback-gate; claim-seat-isolation adds one) + 2 claim-handback-ledger groups (PostToolUse Agent + UserPromptSubmit) + 4 SessionStart provisioner groups + 2 AskUserQuestion groups (Pre, Post) holding claim-bypass-approval
        self.assertEqual(sorted(g[1] for g in prov), ["clear", "compact", "resume", "startup"])
        groups = [g for g in groups if g not in prov]
        self.assertEqual(len(groups), 16)                                             # one group per registration, none merged into another's (12 + the two claim-bypass-approval AskUserQuestion groups, )
        for name in all_hooks:
            self.assertEqual(len([g for g in groups if any(name + ".py" in c for c in g[2])]), expected_counts.get(name, 1), name)
            self.assertTrue(all(len(g[2]) == 1 for g in groups), "a group carries more than one claim hook")
        pre = [g for g in groups if g[0] == "PreToolUse"]
        step = [i for i, g in enumerate(pre) if "claim-step-gate.py" in g[2][0]]
        pas = [i for i, g in enumerate(pre) if "claim-pass-gate.py" in g[2][0]]
        self.assertEqual((len(step), len(pas)), (1, 1))
        self.assertLess(step[0], pas[0])                                              # the pass gate runs after the step gate
        self.assertEqual(pre[step[0]][1], pre[pas[0]][1])                             # same matcher, separate groups
        # HOOK-CHANGE-TRIAGE 2026-11-29 guard-registration: claim-concurrency-guard.py registered as one more PreToolUse Agent|Task group (commit a23aa6708); failure was "PreToolUse claim group count 9 != pinned 8"; verdict: TEST-WRONG; evidence: .claude/settings.json:727 registers claim-concurrency-guard.py, a hook the pinned PreToolUse group count 8 predate; action: test edited.
        self.assertEqual(len([g for g in canary["hooks"]["PreToolUse"] if "/claim-" in json.dumps(g)]), 9)   # claim-concurrency-guard + claim-seat-isolation + claim-handback-gate (SubagentHandback) + 5 + the AskUserQuestion group of claim-bypass-approval


def _reg_text(h):
    """Command plus args of one settings.json registration: the merge of the claim-audit and option-pipeline series into the
    exec-form series registers every hook as `"command": "python"` with `"args": ["-I", "-S", "<hook path>"]`."""
    return " ".join([h.get("command", "")] + [str(a) for a in h.get("args", [])])


if __name__ == "__main__":
    unittest.main()
