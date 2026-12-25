#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Follow-up notices for invalid kill-switch lines and C2 bypass / flag-invalid surfacing:

  - `claim-step-gate.py` and `claim-dispatch-gate.py` record `flag-invalid` ONLY as a
    `hook.note` telemetry event (`record_note`; SID-009 M3: no systemMessage on a deny
    without a fault note), keeping all `allow` paths silent (`""`) and
    leaving `emit_allow_updated` unchanged.
  - `claim_funnel.py owners` includes non-`flag-invalid` bypass-only owners with zero
    declared claims or rounds, exposes `c2_bypasses` / `c2_bypass_kinds`, and appends
    `c2_bypasses=<n>(<kinds>)` in CLI output only when `> 0`.
  - `claim_funnel.py status` appends `flag_invalid: <n> invalid kill-switch entry(s) ignored (last=<val>)`
    defaulting missing or empty `value` to `"-"`, leaving output unchanged when `0`.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_followup_notices.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_followup_notices.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT, load_hook  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_ledger as L  # noqa: E402

SCRIPTS_DIR = os.path.join(REPO_ROOT, ".laiath", "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
import claim_funnel as CF  # noqa: E402


STEP_HOOK = load_hook("claim-step-gate.py")
DISPATCH_HOOK = load_hook("claim-dispatch-gate.py")
T0 = 10_000.0


def _entry(**kw):
    e = {
        "label": "l1",
        "claim": "the cache is bounded",
        "claim_kind": "other",
        "criticality": "routine",
        "irreversible_downstream": False,
        "downstream_agent": "none",
        "evidence": ["cmd:pytest -q"],
    }
    e.update(kw)
    return e


def _run_hook_main(mod, payload, root, env=None):
    """Run `mod.main()` in-process with binary stdin and isolated environment."""
    clean_keys = (
        "CLAIM_GATE_BYPASS",
        "CLAIM_GATE_PROVE",
        "CLAIM_GATE_PROVE_UPDATE",
        "CLAIM_GATE_PROVE_REG_UPDATE",
        "CLAUDE_PROJECT_DIR",
        "LAIATH_HOOK_FAULT",
        "LAIATH_HOOK_ERROR_LOG",
        "LAIATH_HEADLESS_GOAL",
    )
    saved = {k: os.environ.get(k) for k in set(clean_keys) | set(env or {})}
    for k in clean_keys:
        os.environ.pop(k, None)
    os.environ["CLAUDE_PROJECT_DIR"] = root
    os.environ["LAIATH_HOOK_ERROR_LOG"] = os.path.join(root, "hook-errors.jsonl")
    for k, v in (env or {}).items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v

    raw = json.dumps(payload).encode("utf-8")
    stdin_wrap = io.TextIOWrapper(io.BytesIO(raw), encoding="utf-8")
    stdout, stderr = io.StringIO(), io.StringIO()
    old_stdin = sys.stdin
    sys.stdin = stdin_wrap
    try:
        with redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                mod.main()
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else 0
                if code != 0:
                    raise AssertionError(f"unexpected non-zero SystemExit({code})")
    finally:
        sys.stdin = old_stdin
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old
    return stdout.getvalue(), stderr.getvalue()


class _TempProjectCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))
        os.makedirs(os.path.join(self.root, ".laiath", "telemetry"))

    def note_events(self, key):
        """`hook.note` telemetry lines with this key (where a silenced notice is recorded now)."""
        path = os.path.join(self.root, ".laiath", "telemetry", "events.ndjson")
        if not os.path.exists(path):
            return []
        with open(path, encoding="utf-8") as fh:
            recs = [json.loads(ln) for ln in fh if ln.strip()]
        return [r for r in recs if r.get("event_name") == "hook.note" and r.get("key") == key]

    def add_row(self, session, kind, cid, owner, data, at=T0):
        L.append(self.root, session, kind, cid, owner, data, at=at)

    def add_pass_claim(self, session="s1", cid="c1", owner="s1:a1", downstream="implement"):
        self.add_row(session, "declared", cid, owner, {
            "text": f"standing claim {cid}",
            "evidence": ["cmd:pytest -q"],
            "claim_kind": "other",
            "label": cid,
            "critical": False,
            "downstream": downstream,
        }, at=T0)
        self.add_row(session, "dispatched", cid, owner, {"round": 1}, at=T0 + 1)
        for i in range(2):
            self.add_row(session, "verdict", cid, owner, {
                "round": 1, "revision": 1, "seat": f"s{i}", "verdict": "CONFIRM", "prompt_ok": True,
            }, at=T0 + 2 + i)


class TestFlagInvalidStepGateNotices(_TempProjectCase):
    def _step_payload(self, subagent_type="implement", prompt="claim_ids: c1\ndo work", session="s1"):
        return {
            "session_id": session,
            "hook_event_name": "PreToolUse",
            "cwd": self.root,
            "tool_name": "Agent",
            "tool_use_id": "tu-step-1",
            "tool_input": {"subagent_type": subagent_type, "prompt": prompt},
        }

    def test_flag_invalid_surfaces_on_deny_and_keeps_allow_silent(self):
        # 1. Invalid kill switch on a denied dispatch (null claims) -> systemMessage carries notice
        out, _ = _run_hook_main(
            STEP_HOOK,
            self._step_payload(),
            self.root,
            env={"CLAIM_GATE_BYPASS": "NOT_A_SLICE:9999999999", "CLAIM_GATE_PROVE": "main:Agent"},
        )
        obj = json.loads(out)
        self.assertEqual(obj["hookSpecificOutput"]["permissionDecision"], "deny")
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-step-gate.py moved the flag-invalid note from the user systemMessage to record_note (telemetry);
        # failure was "KeyError: 'systemMessage'"; verdict: TEST-WRONG (new assertions: no systemMessage on deny, hook.note flag-invalid in events.ndjson);
        # evidence: SID-009 M3; action: test edited.
        self.assertNotIn("systemMessage", obj)
        self.assertEqual(len(self.note_events("flag-invalid")), 1)
        self.assertIn("flag-invalid ignored (gates stay ON)", self.note_events("flag-invalid")[0]["detail"])

        # 2. Same invalid kill switch on an allowed dispatch -> empty stdout ""
        self.add_pass_claim(session="s2", cid="c1", downstream="implement")
        out_allow, _ = _run_hook_main(
            STEP_HOOK,
            self._step_payload(session="s2"),
            self.root,
            env={"CLAIM_GATE_BYPASS": "NOT_A_SLICE:9999999999", "CLAIM_GATE_PROVE": "main:Agent"},
        )
        self.assertEqual(out_allow, "")

        # 3. Valid S4 kill switch on a would-be deny -> empty stdout ""
        out_ks, _ = _run_hook_main(
            STEP_HOOK,
            self._step_payload(session="s3"),
            self.root,
            env={"CLAIM_GATE_BYPASS": f"S4:{int(time.time()) + 600}", "CLAIM_GATE_PROVE": "main:Agent"},
        )
        self.assertEqual(out_ks, "")

    def test_flag_invalid_note_helper_edges(self):
        self.assertEqual(STEP_HOOK._flag_invalid_note(None), "")
        self.assertEqual(STEP_HOOK._flag_invalid_note((True, "env", [("bypass", {"kind": "flag-invalid"}, ("flag-invalid", "x"))])), "")
        self.assertEqual(STEP_HOOK._flag_invalid_note((False, "", [("bypass", {"kind": "entry"}, ("entry", "x"))])), "")
        self.assertEqual(
            STEP_HOOK._flag_invalid_note((False, "", [("bypass", {"kind": "flag-invalid", "value": "bad"}, ("flag-invalid", "bad"))])),
            "flag-invalid ignored (gates stay ON)",
        )


class TestFlagInvalidDispatchGateNotices(_TempProjectCase):
    def _skill_payload(self, args_obj, session="s1"):
        return {
            "session_id": session,
            "tool_use_id": "tu-disp-1",
            "tool_name": "Skill",
            "cwd": self.root,
            "tool_input": {"skill": "claim-audit", "args": json.dumps(args_obj) if not isinstance(args_obj, str) else args_obj},
        }

    def test_flag_invalid_surfaces_on_deny_only_and_never_touches_allow_or_updated_input(self):
        # 1. Invalid kill switch on a denied registration -> systemMessage carries notice
        out_deny, _ = _run_hook_main(
            DISPATCH_HOOK,
            self._skill_payload("no array", session="s1"),
            self.root,
            env={"CLAIM_GATE_BYPASS": "BAD_SLICE:not-an-epoch"},
        )
        obj = json.loads(out_deny)
        self.assertEqual(obj["hookSpecificOutput"]["permissionDecision"], "deny")
        # HOOK-CHANGE-TRIAGE hook-message-contract: claim-dispatch-gate.py moved the flag-invalid note from the user systemMessage to record_note (telemetry);
        # failure was "KeyError: 'systemMessage'"; verdict: TEST-WRONG (new assertions: no systemMessage on deny, hook.note flag-invalid recorded);
        # evidence: SID-009 M3; action: test edited.
        self.assertNotIn("systemMessage", obj)
        self.assertEqual(len(self.note_events("flag-invalid")), 1)

        # 2. Invalid kill switch on single-call Agent updatedInput allow -> emit_allow_updated unaltered
        agent_payload = {
            "session_id": "s2",
            "tool_use_id": "tu-disp-2",
            "tool_name": "Agent",
            "cwd": self.root,
            "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": json.dumps([_entry()])},
        }
        out_upd, _ = _run_hook_main(
            DISPATCH_HOOK,
            agent_payload,
            self.root,
            env={"CLAIM_GATE_BYPASS": "BAD_SLICE:not-an-epoch"},
        )
        upd_obj = json.loads(out_upd)
        self.assertEqual(upd_obj["hookSpecificOutput"]["permissionDecision"], "allow")
        self.assertNotIn("systemMessage", upd_obj)

        # 3. Invalid kill switch on out-of-scope Agent allow -> empty stdout ""
        out_other, _ = _run_hook_main(
            DISPATCH_HOOK,
            {
                "session_id": "s3",
                "tool_use_id": "tu-disp-3",
                "tool_name": "Agent",
                "cwd": self.root,
                "tool_input": {"subagent_type": "check", "prompt": "review"},
            },
            self.root,
            env={"CLAIM_GATE_BYPASS": "BAD_SLICE:not-an-epoch"},
        )
        self.assertEqual(out_other, "")

        # 4. Invalid kill switch on C2-spent bypass allow -> empty stdout ""
        for i in range(3):
            _run_hook_main(
                DISPATCH_HOOK,
                {**self._skill_payload("no array", session="s4"), "tool_use_id": f"tu-c2-{i}"},
                self.root,
            )
        out_c2, _ = _run_hook_main(
            DISPATCH_HOOK,
            {**self._skill_payload("no array", session="s4"), "tool_use_id": "tu-c2-3"},
            self.root,
            env={"CLAIM_GATE_BYPASS": "BAD_SLICE:not-an-epoch"},
        )
        self.assertEqual(out_c2, "")


class TestClaimFunnelOwnersAndStatus(_TempProjectCase):
    def test_owners_includes_bypass_only_owner_and_excludes_flag_invalid(self):
        # Owner with declared claim and zero C2 bypasses
        self.add_pass_claim(session="s1", cid="c1", owner="s1:main", downstream="implement")
        # Bypass-only owner with zero declared claims and zero rounds
        self.add_row("s1", "bypass", None, "s1:byp", {"kind": "registration", "call": "k1"}, at=T0 + 5)
        self.add_row("s1", "bypass", None, "s1:byp", {"kind": "entry", "call": "k2"}, at=T0 + 6)
        self.add_row("s1", "bypass", None, "s1:byp", {"kind": "entry", "call": "k3"}, at=T0 + 7)
        # flag-invalid row (even with an owner) must NOT create a C2 owner or increment c2_bypasses
        self.add_row("s1", "bypass", None, "s1:fi_only", {"kind": "flag-invalid", "source": "env", "value": "bad"}, at=T0 + 8)

        rows = CF.owners(self.root, only_session="s1", now=T0 + 10)
        by_owner = {r["owner"]: r for r in rows}
        self.assertEqual(set(by_owner), {"s1:byp", "s1:main"})
        self.assertEqual(by_owner["s1:main"]["c2_bypasses"], 0)
        self.assertEqual(by_owner["s1:main"]["c2_bypass_kinds"], [])
        self.assertEqual(by_owner["s1:byp"]["claims_total"], 0)
        self.assertEqual(by_owner["s1:byp"]["rounds_used"], 0)
        self.assertEqual(by_owner["s1:byp"]["c2_bypasses"], 3)
        self.assertEqual(by_owner["s1:byp"]["c2_bypass_kinds"], ["entry", "registration"])

        # CLI text output: appended ONLY when c2_bypasses > 0
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = CF.main(["owners", "--session", "s1", "--root", self.root])
        self.assertEqual(rc, 0)
        lines = {ln.split()[1]: ln for ln in buf.getvalue().splitlines() if ln.strip()}
        self.assertNotIn("c2_bypasses=", lines["s1:main"])
        self.assertTrue(lines["s1:byp"].endswith("c2_bypasses=3(entry,registration)"), lines["s1:byp"])

        # CLI JSON output includes the new fields
        jbuf = io.StringIO()
        with redirect_stdout(jbuf):
            rc = CF.main(["owners", "--session", "s1", "--root", self.root, "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(jbuf.getvalue())
        self.assertEqual({r["owner"]: r["c2_bypasses"] for r in parsed}, {"s1:byp": 3, "s1:main": 0})

    def test_status_surfaces_flag_invalid_and_defaults_missing_value_to_dash(self):
        self.add_pass_claim(session="s1", cid="c1", owner="s1:main", downstream="implement")
        base_lines = CF.status(self.root, "c1", only_session="s1", now=T0 + 10)
        self.assertFalse(any(ln.startswith("flag_invalid:") for ln in base_lines), base_lines)

        # Row without "value" defaults to "-"
        self.add_row("s1", "bypass", None, "s1:main", {"kind": "flag-invalid"}, at=T0 + 5)
        lines_missing = CF.status(self.root, "c1", only_session="s1", now=T0 + 10)
        self.assertEqual(lines_missing[:-1], base_lines)
        self.assertEqual(lines_missing[-1], "flag_invalid: 1 invalid kill-switch entry(s) ignored (last=-)")

        # Subsequent row with concrete "value" updates count and last=<val>
        self.add_row("s1", "bypass", None, "s1:main", {"kind": "flag-invalid", "source": "file", "value": "S4:bad"}, at=T0 + 6)
        lines_val = CF.status(self.root, "c1", only_session="s1", now=T0 + 10)
        self.assertEqual(lines_val[-1], "flag_invalid: 2 invalid kill-switch entry(s) ignored (last=S4:bad)")

        # CLI `status` prints the line
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = CF.main(["status", "c1", "--session", "s1", "--root", self.root])
        self.assertEqual(rc, 0)
        self.assertIn("flag_invalid: 2 invalid kill-switch entry(s) ignored (last=S4:bad)", buf.getvalue().splitlines())


if __name__ == "__main__":
    unittest.main(verbosity=2)
