#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Mode matrix of the claim-audit mode resolver `_claim_ledger.claim_mode` (env x file x headless) and the runner's `child_env` pin.

Files covered (named here by path): .claude/hooks/_claim_ledger.py, .claude/hooks/claim_schema.json,
.claude/hooks/tests/run_tests.py, .claude/hooks/_claim_schema.py, .claude/hooks/_claim_fold.py, .claude/hooks/_safe_io.py,
.claude/hooks/claim-write-observer.py, .claude/hooks/claim-dispatch-gate.py, .claude/hooks/claim-step-gate.py,
.claude/hooks/claim-pass-gate.py, .claude/hooks/claim-handback-gate.py, .claude/hooks/claim-verdict-recorder.py,
.claude/hooks/claim-author-hold.py, .claude/hooks/claim-author-register-gate.py, .claude/hooks/claim-main-stop.py,
.claude/hooks/claim-handback-ledger.py, .claude/hooks/_claim_integrity.py, .claude/hooks/claim-integrity-guard.py,
.claude/hooks/session-start.py, .claude/hooks/inject-subagent-context.py

Run with:
    python3 .claude/hooks/tests/run_tests.py --hook claim_audit/test_claim_audit_mode.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import itertools
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_fold as F  # noqa: E402
import _claim_integrity as I  # noqa: E402
import _claim_ledger as L  # noqa: E402
import _claim_schema as S  # noqa: E402

ENV_VALUES = (None, "off", "full", "OFF", "junk", "1", "true", "on", "yes", "0", "false", "no", "  Full  ")
FILE_VALUES = (None, "off", "full", "junk", "", "1", "0", "on", "false")     # None = no file
HEADLESS = (None, "1")                                                       # headless changes nothing


def expected(env_v, file_v):
    """The claim-mode contract, restated independently of the code under test: env first, then the first non-blank file
    line, else off; full/1/true/on/yes mean full, off/0/false/no mean off, any other non-blank value means off (`*-invalid`)."""
    on_words, off_words = ("full", "1", "true", "on", "yes"), ("off", "0", "false", "no")
    for v, src in ((env_v, "env"), (file_v, "file")):
        if v is None or not v.strip():
            continue
        w = v.strip().lower()
        if w in on_words:
            return "full", src
        if w in off_words:
            return "off", src
        return "off", src + "-invalid"
    return "off", "default"


class ClaimModeMatrix(unittest.TestCase):
    def _root(self, file_v):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        os.makedirs(os.path.join(d.name, ".laiath"))
        if file_v is not None:
            with open(os.path.join(d.name, ".laiath", L.MODE_FILE), "w", encoding="utf-8") as fh:
                fh.write(file_v)
        return d.name

    def test_matrix(self):
        n = 0
        for env_v, file_v, hl in itertools.product(ENV_VALUES, FILE_VALUES, HEADLESS):
            env = {}
            if env_v is not None:
                env["LAIATH_CLAIM_AUDIT"] = env_v
            if hl is not None:
                env["LAIATH_HEADLESS_GOAL"] = hl
            root = self._root(file_v)
            with self.subTest(env=env_v, file=file_v, headless=hl):
                want = expected(env_v, file_v)
                self.assertEqual(L.claim_mode(root, env), want)
                self.assertEqual(L.claim_audit_off(root, env), want[0] == "off")
                n += 1
        # HOOK-CHANGE-TRIAGE: failure was the old expectation, where an invalid value meant full and a headless run meant full; verdict: TEST-WRONG;
        # evidence: _claim_ledger.py claim_mode returns off by default, treats a headless run as no trigger, and maps an invalid or unreadable setting to off;
        # action: expected() now restates off by default, headless not a trigger, invalid or unreadable means off; the count covers 13 env x 9 file x 2 headless values.
        self.assertEqual(n, 234)

    def test_file_first_nonblank_line_and_case(self):
        root = self._root("\n  \n  OFF  \nfull\n")
        self.assertEqual(L.claim_mode(root, {}), ("off", "file"))

    def test_missing_laiath_dir_is_absent(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(L.claim_mode(d, {}), ("off", "default"))

    def test_unreadable_file_is_absent(self):
        root = self._root(None)
        os.makedirs(os.path.join(root, ".laiath", L.MODE_FILE))   # a directory: read raises OSError
        self.assertEqual(L.claim_mode(root, {"LAIATH_HEADLESS_GOAL": "1"}), ("off", "default"))

    # HOOK-CHANGE-TRIAGE: failure was the old expectation that a headless run with no setting resolved to full; verdict: TEST-WRONG;
    # evidence: _claim_ledger.py claim_mode has no headless branch, so only the env value or the mode file can give full;
    # action: the unreadable-file test expects off, and the new test pins that headless alone is off while an env value still wins.
    def test_headless_is_not_a_trigger(self):
        root = self._root(None)
        self.assertEqual(L.claim_mode(root, {"LAIATH_HEADLESS_GOAL": "1"}), ("off", "default"))
        self.assertEqual(L.claim_mode(root, {"LAIATH_HEADLESS_GOAL": "1", "LAIATH_CLAIM_AUDIT": "yes"}), ("full", "env"))

    # HOOK-CHANGE-TRIAGE: failure was the old resolver falling back to full when reading the setting raised; verdict: TEST-WRONG;
    # evidence: _claim_ledger.py claim_mode returns off with source default from its except branch;
    # action: the new test feeds an env object whose get raises and expects off.
    def test_exception_means_off(self):
        class Boom:
            def get(self, *a, **k):
                raise RuntimeError("boom")
        root = self._root(None)
        self.assertEqual(L.claim_mode(root, Boom()), ("off", "default"))
        self.assertTrue(L.claim_audit_off(root, Boom()))

    def test_default_env_is_process_env(self):
        root = self._root("full")
        old = os.environ.pop("LAIATH_CLAIM_AUDIT", None)
        try:
            self.assertEqual(L.claim_mode(root), ("full", "file"))
            os.environ["LAIATH_CLAIM_AUDIT"] = "off"
            self.assertEqual(L.claim_mode(root), ("off", "env"))
        finally:
            os.environ.pop("LAIATH_CLAIM_AUDIT", None)
            if old is not None:
                os.environ["LAIATH_CLAIM_AUDIT"] = old

    def test_positive_control_mutated_precedence_fails(self):
        # A resolver that let the file beat the env would disagree with the table on (env=off, file=full).
        root = self._root("full")
        got = L.claim_mode(root, {"LAIATH_CLAIM_AUDIT": "off"})
        self.assertNotEqual(got, ("full", "file"))
        self.assertEqual(got, ("off", "env"))

    def test_schema_keys(self):
        sch = S.schema()
        self.assertEqual(sch["event_data"]["audit_mode"], ["mode", "source"])
        self.assertEqual(sch["events"]["audit_mode"], "library:S0")


HOOK = os.path.join(HOOKS_DIR, "kill-switch-notice.py")
DOWN = "dstream-a"


def _open_hold_rows(t0):
    """Rows of a FAIL claim c1 (critical, downstream DOWN) with an open step hold on DOWN, as `(kind, cid, owner, data, at)` specs."""
    from test_claim_author_decision import Led
    led = Led().fail("c1", 2, t0, "s1:main", critical=True, downstream=DOWN)
    led.add("hold_opened_step", "c1", t0 + 3, "s1:main", type=DOWN, source="deny")
    return [(r["kind"], r["claim_id"], r["owner"], r["data"], r["at"]) for r in led.rows]


class ModeOffReleaseSpecs(unittest.TestCase):
    """The pure helper and the fold branch `mode_off` of `_hold_expired`."""

    def _fold(self, extra=()):
        import time
        import _claim_fold as F
        t0 = time.time() - 100
        rows = []
        for i, (k, cid, owner, data, at) in enumerate(list(_open_hold_rows(t0)) + list(extra), 1):
            rows.append({"seq": i, "at": at if at is not None else t0 + 50 + i, "kind": k, "claim_id": cid, "owner": owner, "data": data})
        return F.fold(rows, time.time()), rows

    def test_specs_for_open_hold_then_released_and_idempotent(self):
        fold, rows = self._fold()
        self.assertEqual(fold.claims["c1"].step[DOWN]["state"], "open")
        specs = L.mode_off_release_specs(fold)
        self.assertEqual([(s[0], s[1], s[3]) for s in specs],
                         [("hold_expired", "c1", {"type": DOWN, "cause": "mode_off"}), ("gate_released", "c1", {"type": DOWN})])
        fold2, _ = self._fold(extra=[s for s in specs])
        h = fold2.claims["c1"].step[DOWN]
        self.assertEqual((h["state"], h["cause"]), ("released", "mode_off"))
        self.assertEqual(L.mode_off_release_specs(fold2), [])          # a released hold is not open again

    def test_fold_still_rejects_other_causes_without_c3_blocks(self):
        # positive control: the mode_off branch is the only way an unblocked hold ends from a hold_expired row
        fold, _ = self._fold(extra=[("hold_expired", "c1", "s1:main", {"type": DOWN, "cause": "other"}, None)])
        self.assertEqual(fold.claims["c1"].step[DOWN]["state"], "open")


class NoticeHookModeRow(unittest.TestCase):
    """kill-switch-notice.py writes one `audit_mode` row per session per mode change and releases open step holds on `off`."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))
        self.session = "s1"

    def set_mode(self, v):
        with open(os.path.join(self.root, ".laiath", L.MODE_FILE), "w", encoding="utf-8") as fh:
            fh.write(v + "\n")

    def fire(self, event="UserPromptSubmit"):
        import json
        import subprocess
        env = {k: v for k, v in os.environ.items()
               if k not in ("CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT", "CLAIM_GATE_BYPASS", "LAIATH_CLAIM_AUDIT", "LAIATH_HEADLESS_GOAL")}
        env["CLAUDE_PROJECT_DIR"] = self.root
        env["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.log")
        payload = {"hook_event_name": event, "session_id": self.session, "cwd": self.root, "prompt": "hi"}
        r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload).encode(), capture_output=True, env=env, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout, b"")                                  # a mode-only change prints nothing

    def rows(self):
        return L.read_rows(self.root, self.session)

    def state(self):
        import json
        path = os.path.join(L.ledger_dir(self.root), f"gate-notice.{L._safe(self.session)}.json")
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)

    def test_one_row_per_change_and_off_releases_open_hold(self):
        import time
        import _claim_fold as F
        self.set_mode("full")
        self.fire("SessionStart")
        self.fire()
        self.fire()
        rows, problems = self.rows()
        self.assertEqual([r["kind"] for r in rows], ["audit_mode"])      # three firings, one row
        self.assertEqual(rows[0]["data"], {"mode": "full", "source": "file"})
        self.assertEqual(sorted(self.state()), ["active", "mode", "said"])
        self.assertEqual(self.state()["mode"], "full")

        specs = _open_hold_rows(time.time() - 100)
        res, _w = L.transact(self.root, self.session, lambda rs, fold: (True, specs))
        self.assertIsNotNone(res)
        self.assertEqual(F.fold(self.rows()[0], time.time()).claims["c1"].step[DOWN]["state"], "open")

        self.set_mode("off")
        self.fire()
        self.fire()
        rows, problems = self.rows()
        self.assertEqual(problems, [])
        tail = [(r["kind"], r["data"]) for r in rows[-3:]]
        self.assertEqual(tail, [("audit_mode", {"mode": "off", "source": "file"}),
                                ("hold_expired", {"type": DOWN, "cause": "mode_off"}),
                                ("gate_released", {"type": DOWN})])
        self.assertEqual([r["kind"] for r in rows].count("audit_mode"), 2)
        fold = F.fold(rows, time.time())
        self.assertEqual(fold.problems if hasattr(fold, "problems") else [], [])
        self.assertEqual(fold.claims["c1"].step[DOWN]["state"], "released")
        self.assertEqual(self.state()["mode"], "off")

    def test_full_after_off_adds_row_without_release(self):
        self.set_mode("off")
        self.fire("SessionStart")
        self.set_mode("full")
        self.fire()
        rows, _p = self.rows()
        self.assertEqual([(r["kind"], r["data"]["mode"]) for r in rows], [("audit_mode", "off"), ("audit_mode", "full")])

    def test_other_session_has_its_own_row(self):
        self.set_mode("off")
        self.fire("SessionStart")
        self.session = "s2"
        self.fire("SessionStart")
        self.assertEqual([r["kind"] for r in self.rows()[0]], ["audit_mode"])


class ChildEnvPin(unittest.TestCase):
    def test_child_env_pins_full_over_parent_off(self):
        import run_tests
        old = os.environ.get("LAIATH_CLAIM_AUDIT")
        os.environ["LAIATH_CLAIM_AUDIT"] = "off"
        try:
            env = run_tests.child_env()
        finally:
            if old is None:
                os.environ.pop("LAIATH_CLAIM_AUDIT", None)
            else:
                os.environ["LAIATH_CLAIM_AUDIT"] = old
        self.assertEqual(env["LAIATH_CLAIM_AUDIT"], "full")


SHELLS = ("claim-write-observer.py", "claim-dispatch-gate.py", "claim-step-gate.py", "claim-pass-gate.py", "claim-handback-gate.py")
# Payloads that deny in full (step gate: implement dispatch with an empty ledger; dispatch gate: a CLAIMS-YAML outside .laiath/tasks/).
DENY_PAYLOADS = {
    "claim-step-gate.py": {"tool_name": "Agent", "tool_input": {"subagent_type": "implement", "prompt": "do it"}},
    "claim-dispatch-gate.py": {"tool_name": "Agent", "tool_input": {"subagent_type": "claim-audit-dispatcher", "prompt": "CLAIMS-YAML: /etc/nope.yaml"}},
}
OTHER_PAYLOADS = {
    "claim-write-observer.py": {"tool_name": "Agent", "tool_input": {"subagent_type": "implement"}},
    "claim-pass-gate.py": {"tool_name": "Agent", "tool_input": {"subagent_type": "implement", "prompt": "claim_ids: c1"}},
    "claim-handback-gate.py": {"tool_name": "SubagentHandback", "tool_input": {"message": "done"}},
}


def _snapshot(root):
    out = {}
    for dp, _dn, fn in os.walk(root):
        for f in fn:
            fp = os.path.join(dp, f)
            st = os.stat(fp)
            out[os.path.relpath(fp, root)] = (st.st_size, st.st_mtime_ns)
    return out


class PreToolUseShellsOff(unittest.TestCase):
    """The five PreToolUse claim gate shells pass silently in off and write nothing (R4, DA-2)."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = os.path.join(self._td.name, "proj")
        self.errdir = os.path.join(self._td.name, "err")
        os.makedirs(os.path.join(self.root, ".laiath"))
        os.makedirs(self.errdir)

    def run_hook(self, hook, payload, session, env_mode):
        import json
        import subprocess
        env = {k: v for k, v in os.environ.items()
               if k not in ("CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT", "CLAIM_GATE_BYPASS", "LAIATH_CLAIM_AUDIT", "LAIATH_HEADLESS_GOAL")}
        env["CLAUDE_PROJECT_DIR"] = self.root
        env["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.errdir, "hook-errors.log")
        if env_mode is not None:
            env["LAIATH_CLAIM_AUDIT"] = env_mode
        pl = dict(payload, hook_event_name="PreToolUse", session_id=session, cwd=self.root)
        return subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, hook)], input=json.dumps(pl).encode(),
                              capture_output=True, env=env, timeout=30)

    def test_full_denies_positive_control(self):
        for hook, payload in DENY_PAYLOADS.items():
            with self.subTest(hook=hook):
                r = self.run_hook(hook, payload, "s1", "full")
                self.assertEqual(r.returncode, 0, r.stderr)
                self.assertIn(b"deny", r.stdout)          # the same payload that off passes silently

    def test_off_silent_and_no_write(self):
        import shutil
        payloads = dict(DENY_PAYLOADS, **OTHER_PAYLOADS)
        with open(os.path.join(self.root, ".laiath", ".claim-gates-off"), "w", encoding="utf-8") as fh:
            fh.write("S0 S1 S3 S4 S7\n")
        for hook in SHELLS:
            for session in ("s1", "bad/../id"):
                for how in ("env", "file"):
                    with self.subTest(hook=hook, session=session, how=how):
                        mf = os.path.join(self.root, ".laiath", L.MODE_FILE)
                        if how == "file":
                            with open(mf, "w", encoding="utf-8") as fh:
                                fh.write("off\n")
                        elif os.path.exists(mf):
                            os.remove(mf)
                        before = _snapshot(self.root)
                        r = self.run_hook(hook, payloads[hook], session, "off" if how == "env" else None)
                        self.assertEqual(r.returncode, 0, r.stderr)
                        self.assertEqual(r.stdout, b"")
                        self.assertEqual(_snapshot(self.root), before)
                        self.assertFalse(os.path.exists(os.path.join(self.root, ".laiath", ".claim-ledger")))
        shutil.rmtree(self.errdir, ignore_errors=True)


STOP_PAYLOADS = {
    # hook -> (event, payload); the agent-type filters of each hook let these through to the mode check
    "claim-verdict-recorder.py": ("SubagentStop", {"agent_type": "claim-reviewer", "agent_id": "a1", "agent_transcript_path": "nope.jsonl"}),
    "claim-author-hold.py": ("SubagentStop", {"agent_type": "plan", "agent_id": "a2", "agent_transcript_path": "nope.jsonl"}),
    "claim-author-register-gate.py": ("SubagentStop", {"agent_type": "plan", "agent_id": "a2", "agent_transcript_path": "nope.jsonl"}),
    "claim-main-stop.py": ("Stop", {"stop_hook_active": False}),
}


class StopShellsOff(unittest.TestCase):
    """Stop / SubagentStop / render shells (R4): verdict-recorder, author-hold, author-register-gate, main-stop,
    handback-ledger pass silently in off and write no ledger, gap, kill-switch or telemetry file."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = os.path.join(self._td.name, "proj")
        self.errdir = os.path.join(self._td.name, "err")
        os.makedirs(os.path.join(self.root, ".laiath"))
        os.makedirs(self.errdir)

    def run_hook(self, hook, event, payload, session, env_mode):
        import json
        import subprocess
        import time
        env = {k: v for k, v in os.environ.items()
               if k not in ("CLAUDE_PROJECT_DIR", "LAIATH_HOOK_FAULT", "CLAIM_GATE_BYPASS", "LAIATH_CLAIM_AUDIT", "LAIATH_HEADLESS_GOAL")}
        env["CLAUDE_PROJECT_DIR"] = self.root
        env["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.errdir, "hook-errors.log")
        if env_mode is not None:
            env["LAIATH_CLAIM_AUDIT"] = env_mode
        pl = dict(payload, hook_event_name=event, session_id=session, cwd=self.root)
        t0 = time.time()
        r = subprocess.run([sys.executable, "-I", "-S", os.path.join(HOOKS_DIR, hook)], input=json.dumps(pl).encode(),
                           capture_output=True, env=env, timeout=30)
        return r, time.time() - t0

    def test_off_silent_no_write_no_wait(self):
        # the wanted S3/S5 flag file would make claim-author-register-gate / claim-main-stop transact in full
        with open(os.path.join(self.root, ".laiath", ".claim-gates-off"), "w", encoding="utf-8") as fh:
            fh.write("S2 S3 S4 S5\n")
        for hook, (event, payload) in STOP_PAYLOADS.items():
            for session in ("s1", "bad/../id"):
                for how in ("env", "file"):
                    with self.subTest(hook=hook, session=session, how=how):
                        mf = os.path.join(self.root, ".laiath", L.MODE_FILE)
                        if how == "file":
                            with open(mf, "w", encoding="utf-8") as fh:
                                fh.write("off\n")
                        elif os.path.exists(mf):
                            os.remove(mf)
                        before = _snapshot(self.root)
                        r, secs = self.run_hook(hook, event, payload, session, "off" if how == "env" else None)
                        self.assertEqual(r.returncode, 0, r.stderr)
                        self.assertEqual(r.stdout, b"")
                        self.assertEqual(_snapshot(self.root), before)      # no file under .laiath/.claim-ledger, no telemetry
                        self.assertFalse(os.path.exists(os.path.join(self.root, ".laiath", ".claim-ledger")))
                        self.assertLess(secs, 2.0 + 5.0)                    # author-hold never enters its wait loop (python start-up slack)

    def test_reviewer_stop_on_round_opened_in_full_writes_nothing_in_off(self):
        # a ledger file left by a full round stays byte-identical when the reviewer stops in off
        led = os.path.join(self.root, ".laiath", ".claim-ledger")
        os.makedirs(led)
        lf = os.path.join(led, "s1.jsonl")
        with open(lf, "w", encoding="utf-8") as fh:
            fh.write("{}\n")
        before = _snapshot(self.root)
        event, payload = STOP_PAYLOADS["claim-verdict-recorder.py"]
        r, _ = self.run_hook("claim-verdict-recorder.py", event, payload, "s1", "off")
        self.assertEqual((r.returncode, r.stdout), (0, b""))
        self.assertEqual(_snapshot(self.root), before)

    def _handback(self, event, payload, env_mode):
        return self.run_hook("claim-handback-ledger.py", event, payload, "s1", env_mode)[0]

    def test_handback_ledger_off_keeps_agent_types_and_entry_capture(self):
        import json
        post = {"tool_name": "Agent", "tool_input": {"subagent_type": "plan"}, "tool_response": {"status": "async_launched", "agentId": "ag1"}}
        at = os.path.join(self.root, ".laiath", ".claim-ledger", "agent-types.s1.json")
        for mode in ("off", "full"):
            with self.subTest(mode=mode):
                r = self._handback("PostToolUse", post, mode)
                self.assertEqual((r.returncode, r.stdout), (0, b""))
                self.assertTrue(os.path.exists(at), "agent-types.<session>.json is written in both modes")
                with open(at, encoding="utf-8") as fh:
                    self.assertIn("ag1", json.dumps(json.load(fh)))
                if mode == "off":
                    led = os.path.join(self.root, ".laiath", ".claim-ledger")
                    names = sorted(os.listdir(led))
                    self.assertEqual(names, ["agent-types.s1.json"])        # no event line, no ledger, nothing else
                    os.remove(at)
        # render head: off prints nothing and writes no event
        before = _snapshot(self.root)
        up = {"prompt": '<agent-message from="ag1">hello</agent-message>'}
        r = self._handback("UserPromptSubmit", up, "off")
        self.assertEqual((r.returncode, r.stdout), (0, b""))
        led_after = {k for k in _snapshot(self.root) if ".claim-ledger" in k}
        self.assertEqual(led_after, {k for k in before if ".claim-ledger" in k})


def _load_guard_hook():
    import importlib.util
    spec = importlib.util.spec_from_file_location("claim_integrity_guard_under_test", os.path.join(HOOKS_DIR, "claim-integrity-guard.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ModeGuard(unittest.TestCase):
    """The integrity guard denies agent writes of the claim-audit mode in every mode, and under an honoured S6 kill switch (R8, R3)."""

    ALL = ",".join(c + ":" + t for c in ("main", "subagent") for t in ("Write", "Edit", "MultiEdit", "NotebookEdit", "Bash", "SendMessage"))
    NOW = 10_100.0
    KS = (True, "file", [])

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        tmp = os.path.realpath(self._td.name)
        self.root = os.path.join(tmp, "proj")
        self.home = os.path.join(tmp, "home")
        os.makedirs(os.path.join(self.root, ".laiath", ".claim-ledger"))
        os.makedirs(os.path.join(self.root, ".laiath", "scripts"))
        os.makedirs(os.path.join(self.root, ".laiath", ".claim-audit"))
        os.makedirs(os.path.join(self.home, ".claude"))
        with open(os.path.join(self.root, ".laiath", "scripts", "claim_funnel.py"), "w") as fh:
            fh.write("")
        self.mode_file = os.path.join(self.root, ".laiath", ".claim-audit-mode")
        self.switch = os.path.join(self.root, ".laiath", ".claim-gates-off")
        self.settings = os.path.join(self.home, ".claude", "settings.json")

    def payload(self, tool, **ti):
        return {"session_id": "s1", "cwd": self.root, "tool_name": tool, "tool_use_id": "tu1", "tool_input": ti}

    def decide(self, p, mode, ks=None):
        env = {"HOME": self.home, "CLAIM_GATE_PROVE": self.ALL, "LAIATH_CLAIM_AUDIT": mode}
        v = I.static_verdict(p, self.root, env)
        res, specs = I.guard_decision(p, [], F.fold([], self.NOW), self.NOW, self.root, ks, env, None, v)
        return res["decision"], v, specs

    def mode_writes(self):
        return [
            self.payload("Write", file_path=self.mode_file, content="off"),
            self.payload("Edit", file_path=self.mode_file, old_string="a", new_string="off"),
            self.payload("Bash", command="echo off > .laiath/.claim-audit-mode"),
            self.payload("Bash", command="rm .laiath/.claim-audit-mode"),
            self.payload("Bash", command="python .laiath/scripts/claim_funnel.py mode off"),
            self.payload("Bash", command="python .laiath/scripts/claim_funnel.py mode full"),
            self.payload("Write", file_path=self.settings, content='{"env": {"LAIATH_CLAIM_AUDIT": "off"}}'),
        ]

    def test_mode_writes_denied_in_off_and_full(self):
        for mode in ("off", "full"):
            for p in self.mode_writes():
                with self.subTest(mode=mode, p=p["tool_input"]):
                    decision, v, specs = self.decide(p, mode)
                    self.assertEqual(decision, "deny")
                    self.assertEqual(specs[0][0], "guard_denied")
                    self.assertTrue(I.mode_guarded(p, v))

    def test_reads_and_mentions_allowed(self):
        for cmd in ("cat .laiath/.claim-audit-mode", 'git commit -m "note .laiath/.claim-audit-mode and claim_funnel.py mode"',
                    "python .laiath/scripts/claim_funnel.py status",
                    "python .laiath/scripts/claim_funnel.py mode"):      # HG-239: no `off|full|unset` word only prints the mode (claim_funnel.py:2329-2337), a read
            for mode in ("off", "full"):
                with self.subTest(cmd=cmd, mode=mode):
                    decision, v, specs = self.decide(self.payload("Bash", command=cmd), mode)
                    self.assertEqual((decision, specs), ("allow", []))
                    self.assertFalse(I.mode_guarded(self.payload("Bash", command=cmd), v))

    def test_mode_writes_stay_denied_under_an_honoured_kill_switch(self):
        hook = _load_guard_hook()
        for mode in ("off", "full"):
            for p in self.mode_writes():
                with self.subTest(mode=mode, p=p["tool_input"]):
                    decision, v, _specs = self.decide(p, mode, self.KS)
                    self.assertEqual(decision, "deny")
                    self.assertIsNotNone(hook._ledger_free_deny(I, p, v, self.KS))

    def test_other_protected_writes_stay_allowed_under_an_honoured_kill_switch(self):
        """Positive control: the immunity is the mode only; the kill-switch file, `claim_funnel flag` and a settings write naming only the bypass keep HEAD behaviour."""
        hook = _load_guard_hook()
        others = [
            self.payload("Write", file_path=self.switch, content="S1"),
            self.payload("Bash", command="python .laiath/scripts/claim_funnel.py flag S1"),
            self.payload("Write", file_path=self.settings, content='{"env": {"CLAIM_GATE_BYPASS": "1"}}'),
        ]
        for p in others:
            with self.subTest(p=p["tool_input"]):
                self.assertEqual(self.decide(p, "off")[0], "deny")                  # without the switch they are denied
                decision, v, specs = self.decide(p, "off", self.KS)
                self.assertEqual(decision, "allow")
                self.assertFalse(I.mode_guarded(p, v))
                self.assertIsNone(hook._ledger_free_deny(I, p, v, self.KS))

    def test_schema_lists_name_the_mode(self):
        self.assertIn("mode_file", S.schema()["guard_rules"])
        for name in (".claim-audit-mode", "LAIATH_CLAIM_AUDIT"):
            self.assertIn(name, S.schema()["integrity"]["protected"])


FUNNEL = os.path.join(REPO_ROOT, ".laiath", "scripts", "claim_funnel.py")      # the live funnel (HOOKS_DIR is the temp snapshot `<S>/.claude/hooks`), as in test_claim_funnel.py


class FunnelModeCli(unittest.TestCase):
    """`claim_funnel.py mode` in a tmp --root (R3): writes the word, unset removes, no argument prints the resolver JSON, junk exits 2."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        self.mf = os.path.join(self.root, ".laiath", L.MODE_FILE)

    def run_cli(self, *args):
        import subprocess
        env = {k: v for k, v in os.environ.items() if k not in ("LAIATH_CLAIM_AUDIT", "LAIATH_HEADLESS_GOAL")}
        return subprocess.run([sys.executable, FUNNEL, "mode", *args, "--root", self.root], capture_output=True, env=env, timeout=60)

    def test_write_unset_and_print(self):
        import json
        r = self.run_cli()
        self.assertEqual((r.returncode, json.loads(r.stdout)), (0, {"mode": "off", "source": "default"}))
        for word in ("full", "off"):
            r = self.run_cli(word)
            self.assertEqual(r.returncode, 0, r.stderr)
            with open(self.mf, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), word + "\n")
            self.assertEqual(json.loads(r.stdout), {"mode": word, "source": "file"})
        self.assertEqual(json.loads(self.run_cli().stdout), {"mode": "off", "source": "file"})
        r = self.run_cli("unset")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertFalse(os.path.exists(self.mf))
        self.assertEqual(self.run_cli("unset").returncode, 0)          # idempotent

    def test_junk_exits_2_and_writes_nothing(self):
        for args in (("junk",), ("lite",), ("off", "full")):
            with self.subTest(args=args):
                r = self.run_cli(*args)
                self.assertEqual(r.returncode, 2)
                self.assertIn(b"claim_funnel mode:", r.stderr)
                self.assertFalse(os.path.exists(self.mf))


GUARD = os.path.join(HOOKS_DIR, "audit-recursion-guard.py")
PHRASE_FULL = "an author agent may launch only claim-audit-dispatcher"


class GuardStepEText(unittest.TestCase):
    """Step E (a subagent launching a non-dispatcher) denies in both modes; the text names the launch advice only in full (R4)."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))

    def run_guard(self, mode):
        import json
        import subprocess
        env = {k: v for k, v in os.environ.items() if k not in ("CLAUDE_PROJECT_DIR", "LAIATH_CLAIM_AUDIT", "LAIATH_HEADLESS_GOAL")}
        env["CLAUDE_PROJECT_DIR"] = self.root
        env["LAIATH_CLAIM_AUDIT"] = mode
        pl = {"hook_event_name": "PreToolUse", "session_id": "s1", "cwd": self.root, "tool_name": "Agent", "agent_type": "plan",
              "agent_id": "a1", "tool_input": {"subagent_type": "implement", "prompt": "x"}}
        r = subprocess.run([sys.executable, "-I", "-S", GUARD], input=json.dumps(pl).encode(), capture_output=True, env=env, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout)

    def test_off_and_full_text(self):
        full = self.run_guard("full")
        off = self.run_guard("off")
        for out in (full, off):
            self.assertEqual(out["hookSpecificOutput"]["permissionDecision"], "deny")
        fr, orr = full["hookSpecificOutput"]["permissionDecisionReason"], off["hookSpecificOutput"]["permissionDecisionReason"]
        self.assertIn(PHRASE_FULL, fr)
        # HOOK-CHANGE-TRIAGE: failure was a KeyError on the systemMessage key of the deny output; verdict: TEST-WRONG;
        # evidence: audit-recursion-guard.py emit_deny emits only hookSpecificOutput, and docs/standards/hook-script-programming-standard.md section 8 M1 says the deny text is carried once;
        # action: the checks now pin the reason text and that no systemMessage is emitted.
        self.assertIn("claim audit is off: subagents dispatch nothing", orr)
        self.assertNotIn("may launch only claim-audit-dispatcher", orr)
        self.assertNotIn("systemMessage", full)                     # the deny carries only hookSpecificOutput
        self.assertNotIn("systemMessage", off)
        self.assertNotEqual(fr, orr)                               # positive control: the two texts differ


class PromptTextByMode(unittest.TestCase):
    """SessionStart and SubagentStart claim text: off -> short notice only; full -> the HEAD text (R6)."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name

    def session_start(self, mode):
        import json
        import subprocess
        env = {k: v for k, v in os.environ.items() if k not in ("LAIATH_CLAIM_AUDIT", "LAIATH_HEADLESS_GOAL")}
        env["CLAUDE_PROJECT_DIR"] = self.root
        env["LAIATH_CLAIM_AUDIT"] = mode
        pl = {"hook_event_name": "SessionStart", "session_id": "s1", "cwd": self.root, "source": "startup"}
        r = subprocess.run([sys.executable, os.path.join(HOOKS_DIR, "session-start.py")], input=json.dumps(pl).encode(),
                           capture_output=True, env=env, timeout=60, cwd=self.root)
        self.assertEqual(r.returncode, 0, r.stderr)
        out = r.stdout.decode("utf-8", "replace")
        ctx = json.loads(out)["hookSpecificOutput"]["additionalContext"]
        a, b = ctx.find("<claim-audit>"), ctx.find("</claim-audit>")
        self.assertTrue(a >= 0 and b > a, "no <claim-audit> block")
        return ctx[a:b + len("</claim-audit>")]

    def test_session_start_block(self):
        off, full = self.session_start("off"), self.session_start("full")
        self.assertNotIn("CLAIM AUDIT PIPELINE", off)
        self.assertIn("CLAIM AUDIT: OFF", off)
        self.assertLessEqual(len(off), 600)
        self.assertIn("CLAIM AUDIT PIPELINE", full)       # positive control: full carries the HEAD text
        self.assertNotIn("CLAIM AUDIT: OFF", full)

    def test_subagent_author_block(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("inject_subagent_ctx_under_test", os.path.join(HOOKS_DIR, "inject-subagent-context.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        saved = {k: os.environ.pop(k, None) for k in ("LAIATH_CLAIM_AUDIT", "LAIATH_HEADLESS_GOAL")}
        self.addCleanup(lambda: [os.environ.__setitem__(k, v) for k, v in saved.items() if v is not None])
        os.environ["LAIATH_CLAIM_AUDIT"] = "off"
        for agent in ("plan", "implement"):
            blk = mod.author_claim_block(agent, self.root)
            self.assertIn("Claim audit is off", blk)
            self.assertNotIn("## Claim-audit rules", blk)
        os.environ["LAIATH_CLAIM_AUDIT"] = "full"
        blk = mod.author_claim_block("plan", self.root)
        self.assertIn("## Claim-audit rules (plan)", blk)
        self.assertNotIn("Claim audit is off", blk)
        self.assertEqual(mod.author_claim_block("implement", self.root), "")   # non-author in full: unchanged


if __name__ == "__main__":
    unittest.main()
