#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
A registered hook prints nothing on a pass (hooks AGENTS.md section 2 item 1).

A printed JSON object on a pass is stored by the CLI as a `hook_success`
transcript attachment for every Edit, Write, Bash and TaskUpdate call, and a
`decision` key on a PreToolUse pass changes permissions (the deprecated
`approve` maps to `allow`). This file guards both:

  - every registered command hook, fed a neutral payload for its event, exits 0
    with empty stdout (hooks that inject context on purpose and dispatch or stop
    gates without a neutral payload are named below with the reason);
  - the pre-push gate pass carries no `decision` key;
  - the marker reminder still injects its text when an edit adds a test site
    (the regression guard against over-suppression).

Run with:
    python3 .claude/hooks/tests/core_gates/test_silent_pass.py -v
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_silent_pass.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import ast
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT, SNAPSHOT_DIR, load_hook  # noqa

# HOOK-CHANGE-TRIAGE hook-message-contract: CONTEXT_INJECTORS replaced by ALLOWED_PASS_OUTPUT;
# failure was "n/a (new classification, no assertion changed)"; verdict: TEST-WRONG; evidence: SID-009 M1; action: test edited.
# Mode switch: enforce mode, findings fail the test.
ENFORCE = True

# Hooks that print on a pass on purpose: stdout is their purpose. stem -> (class, reason); class is
# injector (context for the model), act-notice (model must act) or session-state (state of the session).
ALLOWED_PASS_OUTPUT = {
    "session-start": ("injector", "SessionStart context"),
    "inject-workflow-context": ("injector", "workflow context"),
    # HOOK-CHANGE-TRIAGE 2026-12-22 inject-workflow-digest.py registered on SessionStart; failure was "no neutral payload and not named in ALLOWED_PASS_OUTPUT"; verdict: ADDED.
    "inject-workflow-digest": ("injector", "workflow digest context"),
    "inject-guidelines-context": ("injector", "guideline context"),
    "inject-validation-status": ("injector", "validation status context"),
    "inject-subtasks-ledger": ("injector", "subtask ledger context"),
    "inject-task-learnings": ("injector", "task learnings context"),
    "inject-subagent-context": ("injector", "subagent context payload"),
    "option-pipeline-conduct": ("injector", "conduct text"),
    "rule-card": ("injector", "rule card lines"),
}

# Registered hooks with no neutral payload in this table, each with the reason.
# Their own test files cover their pass path.
NO_NEUTRAL_PAYLOAD = {
    "kernel-routing-gate": "registered on Task and Agent only: a dispatch has no neutral form",
    "implement-dispatch-gate": "registered on Task and Agent only: a dispatch has no neutral form",
    "debug-capture-gate": "SubagentStop and TeammateIdle: a stop has no neutral form without a transcript",
    "audit-loop-enforcer": "SubagentStop: a stop has no neutral form without a transcript",
    "ralph-loop": "SubagentStop: a stop has no neutral form without a transcript",
    "implement-tests-gate": "SubagentStop and Bash: its Bash side is covered by its own test file",
    # HOOK-CHANGE-TRIAGE hook-message-contract: the subtask-autoclose reason is rewritten because that hook now prints nothing on a held or skipped item;
    # failure was "its notice is a status message on a held item"; verdict: TEST-WRONG;
    # evidence: this row is prose in a dict of reasons and only a word with an assert prefix trips the lint; subtask-autoclose.py has no printers (test_subtask_ledger_doc.py); action: reason text edited.
    "subtask-autoclose": "SubagentStop: now silent on held/skipped items too (record_note telemetry only); its own test file asserts the held state",
    "stop-audit-enforcer": "Stop: a stop has no neutral form without a transcript",
    "phase-audit-enforcer": "Stop: a stop has no neutral form without a transcript",
    "headless-goal-guard": "Stop and ScheduleWakeup: gates the headless run, covered by its own test file",
    "check-gate-enforcer": "Stop: a stop has no neutral form without a transcript",
    "kill-switch-notice": "SessionStart and UserPromptSubmit: silent without a flag file; its notices are covered by its own test file",
    "claim-seal-key-provision": "SessionStart: a session start has no neutral tool payload; covered by its own test file",
    "claim-main-stop": "Stop: a stop has no neutral form without a transcript",
    "claim-dispatch-gate": "registered on Agent only: a dispatch has no neutral form",
    "claim-pass-gate": "registered on Agent only: a dispatch has no neutral form",
    "claim-step-gate": "registered on Agent only: a dispatch has no neutral form",
    "audit-recursion-guard": "registered on Agent only: a dispatch has no neutral form",
    # HOOK-CHANGE-TRIAGE 2026-11-29 concurrency-guard: claim-concurrency-guard.py registered; failure was "none (new coverage)";
    # verdict: ADDED; evidence: .claude/hooks/claim-concurrency-guard.py (PreToolUse Agent|Task); action: row added.
    "claim-concurrency-guard": "registered on Agent|Task only: a dispatch has no neutral form",
    "option-pipeline-dispatch": "registered on Agent only: a dispatch has no neutral form",
    "option-pipeline-auq": "AskUserQuestion: no neutral form without a question payload; covered by its own test files",
    "claim-author-hold": "SubagentStop: a stop has no neutral form without a transcript",
    "claim-author-register-gate": "SubagentStop: a stop has no neutral form without a transcript",
    "claim-seat-isolation": "Read|Glob|Grep|Bash|SendMessage: a deny needs a claim-reviewer seat payload or a SendMessage to one; covered by test_claim_seat_isolation.py",
    "agent-message-topology-gate": "SendMessage|SubagentHandback: a deny needs a subagent caller whose target is not its dispatcher; covered by test_agent_message_topology.py",
    "subagent-live-gate": "SendMessage|SubagentHandback: a deny needs a subagent caller with a live background child or a spent hand-back; covered by test_subagent_live_gate.py",
    "subagent-live-hold": "SubagentStop: a stop has no neutral form without a transcript; covered by test_subagent_live_hold.py",
    "claim-handback-gate": "SubagentHandback: a hand-back has no neutral form without an author sidechain; covered by its own test files",
    "claim-verdict-recorder": "SubagentStop: a stop has no neutral form without a transcript",
    "stop-gate": "SubagentStop and Stop: a stop has no neutral form without a transcript",
    # HOOK-CHANGE-TRIAGE 2026-12-03 silent-pass rows: two registrations had no row; failure was "no neutral payload and not named in NO_NEUTRAL_PAYLOAD"
    # (hidden on Windows by the symlink privilege error); verdict: ADDED; evidence: .claude/settings.json:23,118,1225; action: rows added.
    "enable_laiath_telemetry": "SessionStart: a session start has no neutral tool payload; covered by <embargo>/tools/laiath-telemetry/tests (internal only)",
    # HOOK-CHANGE-TRIAGE 2026-12-22 step 7: subagent-loaded-audit.py registered on SubagentStop; failure was "no neutral payload and not named in NO_NEUTRAL_PAYLOAD"; verdict: ADDED; action: row added.
    "subagent-loaded-audit": "SubagentStop: a stop has no neutral form without a transcript; its silent pass is asserted by test_loaded_audit.py",
    "debug-graph-autoflip": "SubagentStop: a stop has no neutral form without a transcript; covered by test_debug_graph_autoflip.py",
    # HOOK-CHANGE-TRIAGE 2026-12-09 run-registry-record: run-registry-record.py was registered on Bash, Agent, SendMessage and SubagentStop; failure was "none (new coverage)";
    # verdict: ADDED; evidence: .claude/settings.json (PostToolUse Bash|Agent|SendMessage, SubagentStop); action: row added.
    # HOOK-CHANGE-TRIAGE 2026-12-24 bg-idle-notice: registered on PostToolUse with no matcher; failure was "no neutral payload and not named in NO_NEUTRAL_PAYLOAD";
    # verdict: ADDED; evidence: .claude/settings.json (PostToolUse, no matcher: no tool for a neutral payload); action: row added.
    "bg-idle-notice": "PostToolUse with no matcher: no tool to build a neutral payload for; its silent pass is asserted by its own test file",
    "run-registry-record": "PostToolUse Bash|Agent|SendMessage and SubagentStop: SendMessage and a stop have no neutral form; its silent pass is asserted by test_run_registry_rec.py",
    # HOOK-CHANGE-TRIAGE 2026-12-24 bg-idle-notice: registered on PostToolUse with an empty matcher; failure was "no neutral payload and not named in NO_NEUTRAL_PAYLOAD"
    # (the neutral-payload table keys on tool names, an empty matcher names none); verdict: TEST-WRONG (missing row); evidence: .claude/settings.json:938; action: row added.
    "bg-idle-notice": "PostToolUse with an empty matcher: the neutral-payload table keys on tool names; its silent pass is asserted by test_bg_idle_notice.py",
}

# Preference order of the tool a neutral payload is built for.
NEUTRAL_TOOLS = ("Bash", "Monitor", "TaskUpdate", "Write", "Edit", "MultiEdit", "TodoWrite")


def _link_dir(src, dst):
    """Directory link dst -> src. Windows without the symlink privilege (WinError 1314, Developer Mode off) gets a
    junction instead: it needs no privilege and keeps abspath under dst, which is all the hooks rely on."""
    try:
        os.symlink(src, dst, target_is_directory=True)
    except OSError as exc:
        if os.name != "nt" or getattr(exc, "winerror", None) != 1314:
            raise
        import _winapi
        _winapi.CreateJunction(os.path.abspath(src), os.path.abspath(dst))


def _registrations(settings_path):
    """[(event, matcher, hook_stem, flags, hook_path_template)] for command hooks."""
    with open(settings_path, encoding="utf-8") as fh:
        settings = json.load(fh)
    out = []
    for event, groups in settings.get("hooks", {}).items():
        for group in groups:
            for h in group.get("hooks", []):
                args = h.get("args") or []
                if h.get("command") != "python" or not args:
                    continue
                path = args[-1]
                stem = os.path.basename(path)[: -len(".py")]
                out.append((event, group.get("matcher") or "", stem, args[:-1], path))
    return out


# Test knob: the base-red test turns the AskUserQuestion branch off.
AUQ_BRANCH_ENABLED = True


def _neutral_payload(event, matcher, scratch):
    """A payload that asks nothing of the hook, or None when the table has none."""
    alts = [a for a in matcher.split("|") if a] or [""]
    base = {"hook_event_name": event, "session_id": "silent-pass-test", "cwd": scratch}
    if event == "UserPromptSubmit":
        return {**base, "prompt": "hello"}
    if event not in ("PreToolUse", "PostToolUse"):
        return None
    if event == "PostToolUse" and "Agent" in alts:
        return {
            **base,
            "tool_name": "Agent",
            "tool_input": {"subagent_type": "Explore", "prompt": "hi"},
            "tool_response": {"status": "completed", "agentId": "neutral-agent", "content": "ok"},
            "tool_output": "ok",
        }
    for tool in NEUTRAL_TOOLS:
        if tool not in alts:
            continue
        if tool in ("Bash", "Monitor"):
            ti = {"command": "echo ok"}
        elif tool == "TaskUpdate":
            ti = {"taskId": "1"}
        elif tool == "TodoWrite":
            ti = {"todos": []}
        elif tool == "MultiEdit":
            ti = {"file_path": "README.txt", "edits": [{"old_string": "a", "new_string": "b"}]}
        elif tool == "Edit":
            ti = {"file_path": "README.txt", "old_string": "a", "new_string": "b"}
        else:
            ti = {"file_path": "README.txt", "content": "x"}
        payload = {**base, "tool_name": tool, "tool_input": ti}
        if event == "PostToolUse":
            payload["tool_response"] = {"output": "ok"}
            payload["tool_output"] = "ok"
        return payload
    if AUQ_BRANCH_ENABLED and "AskUserQuestion" in alts:
        question = "Which colour?"
        payload = {
            **base,
            "tool_name": "AskUserQuestion",
            "tool_input": {"questions": [{
                "question": question, "header": "Colour",
                "options": [{"label": "Red", "description": "red"},
                            {"label": "Blue", "description": "blue"}],
                "multiSelect": False,
            }]},
        }
        if event == "PostToolUse":
            payload["tool_response"] = {"answers": {question: "Red"}}
        return payload
    return None


class EveryRegisteredHookIsSilentOnAPass(unittest.TestCase):
    def test_every_registered_hook_is_silent_on_a_neutral_payload(self):
        settings_path = os.path.join(SNAPSHOT_DIR, ".claude", "settings.json")
        regs = _registrations(settings_path)
        self.assertGreater(len(regs), 20, "settings.json registrations not read")
        offenders = []
        stderr_findings = []
        non_exempt = [r for r in regs if r[2] not in ALLOWED_PASS_OUTPUT and r[2] not in NO_NEUTRAL_PAYLOAD]
        with tempfile.TemporaryDirectory() as scratch:
            os.makedirs(os.path.join(scratch, ".git"))
            os.makedirs(os.path.join(scratch, ".claude"))
            shutil.copy(settings_path, os.path.join(scratch, ".claude", "settings.json"))
            _link_dir(HOOKS_DIR, os.path.join(scratch, ".claude", "hooks"))
            env = {
                "PATH": os.environ.get("PATH", ""),
                "HOME": scratch,
                "USERPROFILE": scratch,
                "CLAUDE_PROJECT_DIR": scratch,
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            for mode in ("off", "full"):
              with self.subTest(mode=mode):
                mode_env = dict(env, LAIATH_CLAIM_AUDIT=mode)
                mode_checked = 0
                mode_no_payload = 0
                for event, matcher, stem, flags, path in regs:
                    if stem in ALLOWED_PASS_OUTPUT or stem in NO_NEUTRAL_PAYLOAD:
                        continue
                    payload = _neutral_payload(event, matcher, scratch)
                    if payload is None:
                        mode_no_payload += 1
                        offenders.append(f"{mode}:{event}:{matcher}:{stem}: no neutral payload and not named in NO_NEUTRAL_PAYLOAD")
                        continue
                    script = path.replace("${CLAUDE_PROJECT_DIR}", SNAPSHOT_DIR)
                    proc = subprocess.run(
                        [sys.executable, *flags, script],
                        input=json.dumps(payload), capture_output=True, text=True,
                        cwd=scratch, env=mode_env, timeout=60,
                    )
                    mode_checked += 1
                    if proc.returncode != 0 or proc.stdout.strip():
                        offenders.append(
                            f"{mode}:{event}:{matcher}:{stem}: exit {proc.returncode}, stdout {proc.stdout.strip()[:120]!r}")
                    if proc.stderr.strip():
                        stderr_findings.append(f"{mode}:{event}:{matcher}:{stem}: stderr {proc.stderr.strip()[:120]!r}")
                # HOOK-CHANGE-TRIAGE hook-message-contract: the floor of driven hooks is the non-exempt registration count, no longer a fixed 10.
                # failure was "n/a (floor raised)"; verdict: TEST-WRONG; evidence: docs/standards/hook-script-programming-standard.md section 8 M4 (silent pass); action: test edited.
                self.assertGreaterEqual(mode_checked, len(non_exempt), "too few hooks were driven")
                # floor: every non-exempt registration is driven or named as an offender (no silent drop)
                self.assertEqual(mode_checked + mode_no_payload, len(non_exempt), "a non-exempt registration was neither driven nor reported")
        _report("T-A stderr on a neutral pass", stderr_findings)
        if ENFORCE:
            self.assertEqual(stderr_findings, [], "hooks that write stderr on a pass: %s" % stderr_findings)
        self.assertEqual(offenders, [], "hooks that print on a pass: %s" % offenders)

    def test_bypass_approval_hook_is_driven_by_the_auq_payload(self):
        """Base-red: with the AUQ branch off the hook has no neutral payload."""
        global AUQ_BRANCH_ENABLED
        settings_path = os.path.join(SNAPSHOT_DIR, ".claude", "settings.json")
        regs = [r for r in _registrations(settings_path) if r[2] == "claim-bypass-approval"]
        self.assertEqual(sorted(r[0] for r in regs), ["PostToolUse", "PreToolUse"])
        for event, matcher, stem, _flags, _path in regs:
            self.assertIsNotNone(_neutral_payload(event, matcher, "/tmp"), event)
        AUQ_BRANCH_ENABLED = False
        try:
            for event, matcher, stem, _flags, _path in regs:
                self.assertIsNone(_neutral_payload(event, matcher, "/tmp"),
                                  "no neutral payload and not named in NO_NEUTRAL_PAYLOAD: " + stem)
                self.assertNotIn(stem, NO_NEUTRAL_PAYLOAD)
        finally:
            AUQ_BRANCH_ENABLED = True

    def test_every_exemption_names_a_registered_hook(self):
        settings_path = os.path.join(SNAPSHOT_DIR, ".claude", "settings.json")
        stems = {r[2] for r in _registrations(settings_path)}
        stale = sorted((set(NO_NEUTRAL_PAYLOAD) | set(ALLOWED_PASS_OUTPUT)) - stems
                       - {"option-pipeline-conduct"})
        self.assertEqual(stale, [], "exemption names a hook that is not registered: %s" % stale)


def _report(title, findings):
    """Report mode: print each finding on its own line (the findings list); ENFORCE decides whether it fails."""
    for f in findings:
        print("FINDING [%s] %s" % (title, f))


def _scratch_env(scratch, extra=None):
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": scratch,
        "USERPROFILE": scratch,
        "CLAUDE_PROJECT_DIR": scratch,
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    env.update(extra or {})
    return env


def _write_transcript(scratch, prompt, name="tr.jsonl"):
    path = os.path.join(scratch, name)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"type": "user", "message": {"content": prompt}}) + "\n")
        fh.write(json.dumps({"type": "assistant", "message": {"content": [{"type": "text", "text": "done"}]}}) + "\n")
    return path


def _write_ledger(scratch, items):
    path = os.path.join(scratch, "subtasks.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"schema": "v1", "scope": "t", "next_id": 9, "items": items}, fh)
    return path


def _stop_payload(event, scratch, prompt="hello"):
    tp = _write_transcript(scratch, prompt)
    base = {"hook_event_name": event, "session_id": "silent-pass-test", "cwd": scratch, "transcript_path": tp,
            "stop_hook_active": False}
    if event == "SubagentStop":
        base.update({"agent_type": "research", "agent_id": "a1", "agent_transcript_path": tp,
                     "last_assistant_message": "done"})
    return base


def _dispatch_payload(scratch):
    return {"hook_event_name": "PreToolUse", "session_id": "silent-pass-test", "cwd": scratch, "tool_name": "Agent",
            "tool_input": {"subagent_type": "research", "description": "benign", "prompt": "Read one file."}}


def _autoclose_payload(prompt):
    return lambda scratch: _stop_payload("SubagentStop", scratch, prompt)


def _prep_ledger(items):
    def prep(scratch):
        _write_ledger(scratch, items)
    return prep


def _ledger_env(scratch):
    return {"LAIATH_SUBTASKS_FILE": os.path.join(scratch, "subtasks.json")}


def _seal_key_env(scratch):
    return {"CLAIM_AUDIT_SEAL_KEY_FILE": os.path.join(scratch, "seal.key")}


def _prep_seal_key(scratch):
    with open(os.path.join(scratch, "seal.key"), "wb") as fh:
        fh.write(bytes(range(32)))


# SKIP_PATHS = {hook stem: [(label, build_payload(scratch), env_fn(scratch) or None, prep(scratch) or None)]}
# Each row is a skip, no-op or benign path that must print nothing on stdout and stderr (exit 0).
SKIP_PATHS = {
    # HOOK-CHANGE-TRIAGE: the no-ledger, not-in-ledger and cancelled rows used to print AUTOCLOSE-SKIPPED and were not silent paths; they
    # are silent now (the auto-close hook stays silent on a skip, with a note in the fault log); the rows stay and assert stdout and stderr empty.
    "subtask-autoclose": [
        ("no SUBTASK line", _autoclose_payload("Go."), _ledger_env, _prep_ledger({})),
        ("no ledger file", _autoclose_payload("Go.\nSUBTASK: t1\n"), _ledger_env, None),
        ("item not in ledger", _autoclose_payload("Go.\nSUBTASK: t1\n"), _ledger_env, _prep_ledger({})),
        ("item cancelled", _autoclose_payload("Go.\nSUBTASK: t1\n"), _ledger_env,
         _prep_ledger({"t1": {"id": "t1", "status": "cancelled"}})),
        ("item completed", _autoclose_payload("Go.\nSUBTASK: t1\n"), _ledger_env,
         _prep_ledger({"t1": {"id": "t1", "status": "completed"}})),
    ],
    "claim-main-stop": [("empty-transcript Stop", lambda sc: _stop_payload("Stop", sc), None, None)],
    "stop-audit-enforcer": [("empty-transcript Stop", lambda sc: _stop_payload("Stop", sc), None, None)],
    "phase-audit-enforcer": [("empty-transcript Stop", lambda sc: _stop_payload("Stop", sc), None, None)],
    "check-gate-enforcer": [("empty-transcript Stop", lambda sc: _stop_payload("Stop", sc), None, None)],
    "claim-author-hold": [("empty-transcript SubagentStop", lambda sc: _stop_payload("SubagentStop", sc), None, None)],
    "subagent-live-hold": [("empty-transcript SubagentStop", lambda sc: _stop_payload("SubagentStop", sc), None, None)],
    "kernel-routing-gate": [("benign research dispatch", _dispatch_payload, None, None)],
    "implement-dispatch-gate": [("benign research dispatch", _dispatch_payload, None, None)],
    "audit-recursion-guard": [("benign research dispatch", _dispatch_payload, None, None)],
    # HOOK-CHANGE-TRIAGE: the no-flag-file row appends the audit_mode row through L.transact, and `_claim_ledger._sealer` writes its
    # stderr line when no seal key exists; the scratch home has none; verdict: TEST-WRONG;
    # evidence: claim-seal-key-provision.py is the only key writer and runs at SessionStart, so a running notice hook always finds a key and the
    # missing-key line is the seal-key-missing gap notice of a box without a provisioned key, not a skip-path print; action: the row provisions a key file (`CLAIM_AUDIT_SEAL_KEY_FILE`).
    "kill-switch-notice": [("no flag file", lambda sc: {"hook_event_name": "UserPromptSubmit", "session_id": "silent-pass-test",
                                                        "cwd": sc, "prompt": "hello"}, _seal_key_env, _prep_seal_key)],
}


def run_skip_row(script, flags, payload, env):
    """(returncode, stdout, stderr) of one hook process; bounded by timeout (no recursion, one spawn per row)."""
    proc = subprocess.run([sys.executable, *flags, script], input=json.dumps(payload), capture_output=True, text=True,
                          cwd=payload.get("cwd") or None, env=env, timeout=60)
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def skip_path_findings(skip_paths, hooks_dir=None):
    """Offender lines for every SKIP_PATHS row that exits non-zero or prints on stdout or stderr."""
    out = []
    for stem, rows in sorted(skip_paths.items()):
        for label, build, env_fn, prep in rows:
            with tempfile.TemporaryDirectory() as scratch:
                os.makedirs(os.path.join(scratch, ".git"))
                os.makedirs(os.path.join(scratch, ".claude"))
                os.makedirs(os.path.join(scratch, ".laiath"))
                _link_dir(HOOKS_DIR, os.path.join(scratch, ".claude", "hooks"))
                # hooks derive their repo root from their own path (abspath, symlinks kept): run the hook through the
                # scratch tree so `.laiath/scripts` resolves; the snapshot holds hooks only, so a row would otherwise
                # print a HOOK-ERROR import fault instead of exercising its skip path.
                _link_dir(os.path.join(REPO_ROOT, ".laiath", "scripts"), os.path.join(scratch, ".laiath", "scripts"))
                script = os.path.join(hooks_dir or os.path.join(scratch, ".claude", "hooks"), stem + ".py")
                if prep:
                    prep(scratch)
                payload = build(scratch)
                env = _scratch_env(scratch, env_fn(scratch) if env_fn else None)
                rc, so, se = run_skip_row(script, [], payload, env)
                if rc != 0 or so or se:
                    out.append("%s [%s]: exit %d, stdout %r, stderr %r" % (stem, label, rc, so[:100], se[:100]))
    return out


class SkipPathsAreSilent(unittest.TestCase):
    # HOOK-CHANGE-TRIAGE hook-message-contract: skip, no-op and benign paths of eleven hooks must exit 0 with empty stdout and stderr; new check (hooks-governance section 2 silent pass);
    # failure was "a skip path printed a notice on a pass"; verdict: HOOK-WRONG;
    # evidence: .claude/rules/hooks-governance.md section 2 says a passing hook prints nothing, so a printing skip row is a hook defect and the row stays; action: test added, hook output removed.
    def test_every_skip_path_is_silent(self):
        for stem, rows in SKIP_PATHS.items():
            self.assertTrue(os.path.isfile(os.path.join(HOOKS_DIR, stem + ".py")), stem)
            self.assertTrue(rows, stem)
        findings = skip_path_findings(SKIP_PATHS)
        _report("T-A skip path prints", findings)
        if ENFORCE:
            self.assertEqual(findings, [], "skip paths that print: %s" % findings)

    # HOOK-CHANGE-TRIAGE hook-message-contract: a temp hook that prints a systemMessage on its skip path must come back as exactly one finding;
    # failure was "the skip-path detector accepts a printing hook"; verdict: TEST-WRONG;
    # evidence: skip_path_findings flags any row whose stdout is non-empty and the noisy-hook source below prints one JSON line; action: control added, no hook edited.
    def test_positive_control_a_printing_hook_is_a_finding(self):
        """Mutated input: a temp hook that prints on a skip path turns the detector on."""
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "noisy-hook.py"), "w", encoding="utf-8") as fh:
                fh.write("import sys\nsys.stdin.read()\nprint('{\"systemMessage\": \"x\"}')\n")
            rows = {"noisy-hook": [("skip", _dispatch_payload, None, None)]}
            found = skip_path_findings(rows, hooks_dir=tmp)
        self.assertEqual(len(found), 1, found)
        self.assertIn("noisy-hook [skip]", found[0])

    # HOOK-CHANGE-TRIAGE hook-message-contract: every ALLOWED_PASS_OUTPUT entry needs a known class and a stated reason, so the allow list cannot grow unexplained;
    # failure was "an allow-list row with no class or reason"; verdict: TEST-WRONG;
    # evidence: ALLOWED_PASS_OUTPUT above documents class injector, act-notice or session-state per row (hooks-governance section 2); action: check added, no hook edited.
    def test_allowed_pass_output_is_minimal(self):
        for stem, val in ALLOWED_PASS_OUTPUT.items():
            self.assertIn(val[0], ("injector", "act-notice", "session-state"), stem)
            self.assertTrue(val[1], stem)


# T-C: a hook output that is a systemMessage alone (no model-visible field) is user-UI-only.
MODEL_FIELDS = {"decision", "permissionDecision", "additionalContext", "reason", "permissionDecisionReason", "hookSpecificOutput"}
HOOK_ERROR_PRINTS = {"claim-verdict-recorder", "subtask-autoclose"}  # closed list, "remove under M3"; subtask-autoclose keeps only its helper-import HOOK-ERROR print (kept: still prints)


def _dict_keys(node):
    return {k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}


def _sysmsg_only_dicts(tree):
    """Dict nodes with a systemMessage key and no model-visible key."""
    out = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Dict):
            keys = _dict_keys(n)
            if "systemMessage" in keys and not (keys & MODEL_FIELDS):
                out.append(n)
    return out


def _is_hook_error_dict(node):
    for k, v in zip(node.keys, node.values):
        if isinstance(k, ast.Constant) and k.value == "systemMessage":
            return "HOOK-ERROR" in ast.unparse(v)
    return False


def _is_output_call(call):
    f = call.func
    if isinstance(f, ast.Name) and f.id == "print":
        return True
    return (isinstance(f, ast.Attribute) and f.attr == "write" and isinstance(f.value, ast.Attribute)
            and f.value.attr in ("stdout",))


def static_scan(source, stem):
    """Finding lines `<stem>:<line> ...` for prints of a systemMessage-only dict, direct or through a same-file helper."""
    tree = ast.parse(source)
    helpers = set()
    for fn in ast.walk(tree):
        if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for r in ast.walk(fn):
                if isinstance(r, ast.Return) and r.value is not None and any(
                        d in _sysmsg_only_dicts(r.value) for d in ast.walk(r.value) if isinstance(d, ast.Dict)):
                    helpers.add(fn.name)
    out = []
    for call in ast.walk(tree):
        if not (isinstance(call, ast.Call) and _is_output_call(call)):
            continue
        hit = None
        for arg in call.args:
            for d in _sysmsg_only_dicts(arg):
                hit = "systemMessage-only output"
                if _is_hook_error_dict(d):
                    # an import-fault fallback print (the fault log itself cannot be imported); tagged so the real
                    # findings are not buried: the closed list is exempt, the rest is reported as its own class.
                    hit = None if stem in HOOK_ERROR_PRINTS else "systemMessage-only output [import-fault HOOK-ERROR]"
                    if hit is None:
                        break
            for sub in ast.walk(arg):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id in helpers:
                    hit = "systemMessage-only output via %s()" % sub.func.id
            if hit:
                break
        if hit:
            out.append("%s:%d %s" % (stem, call.lineno, hit))
    return out


class SystemMessageOnlyStaticScan(unittest.TestCase):
    def test_no_systemmessage_only_prints_in_hooks(self):
        findings = []
        for name in sorted(os.listdir(HOOKS_DIR)):
            if not name.endswith(".py"):
                continue
            path = os.path.join(HOOKS_DIR, name)
            try:
                with open(path, encoding="utf-8") as fh:
                    findings += static_scan(fh.read(), name[:-3])
            except (SyntaxError, OSError):
                continue
        _report("T-C systemMessage-only output", [f for f in findings if "[import-fault HOOK-ERROR]" not in f])
        _report("T-C import-fault HOOK-ERROR print", [f for f in findings if "[import-fault HOOK-ERROR]" in f])
        # HOOK-CHANGE-TRIAGE hook-message-contract: the import-fault HOOK-ERROR prints are exempt by class: the fault log itself
        # cannot be imported when the import fails, so the print is the only channel left; they are listed above, never hidden.
        # failure was "n/a (enforce flip, assertion narrowed to the non-exempt class)"; verdict: TEST-WRONG; evidence: docs/standards/hook-script-programming-standard.md section 8 M3 and M4 (the HOOK-ERROR fallback is the one closed-mode print); action: test edited.
        non_exempt_findings = [f for f in findings if "[import-fault HOOK-ERROR]" not in f]
        if ENFORCE:
            self.assertEqual(non_exempt_findings, [], "systemMessage-only prints: %s" % non_exempt_findings)

    def test_positive_control_detector_flags_injected_violation(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: the static scan must flag a direct and a helper-routed systemMessage-only print, spare a mixed dict, and exempt only the HOOK-ERROR fallback of the closed list;
        # failure was "static_scan misses a systemMessage-only print or exempts the wrong hook"; verdict: TEST-WRONG;
        # evidence: static_scan and HOOK_ERROR_PRINTS above define those four cases, and systemMessage alone reaches no model (hooks-governance section 2); action: controls added, no hook edited.
        bad = "import json\nprint(json.dumps({'systemMessage': 'note'}))\n"
        self.assertEqual(len(static_scan(bad, "x")), 1)
        via = ("import json\ndef _m():\n    return json.dumps({'systemMessage': 'n'})\nprint(_m())\n")
        self.assertEqual(len(static_scan(via, "x")), 1)
        # HOOK-CHANGE-TRIAGE hook-message-contract: a dict that also carries a model-visible key is not flagged, and the HOOK-ERROR import fallback is exempt only for the closed-list hook;
        # failure was "a mixed dict flagged, or the fallback exempted for other-hook"; verdict: TEST-WRONG;
        # evidence: MODEL_FIELDS and HOOK_ERROR_PRINTS above decide both cases, and only subtask-autoclose and claim-verdict-recorder are listed; action: controls added, no hook edited.
        ok = "import json\nprint(json.dumps({'decision': 'block', 'reason': 'r', 'systemMessage': 'n'}))\n"
        self.assertEqual(static_scan(ok, "x"), [])
        err = "import json\nprint(json.dumps({'systemMessage': f'HOOK-ERROR x {1}'}))\n"
        self.assertEqual(static_scan(err, "subtask-autoclose"), [])
        self.assertEqual(len(static_scan(err, "other-hook")), 1)


class PrePushPassGrantsNoPermission(unittest.TestCase):
    def test_pre_push_pass_grants_no_permission(self):
        hook = load_hook("pre-push-harness-check.py")
        for payload in (
            {"tool_name": "Bash", "tool_input": {"command": "echo ok"}},
            {"tool_name": "Read", "tool_input": {"file_path": "x"}},
        ):
            buf = io.StringIO()
            with redirect_stdout(buf):
                hook._run(payload)
            self.assertNotIn("decision", buf.getvalue(), buf.getvalue())
            self.assertEqual(buf.getvalue().strip(), "")


class MarkerReminderStillInjects(unittest.TestCase):
    """Regression guard: silencing the pass paths must not silence the reminder."""

    def test_marker_reminder_still_injects_on_added_test(self):
        hook = load_hook("post-test-marker-reminder.py")
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "laiath", "crates", "foo", "tests", "bar.rs")
            os.makedirs(os.path.dirname(path))
            body = "#[test]\nfn brand_new_test() {\n    assert!(true);\n}\n"
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(body)
            payload = {"tool_name": "Write", "tool_input": {"file_path": path, "content": body}}
            old_stdin = sys.stdin
            sys.stdin = io.StringIO(json.dumps(payload))
            buf = io.StringIO()
            try:
                with redirect_stdout(buf):
                    hook.main()
            finally:
                sys.stdin = old_stdin
        out = json.loads(buf.getvalue())
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG. The "[MARKER REMINDER]" banner was dropped by
        # marker reminder row; the reminder now starts "New test sites lack markers".
        # Evidence: post-test-marker-reminder.py msg text; test_post_reminder_hooks.py same triage.
        self.assertTrue(out["hookSpecificOutput"]["additionalContext"].startswith("New test sites lack markers"))


class CheckDocTierPostToolUse(unittest.TestCase):
    """check-doc-tier.py emits PostToolUse additionalContext on notices and stays silent on standards."""

    def _run_hook(self, payload: dict, cwd: str) -> str:
        script = os.path.join(HOOKS_DIR, "check-doc-tier.py")
        proc = subprocess.run(
            [sys.executable, "-I", "-S", script],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=30,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return proc.stdout.strip()

    def test_unclassified_doc_emits_additional_context_on_multiedit(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc = os.path.join(tmp, "docs", "misc", "mystery-note.md")
            os.makedirs(os.path.dirname(doc))
            with open(doc, "w", encoding="utf-8") as fh:
                fh.write("# Mystery\n\nBody.\n")
            payload = {
                "hook_event_name": "PostToolUse",
                "tool_name": "MultiEdit",
                "tool_input": {"file_path": doc, "edits": []},
            }
            raw = self._run_hook(payload, tmp)
        out = json.loads(raw)
        # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG. SID-009 M3: the no-rule warning is model-facing only,
        # so check-doc-tier.py no longer sets systemMessage; the text lives in additionalContext.
        # Evidence: check-doc-tier.py no-rule branch (verdict "check-doc-tier: warned (no-tier-rule)" + NEXT).
        self.assertNotIn("systemMessage", out)
        ctx = out["hookSpecificOutput"]["additionalContext"]
        self.assertIn("check-doc-tier: warned (no-tier-rule)", ctx)
        self.assertIn("NEXT: add frontmatter", ctx)
        self.assertEqual(out["hookSpecificOutput"]["hookEventName"], "PostToolUse")

    def test_standard_id_and_docs_standards_pass_silently(self):
        with tempfile.TemporaryDirectory() as tmp:
            std_doc = os.path.join(tmp, "docs", "standards", "sample-standard.md")
            os.makedirs(os.path.dirname(std_doc))
            with open(std_doc, "w", encoding="utf-8") as fh:
                fh.write("---\nstandard_id: SID-099\n---\n# Sample\n")
            raw1 = self._run_hook(
                {"hook_event_name": "PostToolUse", "tool_name": "Write", "tool_input": {"file_path": std_doc}},
                tmp,
            )
            self.assertEqual(raw1, "")

            other_std = os.path.join(tmp, "docs", "misc", "sid-marked.md")
            os.makedirs(os.path.dirname(other_std))
            with open(other_std, "w", encoding="utf-8") as fh:
                fh.write("---\nstandard_id: SID-098\n---\n# Marked\n")
            raw2 = self._run_hook(
                {"hook_event_name": "PostToolUse", "tool_name": "Edit", "tool_input": {"file_path": other_std}},
                tmp,
            )
            self.assertEqual(raw2, "")


if __name__ == "__main__":
    unittest.main(verbosity=2)
