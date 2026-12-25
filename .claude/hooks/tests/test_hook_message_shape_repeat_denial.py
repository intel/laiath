# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Repeat-denial shape of the hook message contract (docs/standards/hook-script-programming-standard.md section 8, SID-009): the repeat-denial form and the 200 byte
`systemMessage`. A repeat of the same hook + reason id + lineage is the delta only (line 1 says `again` and the earlier reason, then
NEXT, STOP, DETAIL when it fits; at most 850 bytes); the state lives in `<project>/.laiath/.option-pipeline/hook-repeat/<hook>.json`
(at most 100 keys per hook). Every check measures real bytes of the real message. The runner switches the repeat form off for the other
test files (`LAIATH_HOOK_REPEAT_OFF=1`); this file switches it on for its own hook subprocesses."""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
HOOKS = Path(HERE).parent
sys.path.insert(0, HERE)

import _hookharness  # noqa: E402,F401  (provisions the default seal key like every hook test)

REPEAT_MAX, SYSTEM_MAX, LINE_MAX = 850, 200, 400
DASH = "—"

# Denying hooks whose first and repeat form go through `_hook_errors.repeat_form` / `shape_repeat`, and the two families that keep their
# own repeat state (option pipeline per-lineage block counts, debug-capture-gate `stop_hook_active`).
# HOOK-CHANGE-TRIAGE hook-message-contract: audit-recursion-guard, kernel-routing-gate, gap-file-write-gate and debug-capture-gate print no
# systemMessage on a deny/block any more (SID-009 M3), so they moved from REPEAT_USERS (capped systemMessage) to REPEAT_NO_SYSTEM; the repeat-form
# check still covers them (it reads REPEAT_USERS + REPEAT_NO_SYSTEM). failure was "no system cap in <hook>"; verdict: TEST-WRONG; evidence: SID-009 M3; action: test edited.
REPEAT_USERS = ("check-gate-enforcer", "headless-goal-guard", "headless-main-gate", "implement-tests-gate",
                "kernel-validation-gate", "post-merge-followup-check", "plan-write-gate", "ralph-loop", "pre-push-harness-check",
                "plan-explore-budget", "phase-audit-enforcer", "stop-audit-enforcer", "implement-dispatch-gate",
                "secret-literal-gate", "test-suite-gate", "protected-path-gate", "claim-step-gate", "claim-dispatch-gate",
                "claim-integrity-guard", "claim-pass-gate", "claim-author-hold", "claim-author-register-gate", "claim-main-stop",
                "option-pipeline-dispatch", "bash-background-guard")
SELF_STATE = ("option-pipeline-auq", "stop-gate")        # their own state: denied[lineage] counts in `_option_pipeline.py`
# Stateless deniers: no repeat state; every deny NEXT names a changed input (new superseding id, fixed labels, no prefilled answers),
# so the same call is never meant to repeat; the systemMessage is still capped (claim-bypass-approval.py:151).
# HOOK-CHANGE-TRIAGE: verdict: HOOK-WRONG (SID-009 M1: the user systemMessage copy of the bypass deny is dropped), evidence claim-bypass-approval.py deny print.
STATELESS_CAPPED = ()
NO_SYSTEM_STATELESS = ("claim-bypass-approval",)               # deny is `permissionDecisionReason` only
SYSTEM_CAPPED = REPEAT_USERS + SELF_STATE + STATELESS_CAPPED
# a denier that uses the shared repeat form but prints no systemMessage (its deny is `permissionDecisionReason` only).
# HOOK-CHANGE-TRIAGE 2026-11-29 concurrency-guard: claim-concurrency-guard.py registered; failure was "none (new coverage)";
# verdict: ADDED; evidence: .claude/hooks/claim-concurrency-guard.py (deny uses repeat_form and prints no systemMessage); action: name added to REPEAT_NO_SYSTEM.
# HOOK-CHANGE-TRIAGE 2026-12-10 plain-pytest-gate: plain-pytest-gate.py registered; failure was "none (new coverage)"; verdict: ADDED;
# evidence: .claude/hooks/plain-pytest-gate.py (deny uses repeat_form and prints no systemMessage); action: name added to REPEAT_NO_SYSTEM.
REPEAT_NO_SYSTEM = ("plain-pytest-gate", "claim-concurrency-guard", "audit-recursion-guard", "kernel-routing-gate", "gap-file-write-gate", "debug-capture-gate", "claim-handback-gate", "claim-seat-isolation", "agent-message-topology-gate", "subagent-live-gate", "subagent-live-hold")
CONSTANT_SYSTEM = {"option-pipeline-dispatch": "Option pipeline: dispatch stopped; see the reason."}   # a fixed sentence, measured below
# HOOK-CHANGE-TRIAGE 2026-12-23: failure was "denying hooks outside the repeat/system-cap lists: ['subagent-loaded-audit']"; verdict: ADDED; evidence: subagent-loaded-audit.py:33,210 (block branch is dead code at the shipped value); action: name added to NOT_DENYING.
NOT_DENYING = ("audit-loop-enforcer", "subagent-loaded-audit")   # audit-loop-enforcer emits non-blocking context only (its docstring names `decision: block`); subagent-loaded-audit denies only if NORMATIVE_MISS_ACTION (subagent-loaded-audit.py:33, shipped warn) is flipped to block


def _helper():
    spec = importlib.util.spec_from_file_location("_hook_errors_5b", HOOKS / "_hook_errors.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _first(hook="demo-gate", rid="some-reason"):
    return "\n".join([
        "%s: denied (%s) %s Writing the file would skip the check." % (hook, rid, DASH),
        "NEXT: run the check first, then write the file.",
        "STOP: a second denial ends this attempt; do not retry the write.",
        "DETAIL: Findings:",
        "- a " + "x" * 300,
        "- b " + "y" * 300,
        "REF: projects/demo/notes.md",
    ])


class RepeatHelper(unittest.TestCase):
    def setUp(self):
        self.H = _helper()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self._saved = {k: os.environ.get(k) for k in ("CLAUDE_PROJECT_DIR", "LAIATH_HOOK_REPEAT_OFF")}
        os.environ["CLAUDE_PROJECT_DIR"] = self.tmp.name
        os.environ.pop("LAIATH_HOOK_REPEAT_OFF", None)
        self.addCleanup(self._restore)

    def _restore(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def test_first_is_unchanged_and_repeat_is_the_delta(self):
        pl = {"session_id": "s1"}
        t = _first()
        self.assertEqual(self.H.repeat_form("demo-gate", pl, t), t)
        r = self.H.repeat_form("demo-gate", pl, t)
        lines = r.split("\n")
        self.assertRegex(lines[0], r"^demo-gate: denied again \(some-reason\) %s denied before for reason some-reason" % DASH)
        self.assertTrue(lines[1].startswith("NEXT: "))
        self.assertTrue(any(x.startswith("STOP: ") for x in lines))
        self.assertNotIn("REF:", r)
        n = len(r.encode())
        self.assertLessEqual(n, REPEAT_MAX, n)
        self.assertLess(n, len(t.encode()))
        self.assertLessEqual(max(len(x.encode()) for x in lines), LINE_MAX)

    def test_detail_section_is_kept_whole_or_dropped(self):
        pl = {"session_id": "s2"}
        small = "\n".join(["demo-gate: denied (r) %s Do not." % DASH, "NEXT: do x.", "STOP: stop.", "DETAIL: Findings:", "- a", "- b"]
                          + ["REF: " + "z" * 390] * 3)
        self.H.repeat_form("demo-gate", pl, small)
        r = self.H.repeat_form("demo-gate", pl, small)
        self.assertIn("DETAIL: Findings:\n- a\n- b", r)
        big = _first()
        self.H.repeat_form("demo-gate", pl, big)
        r2 = self.H.repeat_form("demo-gate", pl, big)
        self.assertNotIn("DETAIL:", r2)                           # the 650 byte block does not fit: dropped whole, never a bare label

    def test_key_is_hook_reason_and_lineage(self):
        t = _first(rid="a")
        self.assertEqual(self.H.repeat_form("demo-gate", {"session_id": "s1"}, t), t)
        self.assertEqual(self.H.repeat_form("demo-gate", {"session_id": "s2"}, t), t)                    # another lineage
        self.assertEqual(self.H.repeat_form("demo-gate", {"session_id": "s1", "agent_id": "ag"}, t), t)  # a subagent of the session
        other = _first(rid="b")
        self.assertEqual(self.H.repeat_form("demo-gate", {"session_id": "s1"}, other), other)            # another reason id
        self.assertNotEqual(self.H.repeat_form("demo-gate", {"session_id": "s1"}, t), t)

    def test_state_never_grows_without_bound(self):
        for i in range(self.H.REPEAT_KEYS_MAX + 40):
            self.H.repeat_form("demo-gate", {"session_id": "s%d" % i}, _first())
        path = os.path.join(self.tmp.name, ".laiath", ".option-pipeline", "hook-repeat", "demo-gate.json")
        with open(path, encoding="utf-8") as fh:
            state = json.load(fh)
        self.assertEqual(len(state), self.H.REPEAT_KEYS_MAX)
        self.assertNotIn("some-reason|s0", state)                 # the oldest went first
        self.assertEqual(os.listdir(os.path.dirname(path)), ["demo-gate.json"])

    def test_off_switch_no_project_dir_and_foreign_text_give_the_first_text(self):
        t = _first()
        os.environ["LAIATH_HOOK_REPEAT_OFF"] = "1"
        self.assertEqual(self.H.repeat_form("demo-gate", {"session_id": "x"}, t), t)
        self.assertEqual(self.H.repeat_form("demo-gate", {"session_id": "x"}, t), t)
        os.environ.pop("LAIATH_HOOK_REPEAT_OFF")
        os.environ["CLAUDE_PROJECT_DIR"] = os.path.join(self.tmp.name, "absent")
        self.assertEqual(self.H.repeat_form("demo-gate", {"session_id": "x"}, t), t)
        self.assertEqual(self.H.repeat_form("demo-gate", {"session_id": "x"}, t), t)
        os.environ["CLAUDE_PROJECT_DIR"] = self.tmp.name
        for foreign in ("plain text", "other-hook: denied (a) %s b\nNEXT: c" % DASH):
            self.assertEqual(self.H.repeat_form("demo-gate", {}, foreign), foreign)
            self.assertEqual(self.H.repeat_form("demo-gate", {}, foreign), foreign)

    def test_corrupt_state_gives_the_first_text_and_heals(self):
        d = os.path.join(self.tmp.name, ".laiath", ".option-pipeline", "hook-repeat")
        os.makedirs(d)
        with open(os.path.join(d, "demo-gate.json"), "w") as fh:
            fh.write("{not json")
        t = _first()
        self.assertEqual(self.H.repeat_form("demo-gate", {"session_id": "q"}, t), t)
        self.assertNotEqual(self.H.repeat_form("demo-gate", {"session_id": "q"}, t), t)

    def test_system_cap_bytes_and_tail(self):
        self.assertLessEqual(len(self.H.system_cap("w " * 400).encode()), SYSTEM_MAX)
        self.assertLessEqual(len(self.H.system_cap("é" * 300).encode()), SYSTEM_MAX)
        self.assertEqual(self.H.system_cap("short text"), "short text")
        out = self.H.system_cap("w " * 400, tail="HOOK-ERROR demo record-lost: probe")
        self.assertTrue(out.endswith(" HOOK-ERROR demo record-lost: probe"))
        self.assertLessEqual(len(out.encode()), SYSTEM_MAX)


class RealHookRepeat(unittest.TestCase):
    """The real hook process denies the same input twice in one project directory and session."""

    def _run(self, project, payload):
        env = {k: v for k, v in os.environ.items() if not k.startswith("LAIATH_HOOK_REPEAT")}
        env.update({"CLAUDE_PROJECT_DIR": project, "LAIATH_HEADLESS_GOAL": "1"})
        p = subprocess.run([sys.executable, "-I", "-S", str(HOOKS / "headless-goal-guard.py")], input=json.dumps(payload),
                           capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(p.returncode, 0, p.stderr)
        return json.loads(p.stdout)

    def test_schedulewakeup_deny_first_then_delta(self):
        with tempfile.TemporaryDirectory() as proj:
            pl = {"hook_event_name": "PreToolUse", "tool_name": "ScheduleWakeup", "session_id": "sess-1",
                  "tool_input": {"delaySeconds": 240, "noop": True, "prompt": "resume note"}}
            o1, o2 = self._run(proj, pl), self._run(proj, pl)
            r1 = o1["hookSpecificOutput"]["permissionDecisionReason"]
            r2 = o2["hookSpecificOutput"]["permissionDecisionReason"]
            self.assertRegex(r1.split("\n")[0], r"^headless-goal-guard: denied \(schedulewakeup\)")
            self.assertRegex(r2.split("\n")[0], r"^headless-goal-guard: denied again \(schedulewakeup\) %s denied before" % DASH)
            self.assertTrue(r2.split("\n")[1].startswith("NEXT: "))
            self.assertLessEqual(len(r2.encode()), REPEAT_MAX)
            # HOOK-CHANGE-TRIAGE hook-message-contract: the deny/block hooks dropped their user-only systemMessage copy (SID-009 M3);
            # failure was "KeyError: 'systemMessage'"; verdict: TEST-WRONG;
            # evidence: SID-009 M3, headless-goal-guard.py deny print (reason only); action: test edited.
            self.assertNotIn("systemMessage", o1)
            self.assertNotIn("systemMessage", o2)
            other = dict(pl, session_id="sess-2")                       # another lineage starts again with the first text
            self.assertEqual(self._run(proj, other)["hookSpecificOutput"]["permissionDecisionReason"], r1)


    def test_claim_step_gate_null_claims_repeat_keeps_the_full_text(self):
        """harness-test #102: a repeated `step_null_claims` deny keeps its DETAIL (the claim that blocks the call), never the bare
 `denied again` delta that hid the cause for hours."""
        with tempfile.TemporaryDirectory() as proj:
            os.makedirs(os.path.join(proj, ".laiath"))
            pl = {"hook_event_name": "PreToolUse", "tool_name": "Agent", "session_id": "sess-1", "cwd": proj, "tool_use_id": "t1",
                  "tool_input": {"subagent_type": "implement", "prompt": "do the work", "description": "d"}}
            env = {k: v for k, v in os.environ.items() if not k.startswith("LAIATH_HOOK_REPEAT")}
            env["CLAUDE_PROJECT_DIR"] = proj
            outs = []
            for call in ("t1", "t2"):
                p = subprocess.run([sys.executable, str(HOOKS / "claim-step-gate.py")], input=json.dumps(dict(pl, tool_use_id=call)),
                                   capture_output=True, text=True, env=env, timeout=60)
                self.assertEqual(p.returncode, 0, p.stderr)
                outs.append(json.loads(p.stdout)["hookSpecificOutput"]["permissionDecisionReason"])
            self.assertTrue(outs[0].startswith("claim-step-gate: denied (step_null_claims)"), outs[0])
            self.assertIn("DETAIL: ", outs[0])
            self.assertEqual(outs[1], outs[0])

class SystemMessageLimit(unittest.TestCase):
    def test_option_pipeline_constant_system_texts_fit(self):
        sys.path.insert(0, str(HOOKS))
        import _option_pipeline as L
        for k, v in L._SCOPE_HEADS.items():
            self.assertLessEqual(len(v["system"].encode()), SYSTEM_MAX, k)
        for name in ("AUQ_SYSTEM_DENY", "AUQ_SYSTEM_DENY_SCOPE"):
            # HOOK-CHANGE-TRIAGE (hook-message-contract): verdict: TEST-WRONG: was STOP_SYSTEM_INTERACTIVE in this name tuple and the L.stop_notice length check below it; both are deleted; evidence: the system-key rule of the hook message contract (SID-009 M3)

            self.assertLessEqual(len(getattr(L, name).encode()), SYSTEM_MAX, name)

    def test_every_denying_hook_caps_its_system_message(self):
        for hook in SYSTEM_CAPPED:
            src = (HOOKS / (hook + ".py")).read_text(encoding="utf-8")
            with self.subTest(hook=hook):
                if hook in CONSTANT_SYSTEM:
                    self.assertIn(CONSTANT_SYSTEM[hook], src)
                    self.assertLessEqual(len(CONSTANT_SYSTEM[hook].encode()), SYSTEM_MAX)
                else:
                    # HOOK-CHANGE-TRIAGE hook-message-contract: implement-tests-gate, kernel-validation-gate and implement-dispatch-gate print no
                    # systemMessage on a deny any more (user-only companion dropped); failure was "no system cap in <hook>"; verdict: TEST-WRONG;
                    # evidence: SID-009 M3, implement-tests-gate.py:10; action: test edited (skip a hook with no deny-path systemMessage key; a hook that
                    # still emits one must cap it; the HOOK-ERROR import-failure line is the fixed fail-open notice and is not counted).
                    emits = [ln for ln in src.splitlines() if '"systemMessage"' in ln and "HOOK-ERROR" not in ln]
                    if not emits:
                        continue
                    self.assertRegex(src, r"system_cap|_cap_system|_herr_system_cap|note\.strip\(\)\[:200\]", "no system cap in " + hook)

    def test_every_repeat_user_calls_the_shared_helper(self):
        # HOOK-CHANGE-TRIAGE hook-message-contract: verdict: TEST-WRONG. subagent-live-hold is a silent valid pause now (note only, no output), so it has no repeat form;
        # subagent-live-gate owns the one text. Evidence: subagent-live-hold.py docstring.
        for hook in [h for h in REPEAT_USERS + REPEAT_NO_SYSTEM if h != "subagent-live-hold"]:
            src = (HOOKS / (hook + ".py")).read_text(encoding="utf-8")
            with self.subTest(hook=hook):
                self.assertRegex(src, r"repeat_form|shape_repeat|_herr_repeat", "no repeat form in " + hook)

    def test_registered_denying_hooks_are_all_listed(self):
        """A hook that emits a deny or block and is in none of the three groups is a gap of this test."""
        known = set(SYSTEM_CAPPED) | set(NOT_DENYING) | set(REPEAT_NO_SYSTEM) | set(NO_SYSTEM_STATELESS)
        deny = re.compile(r"permissionDecision[\"']\s*:\s*[\"']deny|\"decision\"\s*:\s*\"block\"|decision[\"']:\s*[\"']block")
        missing = []
        for f in sorted(glob.glob(str(HOOKS / "*.py"))):
            name = os.path.basename(f)[:-3]
            if name.startswith("_") or name in known:
                continue
            if deny.search(Path(f).read_text(encoding="utf-8")):
                missing.append(name)
        self.assertEqual(missing, [], "denying hooks outside the repeat/system-cap lists (add them or justify a stateless one in evidence)")

