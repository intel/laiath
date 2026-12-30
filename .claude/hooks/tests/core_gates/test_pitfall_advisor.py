#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
pitfall-advisor hook: action channel, failure channel, once-per-row markers, concurrency, corrupt state, telemetry
shape, no deny path, latency against bash-background-guard, settings registration (plan C-ADV, cases V02).

Run with:
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_pitfall_advisor.py
"""
from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

sys.path.insert(0, HOOKS_DIR)
import _pitfalls  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "pitfall-advisor.py")
GUARD = os.path.join(HOOKS_DIR, "bash-background-guard.py")
CONCURRENCY = 8  # fixed spawn bound for the concurrency test
TIMING_RUNS = 5  # fixed spawn bound per hook for the latency test
LAUNCH = "cd ~/q4pv && ./laiath-api --model m.gguf --port 8080 > server.log 2>&1"
PROBE = "curl -s localhost:8080/v1/chat/completions -d '{\"model\": \"default\", \"messages\": []}'"
SIG_LIB = "./laiath-api: error while loading shared libraries: liblaiath_kernels.so: cannot open shared object file"


def make_root():
    scratch = os.path.join(REPO_ROOT, ".laiath", "tmp")
    os.makedirs(scratch, exist_ok=True)
    root = tempfile.mkdtemp(dir=scratch, prefix="pitfall-adv-")
    os.makedirs(os.path.join(root, "docs", "harness"))
    os.makedirs(os.path.join(root, ".laiath", "telemetry"))
    os.makedirs(os.path.join(root, ".laiath", "tmp"))
    shutil.copy2(os.path.join(REPO_ROOT, _pitfalls.REGISTRY), os.path.join(root, _pitfalls.REGISTRY))
    return root


def pre_bash(cmd, **extra):
    return dict({"hook_event_name": "PreToolUse", "tool_name": "Bash", "tool_input": {"command": cmd},
                 "session_id": "sess-adv-0001"}, **extra)


def post_bash(output, event="PostToolUse", **extra):
    return dict({"hook_event_name": event, "tool_name": "Bash", "tool_input": {"command": "x"},
                 "tool_response": {"stdout": "", "stderr": output}, "session_id": "sess-adv-0001"}, **extra)


def run_hook(root, payload, hook=HOOK):
    env = dict(os.environ, CLAUDE_PROJECT_DIR=root, LAIATH_TMP_ROOT=os.path.join(root, ".laiath", "tmp"))
    for k in ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID", "LAIATH_HOOK_TEST_CHECKOUT"):
        env.pop(k, None)
    r = subprocess.run([sys.executable, "-I", "-S", hook], input=json.dumps(payload), capture_output=True, text=True,
                       encoding="utf-8", env=env, timeout=60)
    return r


def context_of(r):
    assert r.returncode == 0, r.stderr
    if not r.stdout.strip():
        return ""
    return json.loads(r.stdout)["hookSpecificOutput"]["additionalContext"]


def events_of(root):
    path = os.path.join(root, ".laiath", "telemetry", "events.ndjson")
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if '"pitfall.match"' in x]


class Base(unittest.TestCase):
    def setUp(self):
        self.root = make_root()
        self.addCleanup(shutil.rmtree, self.root, True)

    def fire(self, payload):
        return context_of(run_hook(self.root, payload))


class ActionChannel(Base):
    def test_launch_fires_with_prevention_and_fix(self):
        out = self.fire(pre_bash(LAUNCH))
        self.assertTrue(out.startswith("PITFALL P-LAUNCH-LIBPATH ["), out)
        self.assertIn("laiath_server.sh", out)
        self.assertIn("If it already failed:", out)
        self.assertLessEqual(len(out.split("\n")[0]), 480)

    def test_probe_default_fires(self):
        self.assertIn("P-MODEL-ID-UNSERVED", self.fire(pre_bash(PROBE)))

    def test_once_per_row_per_agent(self):
        self.assertTrue(self.fire(pre_bash(LAUNCH)))
        self.assertEqual(self.fire(pre_bash(LAUNCH)), "")
        self.assertTrue(self.fire(pre_bash(LAUNCH, agent_id="sub-1", agent_type="runner")))
        self.assertEqual(self.fire(pre_bash(LAUNCH, agent_id="sub-1", agent_type="runner")), "")

    def test_output_has_no_deny_keys(self):
        r = run_hook(self.root, pre_bash(LAUNCH))
        out = json.loads(r.stdout)
        self.assertEqual(list(out), ["hookSpecificOutput"])
        self.assertEqual(sorted(out["hookSpecificOutput"]), ["additionalContext", "hookEventName"])
        with open(HOOK, encoding="utf-8") as fh:
            src = fh.read()
        self.assertNotIn("permissionDecision", src)
        self.assertNotIn('"decision"', src)

    def test_write_script_with_bare_launch_fires(self):
        body = "#!/bin/bash\nexport LD_LIBRARY_PATH=/other/lib\n./laiath-api --model m.gguf --port 8080\n"
        out = self.fire({"hook_event_name": "PreToolUse", "tool_name": "Write", "session_id": "sess-adv-0001",
                         "tool_input": {"file_path": "/home/u/q4pv/run_stage.sh", "content": body}})
        self.assertIn("P-LAUNCH-LIBPATH", out)

    def test_multiedit_script_fires(self):
        out = self.fire({"hook_event_name": "PreToolUse", "tool_name": "MultiEdit", "session_id": "sess-adv-0001",
                         "tool_input": {"file_path": "/home/u/q4pv/run_stage.sh",
                                        "edits": [{"old_string": "a", "new_string": "./laiath-api --port 1"}]}})
        self.assertIn("P-LAUNCH-LIBPATH", out)

    def test_non_script_write_is_silent(self):
        out = self.fire({"hook_event_name": "PreToolUse", "tool_name": "Write", "session_id": "sess-adv-0001",
                         "tool_input": {"file_path": "/home/u/notes.txt", "content": "./laiath-api --port 1\n"}})
        self.assertEqual(out, "")

    def test_neutral_and_unknown_payloads_silent(self):
        for p in ({}, {"hook_event_name": "PreToolUse"}, pre_bash("ls -la"), {"hook_event_name": "SessionStart"},
                  post_bash("all fine")):
            self.assertEqual(self.fire(p), "")

    def test_blank_stdin_and_garbage_pass_silently(self):
        for raw in ("", "not json", "[]"):
            r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=raw, capture_output=True, text=True,
                               timeout=30, env=dict(os.environ, CLAUDE_PROJECT_DIR=self.root))
            self.assertEqual((r.returncode, r.stdout), (0, ""))


class FailureChannel(Base):
    def test_post_tool_use_and_failure_event_emit_once(self):
        a = self.fire(post_bash(SIG_LIB, "PostToolUse", tool_use_id="tu-1"))
        b = self.fire(post_bash(SIG_LIB, "PostToolUseFailure", tool_use_id="tu-1"))
        self.assertIn("P-LAUNCH-LIBPATH", a)
        self.assertEqual(b, "")
        self.assertEqual(len(events_of(self.root)), 1)

    def test_failure_event_alone_delivers_fix(self):
        out = self.fire({"hook_event_name": "PostToolUseFailure", "tool_name": "Bash", "session_id": "sess-adv-0001",
                         "tool_input": {"command": "x"}, "error": "Exit code 127\n" + SIG_LIB, "tool_use_id": "tu-9"})
        self.assertIn("If it already failed:", out)

    def test_repeat_adds_gap_hint_once(self):
        first = self.fire(post_bash(SIG_LIB, tool_use_id="tu-1"))
        self.assertNotIn("runtime-failure gap", first)
        second = self.fire(post_bash(SIG_LIB, tool_use_id="tu-2"))
        self.assertIn("record a runtime-failure gap row", second)
        self.assertNotIn("PITFALL P-LAUNCH-LIBPATH [", second)
        third = self.fire(post_bash(SIG_LIB, tool_use_id="tu-3"))
        self.assertEqual(third, "")

    def test_failure_text_without_signature_silent(self):
        self.assertEqual(self.fire(post_bash("level_zero: device ok\nmodel ok")), "")


class StateAndTelemetry(Base):
    def test_concurrent_calls_emit_exactly_once(self):
        def one(_):
            return context_of(run_hook(self.root, pre_bash(LAUNCH, agent_id="sub-c", agent_type="runner")))
        with ThreadPoolExecutor(max_workers=CONCURRENCY) as ex:
            outs = list(ex.map(one, range(CONCURRENCY)))
        self.assertEqual(len([o for o in outs if o]), 1, outs)

    def test_corrupt_state_dir_still_emits_once_per_call(self):
        seen = os.path.join(self.root, ".laiath", "tmp", "s", "sess-adv", "pitfalls-seen")
        os.makedirs(os.path.dirname(seen))
        with open(seen, "w", encoding="utf-8") as fh:  # a file where the marker directory belongs
            fh.write("corrupt")
        out = self.fire(pre_bash(LAUNCH))
        self.assertEqual(out.count("PITFALL P-LAUNCH-LIBPATH"), 1)

    def test_telemetry_event_has_exactly_the_pinned_keys(self):
        self.fire(pre_bash(LAUNCH, agent_type="runner", agent_id="sub-t"))
        ev = events_of(self.root)
        self.assertEqual(len(ev), 1)
        e = ev[0]
        self.assertEqual(sorted(e), sorted(["event_name", "timestamp", "ts", "session_id", "event", "level", "agent",
                                            "row", "channel"]))
        self.assertEqual((e["event_name"], e["event"], e["level"], e["agent"], e["row"], e["channel"], e["session_id"]),
                         ("pitfall.match", "match", "INFO", "runner", "P-LAUNCH-LIBPATH", "action", "sess-adv-0001"))
        self.assertIsInstance(e["timestamp"], float)
        self.assertRegex(e["ts"], r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")

    def test_build_event_matches_emitter_output(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("pitfall_advisor_mod", HOOK)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.assertEqual(sorted(mod.build_event("s", "main", "P-X", "failure")),
                         ["agent", "channel", "event", "event_name", "level", "row", "session_id", "timestamp", "ts"])
        self.assertEqual(mod.build_event(None, "main", "P-X", "dispatch")["session_id"], "")


class Meta(unittest.TestCase):
    def test_every_row_sample_passes_the_prefilter(self):
        import importlib.util
        s = importlib.util.spec_from_file_location("pitfall_advisor_mod2", HOOK)
        mod = importlib.util.module_from_spec(s)
        s.loader.exec_module(mod)
        for r in _pitfalls.load(REPO_ROOT):
            cmd = (r.get("sample_trigger") or {}).get("command")
            if cmd:
                self.assertTrue(mod._has(cmd, mod.ACTION_TOKENS), r["id"])
            if r.get("sample_signature"):
                self.assertTrue(mod._has(r["sample_signature"], mod.FAILURE_TOKENS), r["id"])

    def test_no_match_latency_is_bounded_by_guard_plus_50ms(self):
        root = make_root()
        self.addCleanup(shutil.rmtree, root, True)
        payload = pre_bash("ls -la")

        def best(hook):
            times = []
            for _ in range(TIMING_RUNS):
                t = time.perf_counter()
                run_hook(root, payload, hook)
                times.append(time.perf_counter() - t)
            return min(times)
        self.assertLessEqual(best(HOOK), best(GUARD) + 0.050)

    def test_settings_registration_and_launcher_form(self):
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as fh:
            hooks = json.load(fh)["hooks"]
        want = {"PreToolUse": "Bash|Write|Edit|MultiEdit", "PostToolUse": "Bash", "PostToolUseFailure": "Bash"}
        for event, matcher in want.items():
            found = [h for g in hooks.get(event, []) if g.get("matcher") == matcher for h in g["hooks"]
                     if any(a.endswith("pitfall-advisor.py") for a in h.get("args", []))]
            self.assertEqual(len(found), 1, event)
            self.assertEqual(found[0]["command"], "python")
            self.assertEqual(found[0]["args"][:2], ["-I", "-S"])
        r = subprocess.run([sys.executable, os.path.join(REPO_ROOT, ".laiath", "scripts", "hook_launcher_rewrite.py"),
                            "--check", os.path.join(REPO_ROOT, ".claude", "settings.json")],
                           capture_output=True, text=True, timeout=60)
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_budget_entry_present_and_totals_untouched(self):
        with open(os.path.join(HOOKS_DIR, "injection-budget.json"), encoding="utf-8") as fh:
            m = json.load(fh)
        entry = [h for h in m["hooks"] if h["hook"] == "pitfall-advisor.py"]
        self.assertEqual(len(entry), 1)
        self.assertEqual(entry[0]["max_chars"], 1000)
        self.assertEqual(entry[0]["verified_by"], "core_gates/test_pitfall_advisor.py")
        self.assertEqual(m["changelog"][-1]["totals"], m["totals"])

    def test_removing_the_advisor_keeps_budget_evaluation_green(self):
        """Positive control for the budget pair: without the registration the manifest entry is stale (fails), and
        with the entry removed as well the evaluation is green again."""
        sys.path.insert(0, HERE)
        import test_injection_budget as tib
        with open(tib.MANIFEST_PATH, encoding="utf-8") as fh:
            manifest = json.load(fh)
        by_hook, _ordered = tib.load_registrations()
        self.assertIn("pitfall-advisor.py", by_hook)
        by_removed = {k: v for k, v in by_hook.items() if k != "pitfall-advisor.py"}
        meas = {"totals": {}, "hook_max": {}, "outputs": []}
        fails, _ = tib.evaluate(manifest, by_removed, meas, {})
        self.assertTrue(any("stale manifest entry: pitfall-advisor.py" in f for f in fails))
        manifest2 = dict(manifest, hooks=[h for h in manifest["hooks"] if h["hook"] != "pitfall-advisor.py"])
        fails2, _ = tib.evaluate(manifest2, by_removed, meas, {})
        self.assertFalse(any("pitfall-advisor" in f for f in fails2))


if __name__ == "__main__":
    unittest.main()
