#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shadow replay script (`.laiath/scripts/run_registry_shadow.py`): registry vs transcript inference at each Stop.

Run with: python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_run_registry_shadow.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
from _hookharness import REPO_ROOT  # noqa: E402

SCRIPT = os.path.join(REPO_ROOT, ".laiath", "scripts", "run_registry_shadow.py")
DECLARED = {"shadow_script", "flip_categories", "gate_outputs", "replay_restores_outputs"}


def _row(o, ts):
    return json.dumps(dict(o, timestamp=ts, sessionId="s1"))


def _transcript(stop_result):
    """Main transcript: a background shell is launched, a TaskStop follows (`stop_result` is its toolUseResult), then a text-only stop."""
    t = "2026-12-09T10:00:%02dZ"
    return "\n".join([
        _row({"type": "user", "message": {"role": "user", "content": "go"}}, t % 0),
        _row({"type": "assistant", "message": {"id": "m1", "role": "assistant", "content": [
            {"type": "tool_use", "id": "tu1", "name": "Bash", "input": {"command": "sleep 9", "run_in_background": True}}]}}, t % 1),
        _row({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "tu1", "content": "Command running in background with ID: bx1"}]},
              "toolUseResult": {"backgroundTaskId": "bx1", "stdout": ""}}, t % 2),
        _row({"type": "assistant", "message": {"id": "m2", "role": "assistant", "content": [
            {"type": "tool_use", "id": "tu2", "name": "TaskStop", "input": {"task_id": "bx1"}}]}}, t % 3),
        _row({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "tu2", "content": "stopped"}]}, "toolUseResult": stop_result}, t % 4),
        _row({"type": "assistant", "message": {"id": "m3", "role": "assistant", "content": [{"type": "text", "text": "All done."}]}}, t % 5),
    ]) + "\n"


class ShadowTests(unittest.TestCase):
    def test_declared_names(self):
        self.assertEqual({n[5:] for n in dir(ShadowTests) if n.startswith("test_")} - {"declared_names"}, DECLARED)

    def test_shadow_script(self):
        d = os.path.join(REPO_ROOT, ".laiath", "tmp", "run")
        os.makedirs(d, exist_ok=True)
        root = tempfile.mkdtemp(prefix="i28shadow-t-", dir=d)
        self.addCleanup(shutil.rmtree, root, True)
        for name, res in (("agree", {"task_id": "bx1", "message": "Successfully stopped task: bx1"}), ("regonly", None)):
            os.makedirs(os.path.join(root, name))
            with open(os.path.join(root, name, name + ".jsonl"), "w", encoding="utf-8") as f:
                f.write(_transcript(res))
        report = os.path.join(root, "report.md")
        r = subprocess.run([sys.executable, "-I", SCRIPT, "--dir", os.path.join(root, "agree"), "--dir", os.path.join(root, "regonly"),
                            "--report", report], capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        text = open(report, encoding="utf-8").read()
        self.assertIn("stops compared: 2", text)
        self.assertIn("agree: 1", text)
        self.assertIn("registry-only (registry live, inference dead): 1", text)
        # HOOK-CHANGE-TRIAGE 2026-12-10 the report gained a "| missing | <main file> |" sub-agent table naming regonly.jsonl; verdict: TEST-WRONG (row filter must skip it)
        rows = [ln for ln in text.splitlines() if ln.startswith("| ") and "regonly.jsonl" in ln and not ln.startswith("| missing |")]
        self.assertEqual(len(rows), 1)
        self.assertIn("bx1", rows[0])
        self.assertFalse([ln for ln in text.splitlines() if "agree.jsonl" in ln and not ln.startswith("| missing |")])
        # HOOK-CHANGE-TRIAGE 2026-12-10 the report table gained two SENS rows (43200, 86400); failure was "4 sens rows, expected 4 got 6"; verdict: TEST-WRONG (stale row count pinned); evidence: the classify step (a shell live 21.5 h); action: filter set and count extended
        sens = [ln for ln in text.splitlines() if ln.startswith("| ") and ln.split("|")[1].strip() in ("1800", "3600", "7200", "14400", "43200", "86400")]
        self.assertEqual(len(sens), 6)

    # HOOK-CHANGE-TRIAGE 2026-12-10 shadow flip categories: failure was "none (new coverage)": sub-agent-owned shells and unrecordable agents were counted as real flips; verdict: ADDED; evidence: run_registry_shadow.py flip_category; action: test added.
    def test_flip_categories(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("run_registry_shadow_i28", SCRIPT)
        M = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(M)
        st = lambda *t: {"inf": list(t)}
        self.assertEqual(M.flip_category(st(("s1", "shell", "inferred")), ["s1"]), "subagent_owned")
        self.assertEqual(M.flip_category(st(("a1", "agent", "inferred")), ["a1"]), "unrecordable")
        # must-not: any launch-row id in the set is a real flip, whatever else is inferred
        self.assertEqual(M.flip_category(st(("s1", "shell", "inferred"), ("a2", "agent", "launch-row")), ["s1", "a2"]), "real")
        self.assertEqual(M.flip_category(st(("b1", "shell", "launch-row")), ["b1"]), "real")

    def _load_shadow(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("run_registry_shadow_i28", SCRIPT)
        M = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(M)
        return M

    # HOOK-CHANGE-TRIAGE 2026-12-10 failure was "none (new coverage)": replay read present-day output files for past instants; verdict: ADDED; evidence: run_registry_shadow.py gate_outputs; action: test added.
    def test_gate_outputs(self):
        M = self._load_shadow()
        d = os.path.join(REPO_ROOT, ".laiath", "tmp", "run")
        os.makedirs(d, exist_ok=True)
        root = tempfile.mkdtemp(prefix="i28gate-t-", dir=d)
        self.addCleanup(shutil.rmtree, root, True)
        p = os.path.join(root, "b1.output")
        open(p, "w").write("[exited with code 0]\n")
        os.utime(p, (1000.0, 1000.0))
        orig = lambda: {"b1": p, "gone": os.path.join(root, "gone.output")}
        self.assertEqual(M.gate_outputs(orig, 1010.0)(), {"b1": p})
        # must-not: a file written after the replayed instant is dropped (the replay artefact)
        self.assertEqual(M.gate_outputs(orig, 990.0)(), {})

    # HOOK-CHANGE-TRIAGE 2026-12-10 failure was "none (new coverage)": replay_file left reg._task_outputs patched; verdict: ADDED; evidence: run_registry_shadow.py replay_file try/finally; action: test added.
    def test_replay_restores_outputs(self):
        M = self._load_shadow()
        G = M._load("gate_replay", os.path.join(M.HERE, "gate_replay.py"))
        sys.path.insert(0, M.HOOKS)
        reg = M._load("_run_registry", os.path.join(M.HOOKS, "_run_registry.py"))
        rec = M._load("run_registry_record", os.path.join(M.HOOKS, "run-registry-record.py"))
        d = os.path.join(REPO_ROOT, ".laiath", "tmp", "run")
        os.makedirs(d, exist_ok=True)
        root = tempfile.mkdtemp(prefix="i28gate-r-", dir=d)
        self.addCleanup(shutil.rmtree, root, True)
        tp = os.path.join(root, "t.jsonl")
        with open(tp, "w", encoding="utf-8") as f:
            f.write(_transcript(None))
        orig = reg._task_outputs
        reg.CAP_BYTES = 1 << 30
        M.replay_file(G, rec, reg, tp, root)
        self.assertIs(reg._task_outputs, orig)


if __name__ == "__main__":
    unittest.main(verbosity=2)
