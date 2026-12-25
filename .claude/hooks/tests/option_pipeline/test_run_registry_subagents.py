#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`run_registry_shadow.py` replays sub-agent transcripts (owner = agent id) so `--adopt` is measurable.

Real-shape reference: a sub-agent file is `.../<session-id>/subagents/agent-<agent-id>.jsonl`,
whose rows carry `"agentId":"a449df8c57e30c878"` (the fixture uses such an id).

Run with: python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_run_registry_subagents.py
"""
from __future__ import annotations

import importlib.util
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
from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

SCRIPT = os.path.join(REPO_ROOT, ".laiath", "scripts", "run_registry_shadow.py")
DECLARED = {
    "adopt_flips_resolved", "missing_subagent_files_reported", "default_no_adopt_unchanged",
    "subagent_path_not_main", "owner_is_agent_id", "replay_lifts_registry_cap",
}
AID = "a449df8c57e30c878"      # agentId of the sub-agent file (see module docstring)
T = "2026-12-10T10:00:%02dZ"


def _row(o, n, **kw):
    return json.dumps(dict(o, timestamp=T % n, sessionId="s1", **kw))


def _notif(tid, n):
    return _row({"type": "user", "origin": {"kind": "task-notification"}, "message": {"role": "user", "content": [
        {"type": "text", "text": "<task-notification><task-id>%s</task-id><status>completed</status></task-notification>" % tid}]}}, n)


def _main():
    """Async Agent launch, its notification (owner stops), a text-only stop, then the notification of the sub-agent's shell bx1."""
    return "\n".join([
        _row({"type": "user", "message": {"role": "user", "content": "go"}}, 0),
        _row({"type": "assistant", "message": {"id": "m1", "role": "assistant", "content": [
            {"type": "tool_use", "id": "tuA", "name": "Agent", "input": {"prompt": "x", "subagent_type": "implement", "run_in_background": True}}]}}, 1),
        _row({"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tuA", "content": "launched"}]},
              "toolUseResult": {"status": "async_launched", "agentId": AID}}, 2),
        _notif(AID, 6),
        _row({"type": "assistant", "message": {"id": "m2", "role": "assistant", "content": [{"type": "text", "text": "Done."}]}}, 7),
        _row({"type": "assistant", "message": {"id": "m3", "role": "assistant", "content": [
            {"type": "text", "text": "Report: shell bx1 was launched by the sub-agent."}]}}, 8),
        _notif("bx1", 9),
        _row({"type": "assistant", "message": {"id": "m4", "role": "assistant", "content": [{"type": "text", "text": "Done."}]}}, 10),
    ]) + "\n"


def _sub():
    return "\n".join([
        _row({"type": "assistant", "message": {"id": "s1", "role": "assistant", "content": [
            {"type": "tool_use", "id": "tuB", "name": "Bash", "input": {"command": "sleep 9", "run_in_background": True}}]}}, 3, agentId=AID),
        _row({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "tuB", "content": "Command running in background with ID: bx1"}]},
              "toolUseResult": {"backgroundTaskId": "bx1", "stdout": ""}}, 4, agentId=AID),
    ]) + "\n"


class SubagentReplayTests(unittest.TestCase):
    def setUp(self):
        d = os.path.join(REPO_ROOT, ".laiath", "tmp", "run")
        os.makedirs(d, exist_ok=True)
        self.root = tempfile.mkdtemp(prefix="i28sub-", dir=d)
        self.addCleanup(shutil.rmtree, self.root, True)

    def tree(self, name, with_sub):
        base = os.path.join(self.root, name)
        os.makedirs(base)
        with open(os.path.join(base, "main1.jsonl"), "w", encoding="utf-8") as f:
            f.write(_main())
        if with_sub:
            sd = os.path.join(base, "main1", "subagents")
            os.makedirs(sd)
            with open(os.path.join(sd, "agent-%s.jsonl" % AID), "w", encoding="utf-8") as f:
                f.write(_sub())
        return base

    def report(self, base, *extra):
        rep = os.path.join(self.root, os.path.basename(base) + ".md")
        p = subprocess.run([sys.executable, "-I", SCRIPT, "--dir", base, "--report", rep] + list(extra),
                           capture_output=True, text=True, timeout=120)
        self.assertEqual(p.returncode, 0, p.stderr)
        return open(rep, encoding="utf-8").read()

    def test_declared_names(self):
        self.assertEqual({n[5:] for n in dir(SubagentReplayTests) if n.startswith("test_")} - {"declared_names"}, DECLARED)

    def test_adopt_flips_resolved(self):
        without = self.report(self.tree("nosub", False), "--adopt")
        withsub = self.report(self.tree("sub", True), "--adopt")
        # HOOK-CHANGE-TRIAGE 2026-12-10 sub-agent transcripts replayed; failure was "none (new coverage)"; verdict: ADDED
        self.assertIn("flips_subagent_owned: 1", without)
        # HOOK-CHANGE-TRIAGE 2026-12-10 sub-agent shell adopted after owner stop; failure was "none (new coverage)"; verdict: ADDED
        self.assertIn("held_to_released_strict: 0", withsub)
        # HOOK-CHANGE-TRIAGE 2026-12-10 sub-agent shell adopted after owner stop; failure was "none (new coverage)"; verdict: ADDED
        self.assertIn("flips_real: 0", withsub)

    # must-not hide: a shard with no sub-agent files is listed
    def test_missing_subagent_files_reported(self):
        text = self.report(self.tree("nosub", False))
        # HOOK-CHANGE-TRIAGE 2026-12-10 missing sub-agent files reported; failure was "none (new coverage)"; verdict: ADDED
        self.assertIn("shards with no sub-agent files: 1", text)
        # HOOK-CHANGE-TRIAGE 2026-12-10 missing sub-agent files reported; failure was "none (new coverage)"; verdict: ADDED
        self.assertEqual([ln for ln in text.splitlines() if ln.startswith("| missing | ") and "main1.jsonl" in ln].__len__(), 1)
        text = self.report(self.tree("sub", True))
        # HOOK-CHANGE-TRIAGE 2026-12-10 present files are counted, not listed missing; failure was "none (new coverage)"; verdict: ADDED
        self.assertIn("shards with no sub-agent files: 0", text)
        self.assertIn("subagent files replayed: 1", text)

    def test_default_no_adopt_unchanged(self):
        text = self.report(self.tree("sub", True))
        # HOOK-CHANGE-TRIAGE 2026-12-10 default report keeps no adopt line; failure was "none (new coverage)"; verdict: ADDED
        self.assertNotIn("held_to_released_strict", text)

    # must-not: a file under a subagents/ directory is never a stop source
    def test_subagent_path_not_main(self):
        base = self.tree("sub", True)
        one = self.report(base)
        # HOOK-CHANGE-TRIAGE 2026-12-10 --dir over subagents/ counts main stops only; failure was "none (new coverage)"; verdict: ADDED
        self.assertIn("stops compared: 3", one)
        os.remove(os.path.join(base, "main1", "subagents", "agent-%s.jsonl" % AID))
        # HOOK-CHANGE-TRIAGE 2026-12-10 same stop count without the sub-agent file; failure was "none (new coverage)"; verdict: ADDED
        self.assertIn("stops compared: 3", self.report(base))

    # repro: the replay registry reached 2.19 MB with sub-agent rows; the 2 MiB cap refused later launch rows (142 false flips)
    def test_replay_lifts_registry_cap(self):
        spec = importlib.util.spec_from_file_location("rrs_cap", SCRIPT)
        M = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(M)
        rr = M._load("_run_registry_cap", os.path.join(HOOKS_DIR, "_run_registry.py"))
        src = open(SCRIPT, encoding="utf-8").read()
        # HOOK-CHANGE-TRIAGE 2026-12-10 replay lifts CAP_BYTES; failure was 142 real flips from the 2 MiB cap; verdict: ADDED
        self.assertIn("reg.CAP_BYTES = 1 << 30", src)
        self.assertIn("UNMEASURED", src)                      # the docstring states the cap risk is unmeasured
        self.assertEqual(rr.CAP_BYTES, 2 * 1024 * 1024)      # the live hook keeps its cap

    def test_owner_is_agent_id(self):
        spec = importlib.util.spec_from_file_location("run_registry_shadow_i28e", SCRIPT)
        M = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(M)
        G = M._load("gate_replay", os.path.join(os.path.dirname(SCRIPT), "gate_replay.py"))
        if HOOKS_DIR not in sys.path:
            sys.path.insert(0, HOOKS_DIR)
        reg = M._load("_run_registry", os.path.join(HOOKS_DIR, "_run_registry.py"))
        rec = M._load("run_registry_record", os.path.join(HOOKS_DIR, "run-registry-record.py"))
        base = self.tree("own", True)
        tmp = os.path.join(self.root, "reg")
        os.makedirs(tmp)
        path = os.path.join(base, "main1.jsonl")
        _out, n = M.replay_file(G, rec, reg, path, tmp, M.find_subagent_files(path, []))
        rows = reg.rows(tmp, "shadow-main1", now=1796896810.0)  # 2026-12-10T10:00:10Z
        shells = [r for r in rows if r.get("ev") == "launch" and r.get("kind") == "shell" and r.get("id") == "bx1"]
        # HOOK-CHANGE-TRIAGE 2026-12-10 shell row owner is the sub-agent id; failure was "none (new coverage)"; verdict: ADDED
        self.assertEqual(n, 1)
        self.assertEqual([r.get("owner") for r in shells], [AID])


if __name__ == "__main__":
    unittest.main(verbosity=2)
