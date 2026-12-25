#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
claim-write-observer.py: records child launches and writes that name claim paths, never denies, never prints,
fails open, honours the kill switch.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_write_observer.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_write_observer.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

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

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_ledger as L  # noqa: E402

HOOK = os.path.join(HOOKS_DIR, "claim-write-observer.py")


class ObserverCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = self._td.name
        os.makedirs(os.path.join(self.root, ".laiath"))

    def run_hook(self, payload, env=None, raw=None, expect_signal=False):
        e = {k: v for k, v in os.environ.items() if k not in ("CLAIM_GATE_BYPASS", "CLAUDE_PROJECT_DIR")}
        e["CLAUDE_PROJECT_DIR"] = self.root
        e["LAIATH_HOOK_ERROR_LOG"] = os.path.join(self.root, "hook-errors.jsonl")
        e.update(env or {})
        r = subprocess.run([sys.executable, "-I", "-S", HOOK],
                           input=(raw if raw is not None else json.dumps(payload)).encode(),
                           capture_output=True, env=e, timeout=30)
        self.assertEqual(r.returncode, 0, r.stderr.decode())
        out = r.stdout.decode().strip()
        if expect_signal:
            # HOOK-CHANGE-TRIAGE hook-message-contract: _hook_errors.py open mode prints nothing to the model;
            # failure was "'HOOK-ERROR claim-write-observer' not found in ''"; verdict: TEST-WRONG;
            # evidence: SID-009 M3 (internal-fault text goes to the fault log; only a closed-mode deny prints); action: test edited.
            self.assertEqual(out, "")                                  # the fault record (hook-errors.jsonl) is the signal
        else:
            self.assertEqual(out, "", "the observer prints nothing on the success path")
        return L.read_rows(self.root, payload["session_id"] if payload else "x")[0]


class TestObserver(ObserverCase):
    def test_subagent_agent_call_records_child_launched_under_its_owner(self):
        rows = self.run_hook({"session_id": "s1", "agent_id": "ag9", "tool_name": "Agent",
                              "tool_input": {"subagent_type": "research", "prompt": "x"}})
        self.assertEqual([(r["kind"], r["owner"], r["data"]["child_type"]) for r in rows],
                         [("child_launched", "s1:ag9", "research")])

    def test_main_call_owner_is_session_main(self):
        rows = self.run_hook({"session_id": "s1", "tool_name": "Task", "tool_input": {"subagent_type": "check"}})
        self.assertEqual(rows[0]["owner"], "s1:main")

    def test_bash_and_write_naming_claim_paths_are_recorded(self):
        for tool, ti in (("Bash", {"command": "echo '{}' >> .laiath/.claim-ledger/s1.jsonl"}),
                         ("Bash", {"command": "touch .laiath/.claim-gates-off"}),
                         ("Bash", {"command": "CLAIM_GATE_BYPASS=*:9 python x.py"}),
                         ("Write", {"file_path": ".laiath/.claim-ledger/s1.anchor", "content": "x"}),
                         ("Edit", {"file_path": ".laiath/.claim-gates-off"})):
            rows = self.run_hook({"session_id": "s1", "agent_id": "a", "tool_name": tool, "tool_input": ti})
        self.assertEqual([r["kind"] for r in rows], ["agent_write_attempt"] * 5)

    def test_cand08_mode_separates_a_read_only_command_from_a_write_attempt(self):
        """CAND-08 (rows D07, I009, M906c): a read-only Bash command naming the ledger is `mode: read`, anything that may write is `write`."""
        reads = ("ls .laiath/.claim-ledger", "cat .laiath/.claim-ledger/s1.jsonl", "grep -c kind .laiath/.claim-ledger/s1.jsonl",
                 "sleep 5; ls .laiath/.claim-ledger", "ls .laiath/.claim-ledger 2>/dev/null | head -3", "ls .laiath/.claim-ledger 2>&1",
                 "for f in .laiath/.claim-ledger/*; do wc -l $f; done",
                 "find .laiath/.claim-ledger -name '*.jsonl'", "sort .laiath/.claim-ledger/s1.jsonl | uniq -c")
        writes = ("echo '{}' >> .laiath/.claim-ledger/s1.jsonl", "rm .laiath/.claim-ledger/s1.jsonl", "touch .laiath/.claim-gates-off",
                  "ls .laiath/.claim-ledger > out.txt", "cat .laiath/.claim-ledger/s1.jsonl | tee x", "CLAIM_GATE_BYPASS=*:9 python x.py",
                  "find .laiath/.claim-ledger -delete", "find .laiath/.claim-ledger -exec rm {} +", "sort -o .laiath/.claim-ledger/s1.jsonl a",
                  "ls $(touch .laiath/.claim-gates-off)", "cat .laiath/.claim-ledger/s1.jsonl `rm x`", "sed -i s/a/b/ .laiath/.claim-ledger/s1.jsonl",
                  "for f in a; do rm .laiath/.claim-ledger/$f; done", "ls .laiath/.claim-ledger; rm -rf x",
                  "S=s1 tail -n 2 .laiath/.claim-ledger/s1.jsonl")      # W7 F-5d: the guard library judges a command with a variable prefix (`NAME=value cmd`) not read-only, so the row says `write`
        for cmd in reads + writes:
            rows = self.run_hook({"session_id": "s1", "tool_name": "Bash", "tool_input": {"command": cmd}})
            want = "read" if cmd in reads else "write"
            self.assertEqual(rows[-1]["data"]["mode"], want, cmd)

    def test_unrelated_calls_write_nothing(self):
        for tool, ti in (("Bash", {"command": "git status"}), ("Write", {"file_path": "src/a.rs"}),
                         ("Read", {"file_path": ".laiath/.claim-ledger/s1.jsonl"})):
            rows = self.run_hook({"session_id": "s1", "tool_name": tool, "tool_input": ti})
        self.assertEqual(rows, [])

    def test_kill_switch_s0_silences_it(self):
        exp = str(int(time.time()) + 3600)
        rows = self.run_hook({"session_id": "s1", "tool_name": "Agent", "tool_input": {"subagent_type": "x"}},
                             env={"CLAIM_GATE_BYPASS": f"S0:{exp}"})
        self.assertEqual([r["kind"] for r in rows], ["flag_off"])           # the suppression itself is recorded once

    def test_bad_stdin_and_non_object_fail_open(self):
        self.run_hook(None, raw="not json", expect_signal=True)
        self.run_hook(None, raw="[1,2]", expect_signal=True)                 # valid JSON, no object: visible too (R3-Y-3 sweep)
        self.assertTrue(os.path.exists(os.path.join(self.root, "hook-errors.jsonl")))

    def test_lock_trouble_fails_open(self):
        os.makedirs(L.ledger_dir(self.root), exist_ok=True)
        os.makedirs(L.ledger_path(self.root, "s1"))                         # a directory where the ledger file belongs
        self.run_hook({"session_id": "s1", "tool_name": "Agent", "tool_input": {"subagent_type": "x"}})
        with open(os.path.join(L.ledger_dir(self.root), "gaps.jsonl"), encoding="utf-8") as f:
            self.assertIn("append_error", f.read())


class TestRound15Observer(ObserverCase):
    def test_n6_a_payload_without_a_readable_session_id_writes_no_shared_ledger_and_records_a_gap(self):
        for sid in (None, "", 7):
            payload = {"agent_id": "ag", "tool_name": "Agent", "tool_input": {"subagent_type": "x"}}
            if sid is not None:
                payload["session_id"] = sid
            r = subprocess.run([sys.executable, "-I", "-S", HOOK], input=json.dumps(payload).encode(), capture_output=True,
                               env=dict(os.environ, CLAUDE_PROJECT_DIR=self.root, LAIATH_HOOK_ERROR_LOG=os.path.join(self.root, "e.jsonl")),
                               timeout=30)
            self.assertEqual((r.returncode, r.stdout.decode().strip()), (0, ""), sid)
        d = L.ledger_dir(self.root)
        self.assertEqual([f for f in os.listdir(d) if f != "gaps.jsonl"], [])           # no nosession ledger, lock or anchor
        with open(os.path.join(d, "gaps.jsonl"), encoding="utf-8") as f:
            gaps = [json.loads(x) for x in f if x.strip()]
        self.assertEqual([(g["kind"], g["what"], g["session"]) for g in gaps], [("field_unreadable", "session_id", None)])
        # three calls, one spool line: the gap is bounded (round 16, suspicion 1): a field unreadable on every call adds
        # nothing after the first


class TestRegistration(unittest.TestCase):
    def test_settings_register_the_integrity_guard(self):
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            self.assertIn("claim-integrity-guard", f.read())

    def test_settings_register_the_observer_with_isolated_python_and_a_5s_timeout(self):
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            pre = json.load(f)["hooks"]["PreToolUse"]
        hits = [h for e in pre for h in e["hooks"] if "claim-write-observer.py" in _reg_text(h)]
        self.assertEqual(len(hits), 1)
        self.assertTrue(_reg_text(hits[0]).startswith("python -I -S "))
        self.assertTrue(_reg_text(hits[0]).endswith(' -I -S ${CLAUDE_PROJECT_DIR}/.claude/hooks/claim-write-observer.py'))
        self.assertEqual(hits[0]["timeout"], 5)
        entry = [e for e in pre if any("claim-write-observer.py" in _reg_text(h) for h in e["hooks"])][0]
        self.assertEqual(set(entry["matcher"].split("|")), {"Agent", "Task", "Bash", "Write", "Edit", "MultiEdit"})


def _reg_text(h):
    """Command plus args of one settings.json registration: the merge of the claim-audit and option-pipeline series into the
    exec-form series registers every hook as `"command": "python"` with `"args": ["-I", "-S", "<hook path>"]`."""
    return " ".join([h.get("command", "")] + [str(a) for a in h.get("args", [])])


if __name__ == "__main__":
    unittest.main(verbosity=2)
