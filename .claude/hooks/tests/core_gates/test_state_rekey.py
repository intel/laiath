# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Per-session state files of audit-loop-enforcer and ralph-loop (`.audit-loop-state/<sid>.json`,
`.ralph-state/<sid>[-<agent>].json`): two sessions never share state; no session id keeps the legacy single file."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)

import _task_pointer  # noqa: E402

_ENV = ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID")


def _load(name: str, fname: str):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HOOKS_DIR, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class StateRekeyTest(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.pop(k, None) for k in _ENV}
        self._tmp = tempfile.TemporaryDirectory(dir=os.path.join(os.getcwd(), ".laiath", "tmp")
                                                if os.path.isdir(os.path.join(os.getcwd(), ".laiath", "tmp")) else None)
        self.root = self._tmp.name

    def tearDown(self):
        _task_pointer.set_payload(None)
        for k, v in self._saved.items():
            if v is not None:
                os.environ[k] = v
        self._tmp.cleanup()

    def test_audit_loop_state_per_session(self):
        m = _load("audit_loop_enforcer_t", "audit-loop-enforcer.py")
        _task_pointer.set_payload({"session_id": "sess-A"})
        m.save_state(self.root, {"iteration": 2})
        # HOOK-CHANGE-TRIAGE 2026-12-21: per-session audit-loop/ralph state files; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: _task_pointer.py + audit-loop-enforcer.py + ralph-loop.py rekey; action: coverage added with the commit.
        self.assertTrue(os.path.isfile(os.path.join(self.root, ".laiath", ".audit-loop-state", "sess-A.json")))
        self.assertFalse(os.path.exists(os.path.join(self.root, ".laiath", ".audit-loop-state.json")))
        _task_pointer.set_payload({"session_id": "sess-B"})
        self.assertEqual(m.load_state(self.root), {})  # positive control: B must not see A's state
        _task_pointer.set_payload({"session_id": "sess-A"})
        self.assertEqual(m.load_state(self.root), {"iteration": 2})
        m.clear_state(self.root)
        self.assertEqual(m.load_state(self.root), {})
        _task_pointer.set_payload(None)  # no sid -> legacy single file
        m.save_state(self.root, {"iteration": 1})
        # HOOK-CHANGE-TRIAGE 2026-12-21: per-session audit-loop/ralph state files; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: _task_pointer.py + audit-loop-enforcer.py + ralph-loop.py rekey; action: coverage added with the commit.
        self.assertTrue(os.path.isfile(os.path.join(self.root, ".laiath", ".audit-loop-state.json")))

    def test_ralph_state_per_session_and_agent(self):
        m = _load("ralph_loop_t", "ralph-loop.py")
        _task_pointer.set_payload({"session_id": "sess-A"})
        m._STATE_AGENT_ID = "ag1"
        m.save_state(self.root, {"task": "t", "iteration": 3, "started_at": None})
        self.assertTrue(os.path.isfile(os.path.join(self.root, ".laiath", ".ralph-state", "sess-A-ag1.json")))
        _task_pointer.set_payload({"session_id": "sess-B"})
        # HOOK-CHANGE-TRIAGE 2026-12-21: per-session audit-loop/ralph state files; failure was none (new check, no old assertion changed or removed); verdict: ADDED; evidence: _task_pointer.py + audit-loop-enforcer.py + ralph-loop.py rekey; action: coverage added with the commit.
        self.assertEqual(m.load_state(self.root)["iteration"], 0)  # positive control: other session sees fresh state
        _task_pointer.set_payload({"session_id": "sess-A"})
        self.assertEqual(m.load_state(self.root)["iteration"], 3)
        _task_pointer.set_payload(None)
        m._STATE_AGENT_ID = ""
        m.save_state(self.root, {"task": "t", "iteration": 1, "started_at": None})
        self.assertTrue(os.path.isfile(os.path.join(self.root, ".laiath", ".ralph-state.json")))


if __name__ == "__main__":
    unittest.main()
