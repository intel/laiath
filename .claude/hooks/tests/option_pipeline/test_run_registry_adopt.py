#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`main_live` adopts sub-agent shell rows whose owner's last row is a stop.

Run with: python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_run_registry_adopt.py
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
from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _run_registry as reg  # noqa: E402

SCRIPT = os.path.join(REPO_ROOT, ".laiath", "scripts", "run_registry_shadow.py")
# HOOK-CHANGE-TRIAGE 2026-12-10 adopt tests: new file, DECLARED names the cases; verdict: ADDED
DECLARED = {
    "adopt_stopped_owner", "owner_running_excluded", "owner_resumed_excluded", "unknown_owner_excluded",
    "taskstop_closes_adopted", "expiry_unchanged", "agent_kind_not_adopted", "live_rows_unchanged",
    "fixture_long_running_shell", "fixture_second_shell", "shadow_adopt_flag",
}
SID = "sess-adopt"
OWN = "acfa8b72d016f72c7"      # owner of a long-running shell (sub-agent file agent-<id>.jsonl)
OWN2 = "a959b0b82e5b4d17d"     # a sub-agent owner of a second shell


class AdoptTests(unittest.TestCase):
    def setUp(self):
        d = os.path.join(REPO_ROOT, ".laiath", "tmp", "run")
        os.makedirs(d, exist_ok=True)
        self.root = tempfile.mkdtemp(prefix="i28adopt-", dir=d)
        self.addCleanup(shutil.rmtree, self.root, True)
        self.addCleanup(setattr, reg, "ADOPT", reg.ADOPT)
        reg.ADOPT = True

    def put(self, rows):
        for r in rows:
            self.assertTrue(reg.append(self.root, SID, dict({"v": 1}, **r)))

    def live(self, now, **kw):
        return sorted(reg.main_live(self.root, SID, now=now))

    def test_declared_names(self):
        self.assertEqual({n[5:] for n in dir(AdoptTests) if n.startswith("test_")} - {"declared_names"}, DECLARED)

    def test_adopt_stopped_owner(self):
        self.put([{"ts": 100, "ev": "launch", "kind": "agent", "id": OWN, "owner": None},
                  {"ts": 110, "ev": "launch", "kind": "shell", "id": "bx1", "owner": OWN, "out": "/nonexistent/bx1.output"},
                  {"ts": 120, "ev": "stop", "kind": "agent", "id": OWN, "owner": None}])
        self.assertEqual(self.live(130), ["bx1"])
        reg.ADOPT = False
        self.assertEqual(self.live(130), [])

    # must-not: the owner is still running, so its shell is the owner's, not the main thread's
    def test_owner_running_excluded(self):
        self.put([{"ts": 100, "ev": "launch", "kind": "agent", "id": OWN, "owner": None},
                  {"ts": 110, "ev": "launch", "kind": "shell", "id": "bx1", "owner": OWN}])
        self.assertEqual(self.live(130), [OWN])

    # must-not: the owner stopped and was resumed (a later launch row), so it is live again
    def test_owner_resumed_excluded(self):
        self.put([{"ts": 100, "ev": "launch", "kind": "agent", "id": OWN, "owner": None},
                  {"ts": 110, "ev": "launch", "kind": "shell", "id": "bx1", "owner": OWN},
                  {"ts": 120, "ev": "stop", "kind": "agent", "id": OWN, "owner": None},
                  {"ts": 125, "ev": "launch", "kind": "agent", "id": OWN, "owner": None, "via": "resume"}])
        self.assertEqual(self.live(130), [OWN])

    # must-not: the owner has no row at all
    def test_unknown_owner_excluded(self):
        self.put([{"ts": 110, "ev": "launch", "kind": "shell", "id": "bx1", "owner": "a-unknown"}])
        self.assertEqual(self.live(130), [])

    def test_taskstop_closes_adopted(self):
        self.put([{"ts": 100, "ev": "launch", "kind": "agent", "id": OWN, "owner": None},
                  {"ts": 110, "ev": "launch", "kind": "shell", "id": "bx1", "owner": OWN},
                  {"ts": 120, "ev": "stop", "kind": "agent", "id": OWN, "owner": None}])
        self.assertEqual(self.live(130), ["bx1"])
        self.put([{"ts": 140, "ev": "stop", "kind": "shell", "id": "bx1", "owner": None, "via": "stop-tool"}])
        self.assertEqual(self.live(150), [])

    def test_expiry_unchanged(self):
        self.put([{"ts": 100, "ev": "launch", "kind": "agent", "id": OWN, "owner": None},
                  {"ts": 110, "ev": "launch", "kind": "shell", "id": "bx1", "owner": OWN},
                  {"ts": 120, "ev": "stop", "kind": "agent", "id": OWN, "owner": None}])
        self.assertEqual(self.live(110 + reg.NO_OUT_S), ["bx1"])
        self.assertEqual(self.live(111 + reg.NO_OUT_S), [])          # NO_OUT_S counts from the shell row's own ts

    # must-not: an agent-kind row of a stopped owner is not adopted
    def test_agent_kind_not_adopted(self):
        self.put([{"ts": 100, "ev": "launch", "kind": "agent", "id": OWN, "owner": None},
                  {"ts": 110, "ev": "launch", "kind": "agent", "id": "a-child", "owner": OWN},
                  {"ts": 120, "ev": "stop", "kind": "agent", "id": OWN, "owner": None}])
        self.assertEqual(self.live(130), [])

    def test_live_rows_unchanged(self):
        self.put([{"ts": 100, "ev": "launch", "kind": "agent", "id": OWN, "owner": None},
                  {"ts": 110, "ev": "launch", "kind": "shell", "id": "bx1", "owner": OWN},
                  {"ts": 120, "ev": "stop", "kind": "agent", "id": OWN, "owner": None}])
        self.assertEqual(sorted(reg.live_rows(self.root, SID, None, 130)), [])
        self.assertEqual(sorted(reg.live_rows(self.root, SID, OWN, 130)), ["bx1"])

    def _tp(self, owner, shell, owner_stop):
        # replay of the TP shape: sub-agent launches a shell, stops; the main thread sees the shell only through a notification
        self.put([{"ts": 1000, "ev": "launch", "kind": "agent", "id": owner, "owner": None},
                  {"ts": 1010, "ev": "launch", "kind": "shell", "id": shell, "owner": owner},
                  {"ts": owner_stop, "ev": "stop", "kind": "agent", "id": owner, "owner": None}])
        self.assertEqual(self.live(owner_stop + 5), [shell])
        self.put([{"ts": owner_stop + 60, "ev": "stop", "kind": "shell", "id": shell, "owner": None}])   # notification closes it
        self.assertEqual(self.live(owner_stop + 61), [])

    def test_fixture_long_running_shell(self):
        self._tp(OWN, "bywwchl7q", 2000)

    def test_fixture_second_shell(self):
        self._tp(OWN2, "by69kqyvw", 2000)

    def test_shadow_adopt_flag(self):
        t = "2026-12-10T10:00:%02dZ"
        r = lambda o, n: json.dumps(dict(o, timestamp=t % n, sessionId="s1"))
        rows = [r({"type": "user", "message": {"role": "user", "content": "go"}}, 0),
                r({"type": "assistant", "message": {"id": "m1", "role": "assistant", "content": [{"type": "text", "text": "Done."}]}}, 1)]
        root = os.path.join(self.root, "tr")
        os.makedirs(root)
        with open(os.path.join(root, "t.jsonl"), "w", encoding="utf-8") as f:
            f.write("\n".join(rows) + "\n")
        out = {}
        for name, extra in (("off", []), ("on", ["--adopt"])):
            rep = os.path.join(self.root, name + ".md")
            p = subprocess.run([sys.executable, "-I", SCRIPT, "--dir", root, "--report", rep] + extra,
                               capture_output=True, text=True, timeout=120)
            self.assertEqual(p.returncode, 0, p.stderr)
            out[name] = open(rep, encoding="utf-8").read()
        self.assertNotIn("held_to_released_strict", out["off"])
        self.assertIn("flips_real: 0", out["off"])
        self.assertIn("flips_subagent_owned: 0", out["off"])
        self.assertIn("held_to_released_strict: 0", out["on"])
        self.assertIn("flips_real: 0", out["on"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
