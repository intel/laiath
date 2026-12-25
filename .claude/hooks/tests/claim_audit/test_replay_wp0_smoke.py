#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
WP-0 replay smoke tests (plan R1-W12-1, R1-W17-5). Each `wp0-smoke-*.json` fixture is one recorded hook input plus the decision the pure
decision made for it; the replay (`claim_funnel._replay_one`) must reproduce that decision, and an edited decision field must be a mismatch:

    replay_smoke_pretool_allow   a PreToolUse payload through the S6 integrity guard, recorded decision allow
    replay_smoke_stop_block      a Stop payload through the S5 main-stop hook, recorded decision block
    replay_smoke_step_gate_allow a PreToolUse Agent payload through the S4 step gate, recorded decision allow
    replay_smoke_pass_gate_allow a PreToolUse Agent payload through the S7 pass gate, recorded decision allow

The fixture directory is `WP0_REPLAY_DIR` when set (the failing-copy proof points it at an edited copy), else the shared replay folder.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_replay_wp0_smoke.py -v
"""
from __future__ import annotations

import copy
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
import claim_funnel as CF  # noqa: E402

DIR = os.environ.get("WP0_REPLAY_DIR") or os.path.join(TESTS_DIR, "fixtures", "claim_audit", "replay")

# fixture name -> (replay kind, recorded decision)
SMOKE = {
    "wp0-smoke-pretool-allow": ("integrity", "allow"),
    "wp0-smoke-stop-block": ("stop", "block"),
    "wp0-smoke-step-gate-allow": ("step", "allow"),
    "wp0-smoke-pass-gate-allow": ("pass_gate", "allow"),
}


def load(name):
    with open(os.path.join(DIR, name + ".json"), encoding="utf-8") as f:
        return json.load(f)


class TestReplaySmoke(unittest.TestCase):
    def _smoke(self, name):
        kind, decision = SMOKE[name]
        e = load(name)
        self.assertEqual((e["kind"], e["name"], e["expect"]["decision"]), (kind, name, decision))
        self.assertEqual(CF._replay_one(e), [], name)                     # the recorded decision is reproduced
        bad = copy.deepcopy(e)                                            # the recorded decision field edited: a mismatch
        bad["expect"]["decision"] = "deny" if decision == "allow" else "allow"
        self.assertTrue(CF._replay_one(bad), name + ": an edited decision must not replay clean")

    def test_replay_smoke_pretool_allow(self):
        self._smoke("wp0-smoke-pretool-allow")
        e = load("wp0-smoke-pretool-allow")
        self.assertEqual(e["payload"]["hook_event_name"], "PreToolUse")

    def test_replay_smoke_stop_block(self):
        self._smoke("wp0-smoke-stop-block")
        e = load("wp0-smoke-stop-block")
        self.assertEqual(e["payload"]["hook_event_name"], "Stop")

    def test_replay_smoke_step_gate_allow(self):
        self._smoke("wp0-smoke-step-gate-allow")

    def test_replay_smoke_pass_gate_allow(self):
        self._smoke("wp0-smoke-pass-gate-allow")

    def test_the_four_smoke_fixtures_exist(self):
        self.assertEqual(sorted(n for n in SMOKE if os.path.exists(os.path.join(DIR, n + ".json"))), sorted(SMOKE))


if __name__ == "__main__":
    unittest.main()
