#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`valid_pause.hit` carries `open_work` and `user_msg` in each of the five emitting gates. The hook runs in-process
on a temp project folder with a telemetry directory; the event is read back from `events.ndjson`. Nothing is spawned
and no loop is unbounded. Positive control: `test_control_pause_without_extra` (a Pause with no extra yields an event
without the two keys, so the assertions above are not vacuous).
Run with: python3 .claude/hooks/tests/run_tests.py --file test_valid_pause_telemetry.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _valid_pause  # noqa: E402

GATES = ["stop-gate", "stop-audit-enforcer", "phase-audit-enforcer", "check-gate-enforcer", "audit-loop-enforcer"]


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_") + "_vpt", os.path.join(HOOKS_DIR, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def call(mod, name, payload):
    if name == "stop-gate":
        return mod._valid_pause_hit(payload, "main", ("user-pause",))
    return mod._valid_pause_hit(payload, "main")


def run_gate(name, pause):
    with tempfile.TemporaryDirectory(dir=os.environ.get("LAIATH_TEST_TMP") or None) as root:
        os.makedirs(os.path.join(root, ".laiath", "telemetry"))
        payload = {"session_id": "s-tel", "cwd": root}
        mod = load(name)
        with mock.patch.dict(os.environ, {"CLAUDE_PROJECT_DIR": root}), \
                mock.patch.dict(os.environ, {"LAIATH_HOOK_TEST_CHECKOUT": ""}), \
                mock.patch.object(_valid_pause, "valid_pause", lambda p, r, **k: pause):
            hit = call(mod, name, payload)
        path = os.path.join(root, ".laiath", "telemetry", "events.ndjson")
        rows = []
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                rows = [json.loads(x) for x in f if x.strip()]
        return hit, rows


class Telemetry(unittest.TestCase):
    def test_event_carries_open_work_and_user_msg(self):
        pause = _valid_pause.Pause("user-pause", (), 0, "t", {"open_work": 2, "user_msg": "0123456789abcdef"})
        for name in GATES:
            with self.subTest(gate=name):
                hit, rows = run_gate(name, pause)
                self.assertTrue(hit)
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["event_name"], "valid_pause.hit")
                self.assertEqual(rows[0]["kind"], "user-pause")
                self.assertEqual(rows[0]["open_work"], 2)
                self.assertEqual(rows[0]["user_msg"], "0123456789abcdef")

    def test_control_pause_without_extra(self):
        hit, rows = run_gate("stop-audit-enforcer", _valid_pause.Pause("user-pause", (), 0, "t"))
        self.assertTrue(hit)
        self.assertNotIn("open_work", rows[0])
        self.assertNotIn("user_msg", rows[0])


if __name__ == "__main__":
    unittest.main()
