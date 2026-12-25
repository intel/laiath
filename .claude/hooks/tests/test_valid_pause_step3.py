#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The five SubagentStop gates call `_valid_pause` through `_valid_pause_hit`.
Hit = True plus a `valid_pause.hit` event; miss, a kind outside `kinds`, or an exception = False (old check runs).
Positive control: the same pause with a kind outside the gate's `kinds` returns False.
Run with: python3 .claude/hooks/tests/run_tests.py --file test_valid_pause_step3.py
"""
from __future__ import annotations

import importlib.util
import os
import sys
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from _hookharness import HOOKS_DIR  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _valid_pause  # noqa: E402

LIVE = ("live-agent", "live-shell", "wait-line")
# (hook file, role, kinds the gate honours)
GATES = [
    ("ralph-loop", "subagent", None),
    ("audit-loop-enforcer", "subagent", None),
    ("implement-tests-gate", "subagent", LIVE),
    ("debug-capture-gate", "subagent", LIVE),
    ("claim-author-register-gate", "author", LIVE),
]


def load(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_") + "_vp3", os.path.join(HOOKS_DIR, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pause(kind):
    return _valid_pause.Pause(kind, ("a1",), 0, "t")


class Step3(unittest.TestCase):
    def test_hit_emits_event_and_miss_falls_through(self):
        for name, role, kinds in GATES:
            with self.subTest(gate=name):
                mod = load(name)
                payload = {"session_id": "s1", "cwd": "/tmp"}
                events = []
                with mock.patch("_hook_errors.append_event", lambda root, ev: events.append(ev)):
                    with mock.patch.object(_valid_pause, "valid_pause", lambda p, r, **k: pause("live-agent")):
                        self.assertTrue(mod._valid_pause_hit(payload, role, *([kinds] if kinds else [])))
                    self.assertEqual([(e["event_name"], e["hook"], e["role"], e["kind"]) for e in events],
                                     [("valid_pause.hit", name, role, "live-agent")])
                    with mock.patch.object(_valid_pause, "valid_pause", lambda p, r, **k: None):
                        self.assertFalse(mod._valid_pause_hit(payload, role, *([kinds] if kinds else [])))

    def test_kind_outside_honoured_set_does_not_release(self):
        for name, role, kinds in GATES:
            if kinds is None:
                continue
            with self.subTest(gate=name):
                mod = load(name)
                with mock.patch("_hook_errors.append_event", lambda root, ev: None):
                    with mock.patch.object(_valid_pause, "valid_pause", lambda p, r, **k: pause("handback-delivered")):
                        self.assertFalse(mod._valid_pause_hit({"session_id": "s1"}, role, kinds))  # positive control
                    with mock.patch.object(_valid_pause, "valid_pause", lambda p, r, **k: pause("wait-line")):
                        self.assertTrue(mod._valid_pause_hit({"session_id": "s1"}, role, kinds))

    def test_exception_falls_through(self):
        def boom(*a, **k):
            raise RuntimeError("boom")
        for name, role, kinds in GATES:
            with self.subTest(gate=name):
                mod = load(name)
                with mock.patch.object(_valid_pause, "valid_pause", boom):
                    self.assertFalse(mod._valid_pause_hit({"session_id": "s1"}, role, *([kinds] if kinds else [])))

    def test_call_sites_pass_live_only_kinds(self):
        """The release at every call site is limited to live-only kinds: a handback-delivered pause must not release the
        verdict / correctness checks (the round-1 bug: ralph-loop and audit-loop-enforcer had no kinds limit)."""
        import re
        for name, role, _k in GATES:
            with self.subTest(gate=name):
                src = open(os.path.join(HOOKS_DIR, name + ".py"), encoding="utf-8").read()
                calls = re.findall(r"_valid_pause_hit\((\w+), \"%s\"(.*?)\)\s*:" % role, src)
                self.assertTrue(calls, "no call site")
                for _p, rest in calls:
                    self.assertIn('("live-agent", "live-shell", "wait-line")', rest)


if __name__ == "__main__":
    unittest.main()
