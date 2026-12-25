#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Deny texts of headless-main-gate, implement-dispatch-gate, plan-write-gate and subtask-autoclose quote the denied target and give one action.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file test_hg129_gate_texts.py
"""
import importlib.util
import os
import re
import sys
import unittest

HOOKS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HOOKS)


def _load(fname, name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HOOKS, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class GateTexts(unittest.TestCase):
    def test_headless_main_gate_quotes_target_and_agent(self):
        g = _load("headless-main-gate.py", "hmg")
        pd = "/proj"
        r = g.verdict({"tool_name": "Read", "cwd": pd, "tool_input": {"file_path": "/proj/laiath/src/lib.rs"}})
        self.assertIn("/proj/laiath/src/lib.rs", r)
        self.assertRegex(r, r"NEXT: dispatch `research`")
        r = g.verdict({"tool_name": "Bash", "cwd": pd, "tool_input": {"command": "cargo build --release"}})
        self.assertIn("cargo build --release", r)
        self.assertIn("`runner`", r)
        r = g.verdict({"tool_name": "Edit", "cwd": pd, "tool_input": {"file_path": "/proj/laiath/src/lib.rs"}})
        self.assertIn("`implement`", r)
        self.assertLess(len(r), 1300)

    def test_implement_dispatch_default_next_is_specific(self):
        s = open(os.path.join(HOOKS, "implement-dispatch-gate.py"), encoding="utf-8").read()
        m = re.search(r"_ERR_NEXT = \((.*?)\)\n", s, re.S)
        self.assertIsNotNone(m)
        self.assertIn("WP-BRIEF", m.group(1))
        self.assertNotIn("repeat the dispatch once; if the same", s)

    def test_plan_write_gate_default_next_names_pattern(self):
        s = open(os.path.join(HOOKS, "plan-write-gate.py"), encoding="utf-8").read()
        self.assertIn(".laiath/tasks/<task>/...", s)
        self.assertNotIn('nxt or "write only to a path this agent may write', s)

    def test_autoclose_messages_carry_next(self):
        # HOOK-CHANGE-TRIAGE: was assertIn on `_skip_message`/`_held_message` NEXT text; verdict: TEST-WRONG: pinned user-only text no standard
        # requires; autoclose is silent now, so the printers must be gone.
        a = _load("subtask-autoclose.py", "sac")
        self.assertFalse(hasattr(a, "_skip_message"))
        self.assertFalse(hasattr(a, "_held_message"))


if __name__ == "__main__":
    unittest.main()
