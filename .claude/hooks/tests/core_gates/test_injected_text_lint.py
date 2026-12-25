#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Injected-text lint: the text the main injectors hand to a model (the subagent prompt builders and the
SessionStart workflow slice) neither describes the removed `.current-task` file as a live pointer nor
tells the agent to stop reading or loading docs.

Positive control: the same scan flags a mutated sample that holds a restrictive phrase.

Run with: python3 .claude/hooks/tests/run_tests.py --file core_gates/test_injected_text_lint.py
"""
from __future__ import annotations

import importlib.util
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

RESTRICTIVE = re.compile(
    r"never (read|load) any other|do not read other|do not load other|only (read|load) (the|these) "
    r"|loads? only `?\.harness/INDEX-kernel",
    re.I,
)
# a legacy mention is allowed only when it says "legacy" within the same line
LIVE_POINTER = re.compile(r"\.current-task")


def violations(text: str) -> list[str]:
    out = []
    for ln in text.splitlines():
        if RESTRICTIVE.search(ln):
            out.append(f"restrictive: {ln.strip()[:120]}")
        if LIVE_POINTER.search(ln) and "legacy" not in ln.lower():
            out.append(f"live .current-task: {ln.strip()[:120]}")
    return out


def _load_injector():
    path = os.path.join(HOOKS_DIR, "inject-subagent-context.py")
    if HOOKS_DIR not in sys.path:
        sys.path.insert(0, HOOKS_DIR)
    spec = importlib.util.spec_from_file_location("inject_subagent_context_lint", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class InjectedTextLint(unittest.TestCase):
    def test_subagent_prompt_blocks(self):
        mod = _load_injector()
        ctx = "## Context\nsample spec body\n"
        for name in ("build_implement_prompt", "build_kernel_prompt", "build_check_prompt",
                     "build_debug_prompt", "build_research_prompt", "build_red_team_prompt"):
            text = getattr(mod, name)("do the task", ctx)
            self.assertEqual(violations(text), [], name)

    def test_session_start_slice(self):
        sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
        from context_load import render
        text = render("startup", os.path.join(REPO_ROOT, ".laiath"))
        self.assertEqual(violations(text), [])

    def test_positive_control(self):
        mutated = "Context ready.\nNever read any other instruction files.\nPointer: .laiath/.current-task\n"
        self.assertEqual(len(violations(mutated)), 2)


if __name__ == "__main__":
    unittest.main()
