#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Workflow reachability: every workflow.md section that a rule text cites can be
reached from a session, and the digest survives the SessionStart size gates.

  B1 every `more "<heading>"` of the digest resolves through `context_load.more`
  B2 every heading cited by a rule file (`context_load.py more "<h>"` or
     `workflow.md "<h>"`) resolves through `context_load.more`
  B3 every cited heading is reachable: named in the digest, listed in a type
     slice of `.laiath/context-types.json`, or in the generated on-demand index
  B4 the real hooks, run on a fixture with 30+ active tasks, keep the digest and
     never print the "section dropped" mark in the digest block
  B5 the digest stays within its budget: <= 3200 chars, one `->` pointer per
     bullet, no soft words

Each check is a function over its input; every test pairs the live run with a
positive control (a mutated input under which the same check fails).

Run with:
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_workflow_reachability.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import glob
import json
import os
import re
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

STATE_DIR = os.path.join(REPO_ROOT, ".laiath")
sys.path.insert(0, os.path.join(STATE_DIR, "scripts"))
import context_load  # noqa: E402

if HERE not in sys.path:
    sys.path.insert(0, HERE)
import test_session_start_size as _sss  # noqa: E402  (its project-root builder snapshots the hooks)

DIGEST_BUDGET_CHARS = 3200
SOFT_WORDS = re.compile(r"\b(should|try to|consider|prefer)\b", re.IGNORECASE)
DROPPED_MARK = "[inject-workflow-context] section dropped:"
MIN_ACTIVE_TASKS = 30
ON_DEMAND_LIMIT = 200  # ON_DEMAND_NAMES_MAX of inject-workflow-context.py

# `context_load.py more "<h>"` (also as `more \"<h>\"` inside Python source)
_MORE = re.compile(r'context_load\.py`? more \\?"([^"\\\n]+)\\?"')
# `workflow.md "<h>"`, `workflow.md, section "<h>"`
_WF_CITE = re.compile(r'workflow\.md`?[,;:]? (?:(?:section|§) ?)?"([^"\n`]+)"')


def _digest_text() -> str:
    with open(os.path.join(STATE_DIR, "workflow-digest.md"), encoding="utf-8") as fh:
        return fh.read()


def _digest_headings(text: str) -> list[str]:
    return [h for h in _MORE.findall(text) if "<" not in h]  # the header line's `<heading>` is a placeholder


def _unresolved(headings) -> list[str]:
    bad = []
    for h in headings:
        try:
            context_load.more(h, state_dir=STATE_DIR)
        except KeyError:
            bad.append(h)
    return bad


def _cited_files() -> list[str]:
    files = [os.path.join(REPO_ROOT, n) for n in ("CLAUDE.md", "AGENTS.md")]
    files.append(os.path.join(REPO_ROOT, ".claude", "commands", "laiath", "rules-reminder.md"))
    for sub in ("rules/*.md", "agents/*.md", "hooks/*.py"):
        files += sorted(glob.glob(os.path.join(REPO_ROOT, ".claude", sub)))
    return [f for f in files if os.path.isfile(f)]


def _cited_headings(files) -> dict[str, list[str]]:
    """heading -> files citing it; placeholders such as `<heading>` are skipped."""
    out: dict[str, list[str]] = {}
    for f in files:
        with open(f, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        for rx in (_MORE, _WF_CITE):
            for h in rx.findall(text):
                h = h.strip()
                if h and "<" not in h:
                    out.setdefault(h, []).append(os.path.relpath(f, REPO_ROOT))
    return out


def _unreachable(headings, digest: str) -> list[str]:
    """Headings neither named in the digest, nor in a type slice, nor in the generated index."""
    in_digest = {h.lower() for h in _digest_headings(digest)}
    with open(os.path.join(STATE_DIR, "context-types.json"), encoding="utf-8") as fh:
        types = json.load(fh)["types"]
    in_slice = {s.lstrip("#").strip().lower() for spec in types.values() for s in spec.get("headings", [])}
    index = context_load.headings_brief(STATE_DIR, limit=ON_DEMAND_LIMIT).lower()
    bad = []
    for h in headings:
        k = h.lower()
        if k in in_digest or k in in_slice:
            continue
        if any(k == n.strip() for n in index.split(";")):
            continue
        bad.append(h)
    return bad


def _digest_lint(text: str) -> list[str]:
    problems = []
    if len(text) > DIGEST_BUDGET_CHARS:
        problems.append(f"over budget: {len(text)} chars")
    for line in text.splitlines():
        if line.startswith("- "):
            if line.count("->") != 1:
                problems.append(f"pointer count {line.count('->')}: {line[:60]}")
            if SOFT_WORDS.search(line):
                problems.append(f"soft word: {line[:60]}")
    return problems


class DigestPointers(unittest.TestCase):
    def test_b1_digest_headings_resolve(self):
        heads = _digest_headings(_digest_text())
        self.assertGreaterEqual(len(heads), 10)
        self.assertEqual(_unresolved(heads), [])

    def test_b1_control_renamed_heading_fails(self):
        mutated = _digest_text().replace('more "Rule 3"', 'more "Rule 3 renamed away"')
        self.assertNotEqual(mutated, _digest_text())
        self.assertEqual(_unresolved(_digest_headings(mutated)), ["Rule 3 renamed away"])


class CitedHeadings(unittest.TestCase):
    def test_b2_cited_headings_exist(self):
        cited = _cited_headings(_cited_files())
        self.assertGreaterEqual(len(cited), 5)
        bad = _unresolved(cited)
        self.assertEqual(bad, [], {h: cited[h] for h in bad})

    def test_b2_control_removed_heading_fails(self):
        with tempfile.TemporaryDirectory(dir=_scratch()) as tmp:
            f = os.path.join(tmp, "rule.md")
            with open(f, "w", encoding="utf-8") as fh:
                fh.write('rule in .laiath/workflow.md "Remote execution rule" and '
                         '`context_load.py more "Rule 2"`\n')
            cited = _cited_headings([f])
        self.assertEqual(sorted(cited), ["Remote execution rule", "Rule 2"])
        self.assertEqual(_unresolved(cited), ["Remote execution rule"])

    def test_b2_placeholder_is_not_a_citation(self):
        with tempfile.TemporaryDirectory(dir=_scratch()) as tmp:
            f = os.path.join(tmp, "rule.md")
            with open(f, "w", encoding="utf-8") as fh:
                fh.write('run `context_load.py more "<heading>"`\n')
            self.assertEqual(_cited_headings([f]), {})

    def test_b3_cited_headings_reachable(self):
        cited = _cited_headings(_cited_files())
        self.assertEqual(_unreachable(cited, _digest_text()), [])

    def test_b3_control_heading_missing_from_digest_fails(self):
        cited = ["Harness gaps and pausing"]
        self.assertEqual(_unreachable(cited, _digest_text()), [])
        stripped = _digest_text().replace('more "Harness gaps and pausing"', 'more "Rule 1"')
        self.assertEqual(_unreachable(cited, stripped), ["Harness gaps and pausing"])


class DigestBudget(unittest.TestCase):
    def test_b5_digest_lint_clean(self):
        self.assertEqual(_digest_lint(_digest_text()), [])

    def test_b5_controls(self):
        base = _digest_text()
        self.assertTrue(_digest_lint(base + "x" * DIGEST_BUDGET_CHARS))
        self.assertTrue(_digest_lint(base + "- Two pointers. -> a -> b\n"))
        self.assertTrue(_digest_lint(base + "- You should do it. -> context_load.py more \"Rule 1\"\n"))
        self.assertTrue(_digest_lint(base + "- Try to do it. -> context_load.py more \"Rule 1\"\n"))


def _scratch() -> str:
    d = os.path.join(REPO_ROOT, ".laiath", "tmp", "run")
    os.makedirs(d, exist_ok=True)
    return d


def _tree(tmp: str, digest: bool = True) -> str:
    root = _sss._tree(tmp)
    if not digest:
        os.remove(os.path.join(root, ".laiath", "workflow-digest.md"))
    return root


def _add_tasks(root: str, n: int, current_type: str | None) -> None:
    tasks = os.path.join(root, ".laiath", "tasks")
    for i in range(n):
        d = os.path.join(tasks, f"12-01-fixture-{i:02d}")
        os.makedirs(d)
        with open(os.path.join(d, "task.json"), "w", encoding="utf-8") as fh:
            json.dump({"status": "in_progress", "meta": {"task_type": "debug"}}, fh)
    if current_type:
        d = os.path.join(tasks, "12-01-fixture-00")
        with open(os.path.join(d, "task.json"), "w", encoding="utf-8") as fh:
            json.dump({"status": "in_progress", "meta": {"task_type": current_type}}, fh)
        with open(os.path.join(root, ".laiath", ".current-task"), "w", encoding="utf-8") as fh:
            fh.write(".laiath/tasks/12-01-fixture-00")


_run_hook = _sss._run_hook


def _digest_survives(out: str, digest: str) -> bool:
    first = next(l for l in digest.splitlines() if l.startswith("- "))
    return "<workflow-digest>" in out and first in out and DROPPED_MARK not in out


class DigestSurvivesTheHooks(unittest.TestCase):
    def _check(self, current_type: str | None):
        with tempfile.TemporaryDirectory(dir=_scratch()) as tmp:
            root = _tree(tmp)
            _add_tasks(root, MIN_ACTIVE_TASKS + 2, current_type)
            self.assertGreaterEqual(len(os.listdir(os.path.join(root, ".laiath", "tasks"))), MIN_ACTIVE_TASKS)
            outs = {h: _run_hook(root, h) for h in
                    ("session-start.py", "inject-workflow-context.py", "inject-workflow-digest.py")}
        for hook, out in outs.items():
            self.assertLessEqual(len(out), 8500, hook)
            self.assertLessEqual(len(out.encode("utf-8")), 9500, hook)
        self.assertTrue(_digest_survives(outs["inject-workflow-digest.py"], _digest_text()))
        self.assertNotIn(DROPPED_MARK, outs["inject-workflow-digest.py"])

    def test_b4_no_task_start(self):
        self._check(None)

    def test_b4_heavy_task_start(self):
        self._check("model-enable")

    def test_b4_lite_task_start(self):
        self._check("debug")

    def test_b4_control_missing_digest_is_detected(self):
        with tempfile.TemporaryDirectory(dir=_scratch()) as tmp:
            root = _tree(tmp, digest=False)
            _add_tasks(root, MIN_ACTIVE_TASKS, None)
            out = _run_hook(root, "inject-workflow-digest.py")
        self.assertFalse(_digest_survives(out, _digest_text()))
        self.assertIn("context_load.py more", out)  # the pointer line, not the digest

    def test_b4_control_dropped_mark_is_detected(self):
        out = "<workflow-digest>\n" + _digest_text() + DROPPED_MARK + " 9 chars\n</workflow-digest>"
        self.assertFalse(_digest_survives(out, _digest_text()))


if __name__ == "__main__":
    unittest.main()
