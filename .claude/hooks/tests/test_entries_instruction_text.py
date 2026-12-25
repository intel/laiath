#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""RC21/RC22 text lint. The same sentences sit in the conduct json, CLAUDE.md and AGENTS.md; the hook texts
carry an error line, an action line and the rule id. Positive control: a mutated sentence or text fails the check."""
from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

REPO = REPO_ROOT  # real checkout: the hook snapshot HOOKS_DIR holds no CLAUDE.md / AGENTS.md
RC21_KEY = "Every typed user prompt is captured as a row"
RC22_KEY = "Every Stop and SubagentStop gate first looks for a valid pause"


def _read(rel):
    with open(os.path.join(REPO, rel), encoding="utf-8") as fh:
        return fh.read()


def sentence(text, key):
    """The rule sentence that starts at `key` (up to the line end), whitespace-normalised."""
    i = text.index(key)
    j = text.find("\n", i)
    return " ".join(text[i: j if j >= 0 else len(text)].split()).rstrip('",')


def conduct_texts():
    with open(os.path.join(HOOKS_DIR, "_option_pipeline_conduct.json"), encoding="utf-8") as fh:
        d = json.load(fh)
    return d, "\n".join(d["full"]), "\n".join(d["short"]), "\n".join(d["harness_rules"])


def hook_text_problems(text, rule_id):
    """Empty list when `text` has a verdict line, a NEXT: line and the rule id."""
    # HOOK-CHANGE-TRIAGE test_entries_instruction_text.py hook_text_problems shape verdict: HOOK-WRONG
    # The deny text failed the hook message contract (M1 verdict line, one NEXT: line); the helper now checks that shape.
    out = []
    if not text.startswith("blocked ("):
        out.append("no error line")
    if not any(ln.startswith("NEXT:") for ln in text.split("\n")):
        out.append("no action")
    if "Rule " + rule_id not in text:
        out.append("no rule id")
    return out


class InstructionText(unittest.TestCase):
    def test_conduct_carries_rc21_and_rc22(self):
        d, full, short, rules = conduct_texts()
        self.assertGreaterEqual(d["conduct_version"], 27)
        for name, t in (("full", full), ("short", short)):
            self.assertIn(RC21_KEY, t, name)
        self.assertIn(RC22_KEY, rules)
        self.assertIn("entries.py triage <pid> --entry I<n>", full)
        self.assertIn("start the next open entry with a tool call", rules)

    def test_same_sentence_in_claude_md_agents_md_and_conduct(self):
        _, full, _, rules = conduct_texts()
        s21 = sentence(full, RC21_KEY)
        s22 = sentence(rules, RC22_KEY)
        body = " ".join(_read("CLAUDE.md").split())
        self.assertIn(s21, body, "CLAUDE.md lacks the RC21 sentence")
        self.assertIn(s22, body, "CLAUDE.md lacks the RC22 sentence")
        # AGENTS.md carries the 200-char rule-card lines: same opening clause, not the full sentence
        agents = " ".join(_read("AGENTS.md").split())
        self.assertIn(RC21_KEY, agents, "AGENTS.md lacks the RC21 card line")
        self.assertIn(RC22_KEY, agents, "AGENTS.md lacks the RC22 card line")

    def test_rc22_deny_text_has_error_action_rule(self):
        spec = importlib.util.spec_from_file_location("vp_entries", os.path.join(HOOKS_DIR, "_valid_pause.py"))
        if HOOKS_DIR not in sys.path:
            sys.path.insert(0, HOOKS_DIR)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        for role in ("main", "main-headless", "sub"):
            t = m.no_pause_text(role, {"entries": ["I3 P0"]})
            self.assertEqual(hook_text_problems(t, "RC22"), [], t)
        self.assertIn("I3 P0", m.no_pause_text("main", {"entries": ["I3 P0"]}))

    def test_positive_control_mutated_text_fails(self):
        # HOOK-CHANGE-TRIAGE test_entries_instruction_text.py positive-control samples verdict: HOOK-WRONG
        # The samples follow the new deny text shape (verdict line, one NEXT: line, rule id); each mutation still fails.
        self.assertEqual(hook_text_problems("blocked (k) — x.\nNEXT: y.\nRule RC22.", "RC22"), [])
        self.assertTrue(hook_text_problems("blocked (k) — x.\nRule RC22.", "RC22"))
        self.assertTrue(hook_text_problems("x.\nNEXT: y.\nRule RC22.", "RC22"))
        self.assertTrue(hook_text_problems("blocked (k) — x.\nNEXT: y.", "RC22"))
        _, full, _, _ = conduct_texts()
        self.assertNotIn(sentence(full, RC21_KEY).replace("triage", "triag"), " ".join(_read("CLAUDE.md").split()))

    def test_session_start_prints_entries_status_only_with_entries(self):
        import subprocess
        import tempfile
        spec = importlib.util.spec_from_file_location("ss_entries", os.path.join(HOOKS_DIR, "session-start.py"))
        ss = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ss)
        ss.__file__ = os.path.join(REPO, "a", "b", "session-start.py")  # _entries_status reads parents[2] = repo root; the snapshot has no .laiath/scripts
        script = os.path.join(REPO, ".laiath", "scripts", "entries.py")
        with tempfile.TemporaryDirectory() as td:
            state = os.path.join(td, ".laiath")
            task = os.path.join(state, "tasks", "t1")
            os.makedirs(task)
            with open(os.path.join(state, ".current-task"), "w", encoding="utf-8") as fh:
                fh.write("t1")
            from pathlib import Path
            # no entries.jsonl: silent
            self.assertEqual(ss._entries_status(Path(state)), "")
            r = subprocess.run([sys.executable, script, "--task", task, "add", "--text", "open item", "--prio", "P1"],
                               capture_output=True, text=True, timeout=30)
            self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
            out = ss._entries_status(Path(state))
            self.assertIn("entries: holding", out)


if __name__ == "__main__":
    unittest.main()
