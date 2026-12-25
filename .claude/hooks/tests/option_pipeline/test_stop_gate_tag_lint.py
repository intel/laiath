#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Lint of the `stop-gate` tag : one tag for the Stop criteria / no-pause rule, and `option-pipeline`
only for the decision/question mechanism. Reads the RULE CARD block of AGENTS.md and `.claude/hooks/_rule_card.json`.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_stop_gate_tag_lint.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import unittest

import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from _hookharness import HOOKS_DIR, REPO_ROOT as ROOT  # noqa: E402  (snapshot of .claude/hooks/, live repo root)
LINE = re.compile(r"^(?:[A-Z-]+ )?(RC\d+) \[([^\]]*)\] \[([^\]]*)\] ")
# RC7 is a decision-recording rule enforced by the Stop hook (check S3b), so its tag is stop-gate by design.
DECISION_IDS = ("RC4", "RC5", "RC6", "RC8")


def card_lines():
    with open(os.path.join(ROOT, "AGENTS.md"), encoding="utf-8") as fh:
        text = fh.read()
    block = re.search(r"<!-- rule-card:begin card -->\n```text\n(.*?)```", text, re.S).group(1)
    out = {}
    for ln in block.splitlines():
        m = LINE.match(ln)
        if m:
            out[m.group(1)] = (m.group(3), ln)
    return out


class StopGateTagLint(unittest.TestCase):
    def test_stop_gate_lines_carry_no_option_pipeline_tag(self):
        lines = card_lines()
        stop = {k: v for k, v in lines.items() if v[0] == "stop-gate"}
        self.assertTrue({"RC1", "RC2", "RC7", "RC17", "RC22"} <= set(stop), sorted(stop))
        for rid, (tag, ln) in stop.items():
            self.assertNotIn("option-pipeline", tag, ln)
        for rid, (tag, ln) in lines.items():
            self.assertNotEqual(tag, "option-pipeline-stop", ln)       # the old id is gone from the card

    def test_decision_lines_carry_no_stop_gate_tag(self):
        lines = card_lines()
        for rid in DECISION_IDS:
            tag, ln = lines[rid]
            self.assertNotIn("stop-gate", tag, ln)
            self.assertTrue(tag.startswith("option-pipeline") or tag == "decide", ln)

    def test_card_json_tags_match_agents_md(self):
        with open(os.path.join(HOOKS_DIR, "_rule_card.json"), encoding="utf-8") as fh:
            card = json.load(fh)
        lines = card_lines()
        for ln in card["lines"]:
            if ln.get("tag") == "stop-gate" or ln["id"] in DECISION_IDS:
                self.assertEqual(lines[ln["id"]][0], ln.get("tag") or os.path.splitext(os.path.basename(ln["enforcer"]))[0], ln["id"])

    def test_stop_hook_id_and_replay_reads_both_ids(self):
        spec = importlib.util.spec_from_file_location("gate_replay_lint", os.path.join(ROOT, ".laiath", "scripts", "gate_replay.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for head in ("stop-gate", "option-pipeline-stop"):
            att = {"blockingError": {"blockingError": head + ": blocked (Stop check S8) - x", "command": "python x/option-pipeline-stop.py"}}
            self.assertEqual(mod.gate_of(att), "S8", head)
        att = {"blockingError": {"blockingError": "stop-gate: something else", "command": "python x/option-pipeline-stop.py"}}
        self.assertEqual(mod.gate_of(att), "stop-gate")

    def test_settings_registers_stop_gate_file_and_old_file_is_gone(self):
        # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename ... verdict: ADDED; a missed settings path silently turns the Stop gate off (B3).
        with open(os.path.join(ROOT, ".claude", "settings.json"), encoding="utf-8") as fh:
            text = fh.read()
        self.assertEqual(text.count("hooks/stop-gate.py"), 2, "stop-gate.py must be registered for Stop and SubagentStop")
        self.assertNotIn("option-pipeline-stop.py", text)
        self.assertTrue(os.path.isfile(os.path.join(HOOKS_DIR, "stop-gate.py")))
        self.assertFalse(os.path.exists(os.path.join(HOOKS_DIR, "option-pipeline-stop.py")))


if __name__ == "__main__":
    unittest.main()
