#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""RULE CARD single source (plan 18.2): shape, enforcer tokens, generated AGENTS.md block position.

Run: python3 .claude/hooks/tests/run_tests.py --hook _rule_card.py
Stdlib only. Positive controls: a mutated card must fail each rule check.
"""
import json
import os
import re
import shutil
import sys
import tempfile
import unittest

TESTS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)
from _hookharness import HOOKS_DIR, REPO_ROOT as ROOT  # noqa: E402  (snapshot of .claude/hooks/, live repo root)

sys.path.insert(0, HOOKS_DIR)
import _rule_card as RC  # noqa: E402


def shape_problems(card):
    bad = []
    lines = card.get("lines", [])
    # HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: card grew from 22 to 30 lines with tiers; evidence: plan-lite.md R7
    if not 1 <= len(lines) <= 40:
        bad.append("line count")
    ids = [ln.get("id") for ln in lines]
    if ids != [f"RC{i}" for i in range(1, len(lines) + 1)]:
        bad.append("ids not RC1..RCn unique in order")
    for ln in lines:
        t = ln.get("text", "")
        if len(t) > 200 or "\n" in t or not t.endswith("."):
            bad.append(f"{ln.get('id')} text rule")
    return bad


def enforcer_problems(card):
    bad = []
    for ln in card.get("lines", []):
        path = os.path.join(ROOT, ln.get("enforcer", ""))
        try:
            with open(path, encoding="utf-8") as f:
                ok = ln.get("token", "\0") in f.read()
        except OSError:
            ok = False
        if not ok:
            bad.append(f"{ln.get('id')} token not in enforcer")
    return bad


TIER_VALUES = ("CRITICAL-GATE", "CRITICAL", "IMPORTANT", "NOTE", "TIP")


def _registered_stems():
    with open(os.path.join(ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
        raw = f.read()
    return set(re.findall(r"\.claude/hooks/([A-Za-z0-9_\-]+)\.py", raw))


def tier_problems(card):
    bad = []
    reg = _registered_stems()
    for ln in card.get("lines", []):
        rid = ln.get("id")
        if ln.get("tier") not in TIER_VALUES:
            bad.append(f"{rid} tier")
        enf = ln.get("enforcer", "")
        stem = os.path.splitext(os.path.basename(enf))[0]
        gate = ln.get("gate")
        if gate is not None and (gate not in reg or gate != stem):
            bad.append(f"{rid} gate not registered or not the enforcer stem")
        if (ln.get("tier") == "CRITICAL-GATE" and enf.startswith(".claude/hooks/")
                and stem in reg and not gate):
            bad.append(f"{rid} CRITICAL-GATE without gate")
    return bad


class RuleCardTest(unittest.TestCase):
    def setUp(self):
        with open(RC.PATH, encoding="utf-8") as f:
            self.card = json.load(f)

    def test_shape(self):
        self.assertEqual(shape_problems(self.card), [])

    def test_shape_positive_control(self):
        bad = json.loads(json.dumps(self.card))
        bad["lines"][0]["text"] = "no period and " + "x" * 200
        self.assertTrue(shape_problems(bad))
        bad = json.loads(json.dumps(self.card))
        bad["lines"][1]["id"] = "RC1"
        self.assertTrue(shape_problems(bad))

    def test_enforcer_token(self):
        self.assertEqual(enforcer_problems(self.card), [])

    def test_enforcer_positive_control(self):
        bad = json.loads(json.dumps(self.card))
        bad["lines"][0]["token"] = "no-such-token-☃"
        self.assertTrue(enforcer_problems(bad))
        bad = json.loads(json.dumps(self.card))
        bad["lines"][0]["enforcer"] = ".claude/hooks/no-such-file.py"
        self.assertTrue(enforcer_problems(bad))

    def test_rc13_u73(self):
        rc13 = [ln for ln in self.card["lines"] if ln.get("id") == "RC13"][0]
        self.assertEqual(rc13["enforcer"], ".claude/hooks/claim-handback-gate.py")
        self.assertIn("after your claim round has a verdict", rc13["text"])      # hand-back rule text, <= 200 chars
        self.assertIn("an early call is denied", rc13["text"])
        self.assertEqual(shape_problems(self.card), [])
        # positive control: the Stop hook is the backstop, not the named enforcer
        self.assertNotEqual(".claude/hooks/claim-author-hold.py", rc13["enforcer"])

    def test_loader(self):
        self.assertEqual(RC.line("RC1"), "RULE RC1: " + self.card["lines"][0]["text"])
        self.assertEqual(RC.line("RC99"), "")
        self.assertTrue(RC.card_text().startswith(self.card["header"]))

    def test_block_position(self):
        with open(os.path.join(ROOT, "AGENTS.md"), encoding="utf-8") as f:
            text = f.read()
        b = text.index("<!-- rule-card:begin card -->")
        h2 = text.find("\n## ")                      # AGENTS.md may have no `## ` heading: then the block only has to exist
        self.assertLess(b, h2 if h2 >= 0 else len(text))
        self.assertIn(RC.card_text(), text)
        self.assertTrue(all(len(x) < 500 for x in text.splitlines()))
        with open(os.path.join(ROOT, "CLAUDE.md"), encoding="utf-8") as f:
            claude = f.read()
        self.assertLess(claude.index("@AGENTS.md"), claude.index("\n## "))
        self.assertLess(len(claude.splitlines()), 200)

    def _line(self, rid):
        return [ln for ln in self.card["lines"] if ln.get("id") == rid][0]

    def test_tiers(self):
        self.assertEqual(tier_problems(self.card), [])

    def test_tiers_positive_control(self):
        bad = json.loads(json.dumps(self.card))
        bad["lines"][0]["tier"] = "URGENT"
        self.assertTrue(tier_problems(bad))
        bad = json.loads(json.dumps(self.card))
        bad["lines"][0]["gate"] = "no-such-registered-hook"
        self.assertTrue(tier_problems(bad))
        bad = json.loads(json.dumps(self.card))
        del bad["lines"][0]["tier"]
        self.assertTrue(tier_problems(bad))

    def test_new_gate_lines(self):
        stems = {"RC23": "subagent-live-gate", "RC24": "implement-tests-gate", "RC25": "plan-write-gate",
                 "RC26": "secret-literal-gate", "RC27": "test-suite-gate", "RC28": "kernel-validation-gate",
                 "RC29": "plan-explore-budget", "RC30": "protected-path-gate"}
        for rid, stem in stems.items():
            self.assertEqual(self._line(rid).get("gate"), stem, rid)
        with open(os.path.join(HOOKS_DIR, "plan-explore-budget.py"), encoding="utf-8") as f:
            n = re.search(r"^LIMIT = (\d+)", f.read(), re.M).group(1)
        self.assertIn(n, self._line("RC29")["text"])
        texts = [ln["text"] for ln in self.card["lines"]]
        self.assertEqual(len(texts), len(set(texts)))

    def test_tiered_render(self):
        lines = RC.card_text().split("\n")[1:]
        self.assertEqual(len(lines), len(self.card["lines"]))
        for out, ln in zip(lines, self.card["lines"]):
            # HOOK-CHANGE-TRIAGE 2026-12-09 stop-gate-tag: a card line may carry `tag` that names the mechanism instead of the enforcer stem; failure was "RC1 [stop-gate] != [option-pipeline-stop]"; verdict: TEST-WRONG; evidence: _rule_card.py _label; action: expected label is tag or stem.
            stem = ln.get("tag") or os.path.splitext(os.path.basename(ln["enforcer"]))[0]
            self.assertTrue(out.startswith(f"{ln['tier']} {ln['id']} [{ln['who']}] [{stem}] {ln['text']}"), ln["id"])
        self.assertEqual(RC.tiered_line("RC20"), "CRITICAL-GATE " + RC.line("RC20"))
        gl = RC.gate_lines("protected-path-gate")
        self.assertIn(RC.tiered_line("RC20"), gl)
        self.assertIn(RC.tiered_line("RC30"), gl)
        self.assertEqual(RC.tiered_line("RC99"), "")

    def test_tiered_line_fallback_never_empty(self):
        old = RC.PATH
        old_log = os.environ.get("LAIATH_HOOK_ERROR_LOG")
        tmp = tempfile.mkdtemp()
        os.environ["LAIATH_HOOK_ERROR_LOG"] = os.path.join(tmp, "hook-errors.jsonl")
        RC.PATH = os.path.join(tmp, "no-such-card.json")
        try:
            t = RC.tiered_line("RC1")
            self.assertTrue(t.startswith("CRITICAL-GATE RULE RC1: "))
            self.assertEqual(t, f"CRITICAL-GATE RULE RC1: {RC.FALLBACK}")
            self.assertTrue(RC.FALLBACK)
            self.assertEqual(RC.card_text(), "")
            self.assertEqual(RC.line("RC1"), "")
        finally:
            RC.PATH = old
            if old_log is None:
                os.environ.pop("LAIATH_HOOK_ERROR_LOG", None)
            else:
                os.environ["LAIATH_HOOK_ERROR_LOG"] = old_log
            shutil.rmtree(tmp, ignore_errors=True)

    def test_card_size_under_ceiling(self):
        t = RC.card_text()
        self.assertLessEqual(len(t), 8500)
        self.assertLessEqual(len(t.encode("utf-8")), 9500)

    def test_load_error_fails_open(self):
        # the load error is recorded (mode note); redirect the record to a temp log, never the live one.
        old = RC.PATH
        old_log = os.environ.get("LAIATH_HOOK_ERROR_LOG")
        tmp = tempfile.mkdtemp()
        log = os.path.join(tmp, "hook-errors.jsonl")
        os.environ["LAIATH_HOOK_ERROR_LOG"] = log
        RC.PATH = os.path.join(tmp, "no-such-card.json")
        try:
            self.assertEqual(RC.card_text(), "")
            self.assertEqual(RC.line("RC1"), "")
            with open(log, encoding="utf-8") as f:
                self.assertIn("FileNotFoundError", f.read())
        finally:
            RC.PATH = old
            if old_log is None:
                os.environ.pop("LAIATH_HOOK_ERROR_LOG", None)
            else:
                os.environ["LAIATH_HOOK_ERROR_LOG"] = old_log
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
