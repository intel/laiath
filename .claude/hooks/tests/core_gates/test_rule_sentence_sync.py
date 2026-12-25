#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
T-E rule sentence sync: one rule sentence, one wording in every copy. Generalizes
tests/test_entries_instruction_text.py:

  - RULE_SENTENCES maps an `RC<n>` id to (key phrase, copies that must carry it); each key phrase is
    whitespace-normalized and looked up in AGENTS.md, CLAUDE.md, the conduct json and the rule card json;
  - every rule card line (`_rule_card.json`) appears word for word in AGENTS.md (the injected card and the
    standing instruction file agree).

Enforce mode (ENFORCE = True): each drift is printed as a FINDING line and the test fails.
Positive control: a mutated copy of the text fails the same check.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_rule_sentence_sync.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa

# Mode switch (enforce mode; not an env toggle).
# HOOK-CHANGE-TRIAGE test_rule_sentence_sync.py ENFORCE flip verdict: TEST-WRONG
# The mode switch was left in report mode while the findings were fixed.
ENFORCE = True

# Copy name -> where it is read (CLAUDE.md and AGENTS.md live in the real checkout; the jsons in the hook snapshot).
COPIES = {
    "AGENTS.md": ("repo", "AGENTS.md"),
    "CLAUDE.md": ("repo", "CLAUDE.md"),
    "conduct": ("hooks", "_option_pipeline_conduct.json"),
    "rule-card": ("hooks", "_rule_card.json"),
}

ALL = tuple(COPIES)
# RC id -> (key phrase, copies that must carry it).
RULE_SENTENCES = {
    "RC19": ("A Stop block that says end your turn with an EMPTY reply", ("AGENTS.md", "CLAUDE.md", "rule-card")),
    "RC21": ("Every typed user prompt is captured as a row", ALL),
    "RC22": ("Every Stop and SubagentStop gate first looks for a valid pause", ALL),
    "RC3": ("Wait on background work by ending the turn", ("AGENTS.md", "rule-card")),
    # The rule card line is too short for the full agent-card sentence, so RC13 carries the short clause.
    "RC13": ("If not granted, return plain text.", ("AGENTS.md", "rule-card")),
}

# The one sentence every agent card that names SubagentHandback carries (exact text).
NOT_GRANTED_SENTENCE = "When `SubagentHandback` is not granted to you, return the full report as plain text instead."
# The new-hook checklist sentence of plan.md.
NEW_HOOK_SENTENCE = ("A WP that adds or edits a hook lists `core_gates/test_silent_pass.py`, "
                     "`option_pipeline/test_hook_message_contract.py` and the `MANIFEST`-pinned tests in `## Files`; "
                     "its ULT rows use `run_tests.py --file`, not `--hook`.")


def norm(text):
    return " ".join(text.replace('\\"', '"').split())


def read_copy(name):
    where, rel = COPIES[name]
    base = REPO_ROOT if where == "repo" else HOOKS_DIR
    with open(os.path.join(base, rel), encoding="utf-8") as fh:
        raw = fh.read()
    if rel.endswith(".json"):
        try:
            raw = json.dumps(json.loads(raw), ensure_ascii=False, indent=0)
        except ValueError:
            pass
    return norm(raw)


def sentence_findings(rule_sentences, texts):
    """`texts`: copy name -> normalized text. A finding for each required copy lacking the key phrase."""
    out = []
    for rid, (key, copies) in sorted(rule_sentences.items()):
        k = norm(key)
        for c in copies:
            if k not in texts.get(c, ""):
                out.append("%s: copy %s lacks %r" % (rid, c, key[:50]))
    return out


def card_findings(card_lines, agents_text):
    """A finding for each rule card line whose text is not word for word in AGENTS.md."""
    out = []
    for ln in card_lines:
        if norm(ln.get("text", "")) not in agents_text:
            out.append("%s: rule card text not in AGENTS.md word for word" % ln.get("id"))
    return out


def agent_cards():
    """name -> text of every .claude/agents/*.md in the checkout."""
    d = os.path.join(REPO_ROOT, ".claude", "agents")
    out = {}
    for fn in sorted(os.listdir(d)):
        if fn.endswith(".md"):
            with open(os.path.join(d, fn), encoding="utf-8") as fh:
                out[fn] = norm(fh.read())
    return out


def not_granted_findings(cards, sentence=NOT_GRANTED_SENTENCE):
    """A finding for each card that names SubagentHandback and lacks the not-granted sentence."""
    s = norm(sentence)
    return ["%s: names SubagentHandback, lacks the not-granted sentence" % n
            for n, text in sorted(cards.items()) if "SubagentHandback" in text and s not in text]


# A backticked repo path in an agent card must exist; known non-paths are listed here with the reason.
CARD_PATH_RE = re.compile(r"`((?:skills/|\.claude/skills/|docs/|\.laiath/|\.harness/)[^`\s]*)`")
CARD_PATH_PLACEHOLDER_MARKS = ("<", "*", "xxx", "{")
# (card file, path) -> reason it is not a repo path. Never list a real stale path here: fix the card.
CARD_PATH_ALLOWLIST = {
    # debug.md:310 says "there is no `.claude/skills/` entry for it": the directory is named to state its absence.
    ("debug.md", ".claude/skills/"): "prose names the absent .claude/skills/ directory on purpose",
    # The three entries below are runtime state files: each is gitignored (git check-ignore -v) and exists only in a live session.
    # claim-audit-dispatcher.md:239 names the gate kill-switch file.
    ("claim-audit-dispatcher.md", ".laiath/.claim-gates-off"): "runtime state file, gitignored, exists only in a live session",
    # research.md:92 names the telemetry event log.
    ("research.md", ".laiath/telemetry/events.ndjson"): "runtime state file, gitignored, exists only in a live session",
    # HOOK-CHANGE-TRIAGE 2026-12-22 task-isolation: the task-done-audit card now says `task.py current` instead of naming .laiath/.current-task; failure was "stale allowlist entry task-done-audit.md .laiath/.current-task"; verdict: TEST-WRONG; evidence: .claude/agents/task-done-audit.md (session pointer line); action: allowlist entry removed.
}


def card_path_findings(cards, exists=None, allowlist=None):
    """A finding for each backticked repo path in a card text that does not exist (placeholders and allowlisted skipped)."""
    exists = exists or (lambda p: os.path.exists(os.path.join(REPO_ROOT, p)))
    allowlist = CARD_PATH_ALLOWLIST if allowlist is None else allowlist
    out = []
    for name, text in sorted(cards.items()):
        for m in CARD_PATH_RE.finditer(text):
            p = m.group(1).rstrip(".,;:)")
            if any(mark in p for mark in CARD_PATH_PLACEHOLDER_MARKS) or (name, p) in allowlist:
                continue
            if not exists(p):
                out.append("%s: names missing path %s" % (name, p))
    return out


class RuleSentenceSync(unittest.TestCase):
    # HOOK-CHANGE-TRIAGE hook-message-contract: the rule card sentences are one wording in AGENTS.md, CLAUDE.md, conduct json and card json; new sync check;
    # failure was "a rule sentence reworded in one copy only"; verdict: HOOK-WRONG;
    # evidence: the AGENTS.md rule card block is the standing copy and the injected card json must match it word for word, so a drifted json copy is the defect; action: test added, copies synced.
    def test_rule_sentences_present_in_every_copy(self):
        texts = {c: read_copy(c) for c in COPIES}
        findings = sentence_findings(RULE_SENTENCES, texts)
        with open(os.path.join(HOOKS_DIR, "_rule_card.json"), encoding="utf-8") as fh:
            lines = json.load(fh)["lines"]
        self.assertGreaterEqual(len(lines), 10, "rule card not read")
        findings += card_findings(lines, texts["AGENTS.md"])
        for f in findings:
            print("FINDING [T-E rule sentence sync] " + f)
        if ENFORCE:
            self.assertEqual(findings, [], "rule sentence drift: %s" % findings)

    # HOOK-CHANGE-TRIAGE hook-message-contract: a reworded RC21 copy and a card line absent from AGENTS.md must each give exactly one finding;
    # failure was "the sync detectors miss a mutated copy"; verdict: TEST-WRONG;
    # evidence: sentence_findings and card_findings above are the detectors these lines drive, and the mutated copy is built inside the test; action: control added, no hook edited.
    def test_positive_control_mutated_copy_is_a_finding(self):
        texts = {c: read_copy(c) for c in COPIES}
        self.assertEqual(sentence_findings({"RC21": RULE_SENTENCES["RC21"]}, texts), [])
        mutated = dict(texts)
        mutated["CLAUDE.md"] = texts["CLAUDE.md"].replace("Every typed user prompt is captured as a row",
                                                          "Each typed prompt is a row")
        # HOOK-CHANGE-TRIAGE hook-message-contract: the reworded CLAUDE.md copy must yield one finding naming CLAUDE.md, and a made-up card line one card finding;
        # failure was "sentence_findings returns no finding for a mutated copy"; verdict: TEST-WRONG;
        # evidence: sentence_findings above formats each finding as "<rid>: copy <name> lacks ...", and card_findings reports a line missing from AGENTS.md; action: controls added, no hook edited.
        got = sentence_findings({"RC21": RULE_SENTENCES["RC21"]}, mutated)
        self.assertEqual(len(got), 1, got)
        self.assertIn("CLAUDE.md", got[0])
        bad = card_findings([{"id": "RC99", "text": "a sentence that is nowhere in the file"}], texts["AGENTS.md"])
        self.assertEqual(len(bad), 1)

    # HOOK-CHANGE-TRIAGE 2026-11-28: agent cards and the AGENTS.md hand-back rule gain the not-granted sentence and the plan card gains the new-hook checklist;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: not_granted_findings above is the detector and the plan card sentence is checked by NEW_HOOK_SENTENCE; action: test added.
    def test_not_granted_sentence_in_every_handback_card_and_plan_checklist(self):
        cards = agent_cards()
        self.assertGreaterEqual(sum(1 for x in cards.values() if "SubagentHandback" in x), 11, "agent cards not read")
        findings = not_granted_findings(cards)
        if NEW_HOOK_SENTENCE not in cards["plan.md"]:
            findings.append("plan.md: lacks the new-hook checklist sentence")
        for f in findings:
            print("FINDING [T-E not-granted sentence] " + f)
        self.assertEqual(findings, [], "sentence drift: %s" % findings)

    # HOOK-CHANGE-TRIAGE 2026-11-28: same file as above, positive control for the card scan;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: not_granted_findings above is the detector this control drives; the synthetic cards are built inside the test; action: control added.
    def test_positive_control_card_without_sentence_is_flagged(self):
        good = "Call `SubagentHandback` once, last. " + NOT_GRANTED_SENTENCE
        bad = "Call `SubagentHandback` once, last."
        self.assertEqual(not_granted_findings({"a.md": good}), [])
        got = not_granted_findings({"a.md": good, "b.md": bad, "c.md": "no handback here"})
        self.assertEqual(len(got), 1, got)
        self.assertTrue(got[0].startswith("b.md"))

    # HOOK-CHANGE-TRIAGE 2026-11-29: new scan that every backticked repo path in .claude/agents/*.md exists;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: card_path_findings above is the detector; action: test added, no card edited.
    def test_agent_card_repo_paths_exist(self):
        cards = agent_cards()
        self.assertGreaterEqual(len(cards), 11, "agent cards not read")
        self.assertIn("skills/debug/debug_decision_tree/SKILL.md", cards["debug.md"], "debug card path line gone")
        findings = card_path_findings(cards)
        for f in findings:
            print("FINDING [T-E card path] " + f)
        self.assertEqual(findings, [], "agent card names a missing path: %s" % findings)
        # An allowlist entry must still name text that is in its card, else it is stale.
        for (name, path) in CARD_PATH_ALLOWLIST:
            self.assertIn("`%s`" % path, cards[name], "stale allowlist entry %s %s" % (name, path))

    # HOOK-CHANGE-TRIAGE 2026-11-29: same file as above, positive control for the card path scan;
    # failure was "none (new coverage)"; verdict: ADDED;
    # evidence: card_path_findings above is the detector; the synthetic card texts are built inside the test; action: control added.
    def test_positive_control_card_with_missing_path_is_flagged(self):
        real = "Read `skills/debug/debug_decision_tree/SKILL.md` first."
        stale = "Read `skills/debug/no_such_skill_dir/SKILL.md` first."
        self.assertEqual(card_path_findings({"a.md": real}), [])
        got = card_path_findings({"a.md": real, "b.md": stale})
        self.assertEqual(len(got), 1, got)
        self.assertTrue(got[0].startswith("b.md"))
        self.assertIn("no_such_skill_dir", got[0])
        # placeholders and an allowlisted (card, path) pair are skipped; the same path in another card is not
        placeholders = "`docs/xxx.md` `skills/<name>/SKILL.md` `.laiath/tasks/*/wp/*.md` `docs/models/{a,b}.md`"
        self.assertEqual(card_path_findings({"c.md": placeholders}), [])
        listed = "`.claude/skills/`"
        self.assertEqual(card_path_findings({"debug.md": listed}), [])
        self.assertEqual(len(card_path_findings({"other.md": listed})), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
