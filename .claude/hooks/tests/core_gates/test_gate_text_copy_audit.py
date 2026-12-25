#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Gate-text copy audit (P8a, phase A): for every registered gate deny/block text (the `DENY_TEXT_SOURCES` of
`test_message_audit.py`, no second registry) report how much of its body is an exact copy of what the agent already
sees (CLAUDE.md, AGENTS.md, the rule card, the conduct text, `.laiath/workflow.md`).

Classes per clause: exact > partial > reworded > absent. Text class = worst clause; gate class = worst text.
A gate is a copy when its class is exact or partial. A non-copy gate must sit on the shrink-only allowlist
`gate_text_copy_allowlist.json`; a listed gate that became a copy, vanished or changed class fails the test.

Run:  python3 -I .claude/hooks/tests/core_gates/test_gate_text_copy_audit.py [--print-allowlist]
"""
from __future__ import annotations

import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
for _p in (HERE, TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)

import test_message_audit as TMA  # noqa: E402
import _hook_errors as _HE  # noqa: E402

REPO = REPO_ROOT
ALLOWLIST = os.path.join(HERE, "gate_text_copy_allowlist.json")
SCHEMA = "gate-text-copy-allowlist/v1"

PARTIAL_RUN = 8
REWORD_SHARE = 0.5
RANK = {"absent": 0, "reworded": 1, "partial": 2, "exact": 3}
COPY = ("exact", "partial")

PLATFORM_LINE = ("PLATFORM-LIMIT systemMessage/deny-reason: needs investigation (repo states only 10,000 chars per hook "
                 "output: docs/standards/context-injection-size-standard.md)")

_LABEL_GATE = {
    "claim_schema.deny_text": "claim-gates",
    "_claim_author.block_text": "claim-author",
    "_hook_errors closed mode": "_hook_errors",
    "bash-background-guard.build_deny_text": "bash-background-guard",
    "_valid_pause.no_pause_text": "_valid_pause",
    "subagent-live-gate._text": "subagent-live-gate",
}


def _gate_of(label, rid):
    if label in _LABEL_GATE:
        return _LABEL_GATE[label]
    return str(rid).split(".")[0].split(" ")[0]


def norm(s):
    s = s.lower().replace("`", "").replace("*", "")
    return " ".join(s.split())


def _strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def _read(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def corpus_lines():
    lines = []
    for rel in ("CLAUDE.md", "AGENTS.md", ".laiath/workflow.md"):
        lines.extend(_read(os.path.join(REPO, rel)).split("\n"))
    card = json.loads(_read(os.path.join(HOOKS_DIR, "_rule_card.json")))
    lines.extend(ln.get("text", "") for ln in card.get("lines", []) if isinstance(ln, dict))
    conduct = json.loads(_read(os.path.join(HOOKS_DIR, "_option_pipeline_conduct.json")))
    for s in _strings(conduct):
        lines.extend(s.split("\n"))
    return [n for n in (norm(x) for x in lines) if n]


class Corpus:
    def __init__(self, lines):
        self.text = "\n".join(lines)
        self.word_sets = [set(ln.split()) for ln in lines]
        self.grams = set()
        for ln in lines:
            w = ln.split()
            for i in range(len(w) - PARTIAL_RUN + 1):
                self.grams.add(tuple(w[i:i + PARTIAL_RUN]))


def _card_texts():
    card = json.loads(_read(os.path.join(HOOKS_DIR, "_rule_card.json")))
    return {ln.get("id"): ln.get("text", "") for ln in card.get("lines", []) if isinstance(ln, dict)}


def _sentences(ln):
    for sent in re.split(r"\.\s+", ln):
        n = norm(sent)
        if n:
            yield n


def clauses(text):
    """Clauses of a deny text. Line 1 contributes its rule-card tier sentence only (`<TIER> RULE RCn: ` removed, the head and the
    detected value skipped); a `RULE: RC.., RC..` line contributes the card text of each id (an unknown id is `unresolved rule id RCn`,
    class absent); NEXT/STOP/DETAIL bodies and other lines contribute their sentences."""
    out = []
    card = None
    for i, ln in enumerate(text.split("\n")):
        if i == 0:
            m = re.search(r"\u2014 (.*)$", ln)
            ts = _HE.tier_sentence(m.group(1)) if m else ""
            ts = re.sub(r"^\S+ RULE RC\d+: ", "", ts)
            out.extend(_sentences(ts) if ts else [])
            continue
        if ln.startswith("RULE:"):
            card = card if card is not None else _card_texts()
            for rid in re.findall(r"RC\d+", ln):
                if rid in card:
                    out.extend(_sentences(card[rid]))
                else:
                    out.append(UNRESOLVED_PREFIX + rid.lower())
            continue
        ln = re.sub(r"^(NEXT|STOP|DETAIL):\s*", "", ln)
        out.extend(_sentences(ln))
    return out


UNRESOLVED_PREFIX = "unresolved rule id "


def classify_clause(clause, corpus):
    if clause.startswith(UNRESOLVED_PREFIX):  # marker `clauses()` emits for a RULE id the card lacks: never a copy
        return "absent"
    if clause in corpus.text:
        return "exact"
    w = clause.split()
    for i in range(len(w) - PARTIAL_RUN + 1):
        if tuple(w[i:i + PARTIAL_RUN]) in corpus.grams:
            return "partial"
    big = {x for x in w if len(re.sub(r"[^a-z]", "", x)) >= 4}
    if big:
        for ws in corpus.word_sets:
            if len(big & ws) / len(big) >= REWORD_SHARE:
                return "reworded"
    return "absent"


def classify_text(text, corpus):
    cl = clauses(text)
    if not cl:
        return "absent"
    return min((classify_clause(c, corpus) for c in cl), key=RANK.get)


def collect(sources=None):
    """-> (rows [(gate, text)], failures)"""
    rows, fails = [], []
    for label, fn in (sources or TMA.DENY_TEXT_SOURCES):
        try:
            got = fn()
        except Exception as e:
            fails.append("SOURCE-FAILED %s: %s: %s" % (label, type(e).__name__, str(e)[:80]))
            continue
        for rid, _field, text in got:
            rows.append((_gate_of(label, rid), text))
    return rows, fails


def gate_classes(rows, corpus):
    classes, counts = {}, {}
    for gate, text in rows:
        c = classify_text(text, corpus)
        counts[gate] = counts.get(gate, 0) + 1
        if gate not in classes or RANK[c] < RANK[classes[gate]]:
            classes[gate] = c
    return classes, counts


def check_allowlist(classes, allow):
    """classes: gate -> class; allow: gate -> class. Returns failure strings."""
    out = []
    for g in sorted(classes):
        if classes[g] not in COPY and g not in allow:
            out.append("NEW-NONCOPY %s %s" % (g, classes[g]))
    for g in sorted(allow):
        if g not in classes:
            out.append("UNKNOWN-ALLOW %s" % g)
        elif classes[g] in COPY:
            out.append("STALE-ALLOW %s now %s" % (g, classes[g]))
        elif classes[g] != allow[g]:
            out.append("CLASS-DRIFT %s listed %s now %s" % (g, allow[g], classes[g]))
    return out


def find_unread(settings_text, covered):
    names = set(re.findall(r"\.claude/hooks/([\w.-]+)\.py", settings_text))
    return sorted(n for n in names if n not in covered)


def load_allow():
    data = json.loads(_read(ALLOWLIST))
    return {r["gate"]: r["class"] for r in data.get("gates", [])}


def clause_hist(rows, corpus):
    """gate -> {class: clause count}; shows progress the worst-clause gate class hides (report only)."""
    hist = {}
    for gate, text in rows:
        h = hist.setdefault(gate, {k: 0 for k in RANK})
        for c in clauses(text):
            h[classify_clause(c, corpus)] += 1
    return hist


def report(classes, counts, unread, hist=None):
    lines = ["GATE %s %s texts=%d" % (g, classes[g], counts[g]) for g in sorted(classes)]
    for g in sorted(hist or {}):
        lines.append("CLAUSES %s %s" % (g, " ".join("%s=%d" % (k, hist[g][k]) for k in ("exact", "partial", "reworded", "absent"))))
    lines += ["UNREAD-GATE %s" % n for n in unread]
    lines.append(PLATFORM_LINE)
    return lines


LAST_HIST = {}


def run_audit():
    rows, fails = collect()
    corpus = Corpus(corpus_lines())
    classes, counts = gate_classes(rows, corpus)
    global LAST_HIST
    LAST_HIST = clause_hist(rows, corpus)
    unread = find_unread(_read(os.path.join(REPO, ".claude", "settings.json")), set(classes))
    return classes, counts, unread, fails


def print_allowlist():
    classes, _c, _u, fails = run_audit()
    if fails:
        sys.stderr.write("\n".join(fails) + "\n")
        return 1
    gates = [{"gate": g, "class": c, "reason": "phase C: %s" % c}
             for g, c in sorted(classes.items()) if c not in COPY]
    print(json.dumps({"schema": SCHEMA, "gates": gates}, indent=2))
    return 0


_CORP = Corpus([norm("Never retry a denied call unchanged; apply its next line once, else report it blocked to the "
                     "main agent with the raw log path attached.")])
_COPYTEXT = "x: denied (k) - v\nNEXT: Never retry a denied call unchanged; apply its next line once, else report it blocked to the main agent with the raw log path attached."


class GateTextCopyAudit(unittest.TestCase):
    def test_audit_matches_allowlist(self):
        classes, counts, unread, fails = run_audit()
        for ln in report(classes, counts, unread, LAST_HIST):
            print(ln)
        self.assertEqual(fails, [], "sources failed: %s" % fails)
        self.assertGreaterEqual(len(classes), 8, "too few gates audited")
        bad = check_allowlist(classes, load_allow())
        self.assertEqual(bad, [], "allowlist mismatch: %s" % bad)

    def test_report_has_platform_limit_line(self):
        classes, counts, unread, _ = run_audit()
        lines = report(classes, counts, unread)
        self.assertIn(PLATFORM_LINE, lines)
        self.assertIn("needs investigation", PLATFORM_LINE)
        self.assertTrue(any(ln.startswith("GATE ") for ln in lines))

    def test_unread_gates_listed(self):
        fake = '{"args": ["${CLAUDE_PROJECT_DIR}/.claude/hooks/ghost-gate.py", "${CLAUDE_PROJECT_DIR}/.claude/hooks/known-gate.py"]}'
        self.assertEqual(find_unread(fake, {"known-gate"}), ["ghost-gate"])
        self.assertEqual(find_unread(fake, {"known-gate", "ghost-gate"}), [])

    def test_class_controls(self):
        self.assertEqual(classify_text(_COPYTEXT, _CORP), "exact")
        extra = _COPYTEXT + ". Also frobnicate the quux sprocket zebra widget gizmo"
        self.assertIn(classify_text(extra, _CORP), ("absent", "reworded", "partial"))
        self.assertNotEqual(classify_text(extra, _CORP), "exact")
        reword = ("x: denied (k) - v\nNEXT: Retry nothing denied; report blocked calls to main with the raw "
                  "log path, applying the next line once")
        self.assertEqual(classify_text(reword, _CORP), "reworded")
        self.assertEqual(classify_text("x: denied (k) - v\nNEXT: qzx wvu plm kjh", _CORP), "absent")
        self.assertEqual(classify_text("x: denied (k) - v", _CORP), "absent")

    def test_partial_class_control(self):
        t = "x: denied (k) - v\nNEXT: Never retry a denied call unchanged; apply its next line once, else zzz yyy"
        self.assertEqual(classify_text(t, _CORP), "partial")

    def test_allowlist_failure_controls(self):
        self.assertEqual(check_allowlist({"a": "absent"}, {"a": "absent"}), [])
        self.assertTrue(check_allowlist({"a": "absent"}, {})[0].startswith("NEW-NONCOPY"))
        self.assertTrue(check_allowlist({"a": "exact"}, {"a": "absent"})[0].startswith("STALE-ALLOW"))
        self.assertTrue(check_allowlist({}, {"a": "absent"})[0].startswith("UNKNOWN-ALLOW"))
        self.assertTrue(check_allowlist({"a": "reworded"}, {"a": "absent"})[0].startswith("CLASS-DRIFT"))
        self.assertEqual(check_allowlist({"a": "partial"}, {}), [])

    def test_clause_hist_shows_what_gate_class_hides(self):
        rows = [("g", _COPYTEXT), ("g", "x: denied (k) - v\nNEXT: qzx wvu plm kjh")]
        h = clause_hist(rows, _CORP)
        self.assertEqual((h["g"]["exact"], h["g"]["absent"]), (1, 1))
        self.assertEqual(gate_classes(rows, _CORP)[0]["g"], "absent")
        self.assertIn("CLAUSES g exact=1 partial=0 reworded=0 absent=1", report({"g": "absent"}, {"g": 2}, [], h))

    def test_tiered_line1_adds_one_exact_clause(self):
        import _rule_card
        t = "g: denied (k) \u2014 %s a detected value\nNEXT: qzx wvu plm kjh" % _rule_card.tiered_line("RC15")
        card = Corpus(corpus_lines())
        cl = clauses(t)
        self.assertEqual(len(cl), 1 + len(clauses("g: denied (k) \u2014 v\nNEXT: qzx wvu plm kjh")))
        self.assertTrue(all(classify_clause(c, card) == "exact" for c in cl[:-1]))

    def test_edited_tier_sentence_drops_class(self):
        import _rule_card
        card = Corpus(corpus_lines())
        good = "g: denied (k) \u2014 %s v" % _rule_card.tiered_line("RC15")
        bad = good.replace("never", "seldom").replace("Never", "Seldom").replace("denied", "refused").replace("call", "request")
        self.assertEqual(classify_text(good, card), "exact")
        self.assertNotEqual(classify_text(bad, card), "exact")

    def test_rule_line_exact_and_unresolved_absent(self):
        card = Corpus(corpus_lines())
        self.assertEqual(classify_text("g: denied (k) \u2014 v\nRULE: RC15", card), "exact")
        t = "g: denied (k) \u2014 v\nRULE: RC9999"
        self.assertIn("unresolved rule id rc9999", clauses(t))
        self.assertEqual(classify_text(t, card), "absent")

    def test_failing_source_is_a_failure(self):
        def bad():
            raise RuntimeError("x")
        _rows, fails = collect([("broken", bad)])
        self.assertTrue(fails and fails[0].startswith("SOURCE-FAILED broken"))


if __name__ == "__main__":
    if "--print-allowlist" in sys.argv:
        sys.exit(print_allowlist())
    unittest.main(verbosity=2)
