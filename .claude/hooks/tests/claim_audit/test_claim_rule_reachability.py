#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Reachability tests (assertions (a)-(i) and D-14) for author claim rules.

Run with:
    python3 .claude/hooks/tests/claim_audit/test_claim_rule_reachability.py -v
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_rule_reachability.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT, load_hook, run_main  # noqa: E402

AGENTS_DIR = os.path.join(REPO_ROOT, ".claude", "agents")
CANON_PATH = os.path.join(REPO_ROOT, "docs", "harness", "claim-authoring-unified.md")
SCHEMA_PATH = os.path.join(HOOKS_DIR, "claim_schema.json")


def _load_schema() -> tuple[dict, dict]:
    with open(SCHEMA_PATH, encoding="utf-8") as fh:
        raw = json.load(fh)
    orig = list(sys.path)
    try:
        if HOOKS_DIR not in sys.path:
            sys.path.insert(0, HOOKS_DIR)
        import _claim_schema as S  # noqa: E402
        resolved = S.schema(SCHEMA_PATH)
    finally:
        sys.path[:] = orig
    return raw, resolved


def _load_gen_claim_text():
    orig = list(sys.path)
    try:
        if HOOKS_DIR not in sys.path:
            sys.path.insert(0, HOOKS_DIR)
        import _claim_schema  # noqa: F401
        import _claim_render  # noqa: F401
        scripts_dir = os.path.join(REPO_ROOT, ".laiath", "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import gen_claim_text as G  # noqa: E402
        return G
    finally:
        sys.path[:] = orig


def _read_card(agent: str) -> str:
    with open(os.path.join(AGENTS_DIR, f"{agent}.md"), encoding="utf-8") as fh:
        return fh.read()


def _parse_canon_rules() -> dict[str, str]:
    with open(CANON_PATH, encoding="utf-8") as fh:
        text = fh.read()
    m = re.search(r"```yaml\n(.*?)\n```", text, re.S)
    if not m:
        raise AssertionError("missing yaml canon block in claim-authoring-unified.md")
    rules: dict[str, str] = {}
    in_rules = False
    for line in m.group(1).splitlines():
        if re.match(r"^\s*rules\s*:", line):
            in_rules = True
            continue
        if in_rules:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if len(line) - len(line.lstrip()) <= 2:
                break
            key, _, val = line.strip().partition(":")
            val = val.strip()
            if val.startswith('"') and '"' in val[1:]:
                val = val[1:val.index('"', 1)]
            elif val.startswith("'") and "'" in val[1:]:
                val = val[1:val.index("'", 1)]
            rules[key.strip()] = val
    return rules


def _make_scratch_repo(with_task: bool = True) -> tempfile.TemporaryDirectory:
    tmp = tempfile.TemporaryDirectory(prefix="reachability-test-")
    root = tmp.name
    os.makedirs(os.path.join(root, ".git"))
    os.makedirs(os.path.join(root, ".laiath"))
    if with_task:
        task_rel = ".laiath/tasks/t-reach"
        os.makedirs(os.path.join(root, task_rel))
        with open(os.path.join(root, ".laiath", ".current-task"), "w", encoding="utf-8") as fh:
            fh.write(task_rel)
        with open(os.path.join(root, task_rel, "prd.md"), "w", encoding="utf-8") as fh:
            fh.write("# Test PRD\n")
    return tmp


def _iter_strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, list):
        for item in obj:
            yield from _iter_strings(item)
    elif isinstance(obj, dict):
        for val in obj.values():
            yield from _iter_strings(val)


class ClaimRuleReachabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw_schema, cls.schema = _load_schema()
        cls.author_agents = list(cls.schema["author_agents"])
        cls.audit_agents = list(cls.schema["audit_agents"])
        cls.inject_mod = load_hook("inject-subagent-context.py")
        cls.guard_mod = load_hook("audit-recursion-guard.py")
        cls.gen_mod = _load_gen_claim_text()

    def test_reach_a_each_author_card_has_rendered_register_and_return(self):
        for block_name in ("author-register", "author-return"):
            rendered = self.gen_mod.render(block_name, self.schema["text"][block_name])
            expected = (
                f"<!-- claim-schema:begin {block_name} -->\n"
                f"{rendered}"
                f"<!-- claim-schema:end {block_name} -->"
            )
            for agent in self.author_agents:
                with self.subTest(agent=agent, block=block_name):
                    self.assertIn(expected, _read_card(agent))

    def test_reach_b_author_agents_in_agents_all_and_injected_prompt(self):
        self.assertTrue(set(self.author_agents) <= set(self.inject_mod.AGENTS_ALL))
        expected_base = {
            "implement", "check", "debug", "research", "red-team",
            "kernel-design-impl", "plan", "scope", "runner",
            "profiling", "kernel-perf-optimization",
        }
        self.assertTrue(expected_base <= set(self.inject_mod.AGENTS_ALL))
        for non_author in ("implement", "runner", "claim-reviewer"):
            self.assertEqual(self.inject_mod.author_claim_block(non_author), "")

        with _make_scratch_repo(with_task=True) as root:
            for agent in self.author_agents:
                with self.subTest(agent=agent):
                    block = self.inject_mod.author_claim_block(agent)
                    for line in self.schema["text"]["author-register"]:
                        self.assertIn(line, block)
                    for line in self.schema["text"]["author-return"]:
                        self.assertIn(line, block)
                    code, dec = run_main(self.inject_mod, {
                        "tool_name": "Agent",
                        "tool_input": {"subagent_type": agent, "prompt": "run task"},
                        "cwd": root,
                    })
                    self.assertEqual(code, 0)
                    self.assertIsNotNone(dec)
                    prompt = dec["hookSpecificOutput"]["updatedInput"]["prompt"]
                    self.assertIn(block, prompt)

    def test_reach_c_gen_targets_equal_authors_plus_audit_agents(self):
        expected = {f".claude/agents/{a}.md" for a in (*self.author_agents, *self.audit_agents)}
        self.assertEqual(len(self.gen_mod.TARGETS), len(set(self.gen_mod.TARGETS)))
        self.assertEqual(set(self.gen_mod.TARGETS), expected)

    def test_reach_d_no_card_or_schema_names_claude_md_as_step_owner(self):
        for s in _iter_strings(self.schema["text"]):
            self.assertNotRegex(s, r"\b(?:CLAUDE|AGENTS)\.md\b")

        owner_pat = re.compile(
            r"(?:CLAUDE|AGENTS)\.md[^.\n]{0,120}(?:owns the protocol|claim audit verification|claim bullet)"
            r"|(?:owns the protocol|claim audit verification|claim bullet)[^.\n]{0,120}(?:CLAUDE|AGENTS)\.md"
            r"|step \d+ of (?:the )?(?:CLAUDE|AGENTS)\.md",
            re.I,
        )
        block_re = re.compile(
            r"<!-- claim-schema:begin [a-z-]+ -->.*?<!-- claim-schema:end [a-z-]+ -->",
            re.S,
        )
        for agent in (*self.author_agents, *self.audit_agents):
            text = _read_card(agent)
            with self.subTest(agent=agent):
                self.assertIsNone(owner_pat.search(text))
                for blk in block_re.findall(text):
                    self.assertNotRegex(blk, r"\b(?:CLAUDE|AGENTS)\.md\b")

    def test_reach_e_canon_rules_present_in_card_and_injected_text(self):
        rules = _parse_canon_rules()
        self.assertTrue(rules)
        for key in ("refute", "c9", "edit", "material", "hierarchy", "option"):
            self.assertIn(key, rules)

        for agent in self.author_agents:
            injected = self.inject_mod.author_claim_block(agent)
            card = _read_card(agent)
            with self.subTest(agent=agent):
                for rule_id, phrase in rules.items():
                    self.assertIn(phrase, injected, f"injected {agent} missing {rule_id}: {phrase!r}")
                    self.assertIn(phrase, card, f"card {agent} missing {rule_id}: {phrase!r}")
                self.assertIn("withdraw:", injected)
                self.assertIn("withdraw:", card)

    def test_reach_f_every_author_card_has_agent_tool_and_no_legacy_exempt_key(self):
        self.assertNotIn("author_" + "no_agent", self.schema)
        for agent in self.author_agents:
            text = _read_card(agent)
            parts = text.split("---", 2)
            self.assertGreaterEqual(len(parts), 3, f"{agent}.md missing YAML frontmatter")
            m = re.search(r"^tools:\s*(.+)$", parts[1], re.M)
            self.assertIsNotNone(m, f"{agent}.md frontmatter missing tools:")
            tools = [t.strip() for t in m.group(1).split(",") if t.strip()]
            with self.subTest(agent=agent):
                self.assertIn("Agent", tools)

    def test_reach_g_no_author_card_says_registers_no_claim(self):
        for agent in self.author_agents:
            with self.subTest(agent=agent):
                self.assertNotRegex(_read_card(agent), r"\bregisters?\s+no\s+claims?\b")

    def test_reach_h_author_block_size_budget(self):
        rendered_reg = self.gen_mod.render("author-register", self.schema["text"]["author-register"])
        rendered_ret = self.gen_mod.render("author-return", self.schema["text"]["author-return"])
        combined = rendered_reg + "\n" + rendered_ret
        self.assertLessEqual(len(combined), 8500)
        self.assertLessEqual(len(combined.encode("utf-8")), 9500)
        for agent in self.author_agents:
            with self.subTest(agent=agent):
                blk = self.inject_mod.author_claim_block(agent)
                self.assertTrue(blk)
                self.assertLessEqual(len(blk), 8500)
                self.assertLessEqual(len(blk.encode("utf-8")), 9500)

    def test_reach_i_no_deny_or_block_text_names_claude_or_agents_md(self):
        pat = re.compile(r"\b(?:CLAUDE|AGENTS)\.md\b", re.I)
        for src in (self.raw_schema, self.schema):
            for section in ("deny_text", "author_block_text", "block_text", "ladder_text"):
                for key, val in (src.get(section) or {}).items():
                    for s in _iter_strings(val):
                        with self.subTest(section=section, key=key):
                            self.assertIsNone(pat.search(s), f"{section}.{key} names CLAUDE/AGENTS.md: {s!r}")

        guard_cases = [
            {"tool_name": "Agent", "agent_type": "claim-audit-dispatcher", "agent_id": "a1",
             "tool_input": {"subagent_type": "claim-audit-dispatcher"}},
            {"tool_name": "Agent", "agent_type": "claim-reviewer", "agent_id": "a2",
             "tool_input": {"subagent_type": "research"}},
            {"tool_name": "Agent", "agent_type": "claim-audit-dispatcher", "agent_id": "a3",
             "tool_input": {"subagent_type": "implement"}},
            {"tool_name": "Agent", "tool_input": {"subagent_type": "claim-reviewer"}},
            {"tool_name": "Agent", "agent_type": "plan", "agent_id": "a4",
             "tool_input": {"subagent_type": "option-scout"}},
            {"tool_name": "Agent", "agent_type": "implement", "agent_id": "a5",
             "tool_input": {"subagent_type": "claim-audit-dispatcher"}},
        ]
        for payload in guard_cases:
            res = self.guard_mod.decide(payload)
            self.assertEqual(res.get("decision"), "deny", payload)
            self.assertIsNone(pat.search(res.get("text", "")), res)

    def test_author_block_survives_total_cap(self):
        with _make_scratch_repo(with_task=True) as root:
            task_rel = ".laiath/tasks/t-reach"
            rows = []
            for idx in range(4):
                rel = f"docs/spec_{idx}.md"
                full = os.path.join(root, rel)
                os.makedirs(os.path.dirname(full), exist_ok=True)
                with open(full, "w", encoding="utf-8") as fh:
                    fh.write(f"SPEC-{idx}-" + ("X" * 11000))
                rows.append(json.dumps({"file": rel, "reason": "oversized"}))
            for list_name in ("check.jsonl", "implement.jsonl"):
                with open(os.path.join(root, task_rel, list_name), "w", encoding="utf-8") as fh:
                    fh.write("\n".join(rows) + "\n")
            with open(os.path.join(root, task_rel, "prd.md"), "w", encoding="utf-8") as fh:
                fh.write("PRD-" + ("Y" * 5000))

            for agent in ("check", "kernel-design-impl"):
                with self.subTest(agent=agent):
                    blk = self.inject_mod.author_claim_block(agent)
                    code, dec = run_main(self.inject_mod, {
                        "tool_name": "Agent",
                        "tool_input": {"subagent_type": agent, "prompt": "verify all"},
                        "cwd": root,
                    })
                    self.assertEqual(code, 0)
                    self.assertIsNotNone(dec)
                    prompt = dec["hookSpecificOutput"]["updatedInput"]["prompt"]
                    self.assertIn(blk, prompt)
                    self.assertIn("Inline budget 32,000 chars reached", prompt)
                    self.assertLess(prompt.index(blk), prompt.index("=== "))

    def test_author_block_without_task_dir(self):
        with _make_scratch_repo(with_task=False) as root:
            for agent in ("check", "kernel-design-impl", "profiling", "kernel-perf-optimization"):
                with self.subTest(mode="no-task", agent=agent):
                    blk = self.inject_mod.author_claim_block(agent)
                    code, dec = run_main(self.inject_mod, {
                        "tool_name": "Agent",
                        "tool_input": {"subagent_type": agent, "prompt": "run task"},
                        "cwd": root,
                    })
                    self.assertEqual(code, 0)
                    self.assertIsNotNone(dec)
                    prompt = dec["hookSpecificOutput"]["updatedInput"]["prompt"]
                    self.assertIn(blk, prompt)
                    self.assertIn("run task", prompt)

            code, dec = run_main(self.inject_mod, {
                "tool_name": "Agent",
                "tool_input": {"subagent_type": "implement", "prompt": "run task"},
                "cwd": root,
            })
            self.assertEqual(code, 0)
            self.assertIsNone(dec)

        with _make_scratch_repo(with_task=True) as root:
            task_rel = ".laiath/tasks/t-reach"
            with open(os.path.join(root, task_rel, "prd.md"), "w", encoding="utf-8") as fh:
                fh.write("SECRET-PRD-MARKER")
            os.makedirs(os.path.join(root, task_rel, "scope"))
            with open(os.path.join(root, task_rel, "scope", "machine-facts.json"), "w", encoding="utf-8") as fh:
                fh.write('{"marker": "SECRET-FACTS-MARKER"}')
            for agent in ("profiling", "kernel-perf-optimization"):
                with self.subTest(mode="author-only-with-task", agent=agent):
                    blk = self.inject_mod.author_claim_block(agent)
                    code, dec = run_main(self.inject_mod, {
                        "tool_name": "Agent",
                        "tool_input": {"subagent_type": agent, "prompt": "profile kernel"},
                        "cwd": root,
                    })
                    self.assertEqual(code, 0)
                    self.assertIsNotNone(dec)
                    prompt = dec["hookSpecificOutput"]["updatedInput"]["prompt"]
                    self.assertIn(blk, prompt)
                    self.assertIn("profile kernel", prompt)
                    self.assertNotIn("SECRET-PRD-MARKER", prompt)
                    self.assertNotIn("SECRET-FACTS-MARKER", prompt)


if __name__ == "__main__":
    unittest.main(verbosity=2)
