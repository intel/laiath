#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Lint-style text checks of the author cards and the dispatcher card.

  * Every author card carries the canon single-path registration block (`author-register`) and `author-return` block:
    write each batch to `.laiath/tasks/<task>/claims/<agent>-<slug>.yaml` and register via `CLAIMS-YAML:`; retries
    send the id-only prompt (`CLAIM-BLOCKS:`) or let the stop hook register a written file.
  * Every author card says claim ids live in the stamped YAML file and ledger only (never author-invented).
  * The dispatcher card forbids an interim hand-back: its only reply is the final per-claim result, after every reviewer result is in.

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_author_card_text.py

No external dependencies -- stdlib only.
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

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

AGENTS_DIR = os.path.join(REPO_ROOT, ".claude", "agents")
with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as _f:
    _SCHEMA_AUTHORS = tuple(json.load(_f)["author_agents"])
AGENT_TOOL_CARDS = tuple(f"{a}.md" for a in _SCHEMA_AUTHORS)
NO_AGENT_CARDS = ()


def card(name):
    with open(os.path.join(AGENTS_DIR, name), encoding="utf-8") as f:
        return re.sub(r"\s+", " ", f.read())


class CardsMatchTheSchema(unittest.TestCase):
    def test_the_cards_checked_here_are_exactly_the_author_agents_of_claim_schema_json(self):
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as f:
            authors = json.load(f)["author_agents"]
        self.assertEqual(sorted(authors), sorted(n[:-3] for n in AGENT_TOOL_CARDS + NO_AGENT_CARDS))

    def test_author_set_equal_everywhere(self):
        with open(os.path.join(HOOKS_DIR, "claim_schema.json"), encoding="utf-8") as f:
            schema_authors = list(json.load(f)["author_agents"])
        self.assertEqual(len(schema_authors), len(set(schema_authors)))

        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            settings = json.load(f)
        for hook_name in ("claim-author-hold.py", "claim-author-register-gate.py"):
            matchers = [
                g.get("matcher", "")
                for g in settings["hooks"].get("SubagentStop", [])
                if any(str((h.get("args") or [""])[-1]).endswith("/" + hook_name) for h in g.get("hooks", []))
            ]
            self.assertEqual(len(matchers), 1, (hook_name, matchers))
            m = re.fullmatch(r"\^\(([^()]+)\)\$", matchers[0])
            self.assertIsNotNone(m, f"{hook_name} matcher must be anchored ^(...)$: {matchers[0]!r}")
            parsed = m.group(1).split("|")
            self.assertEqual(len(parsed), len(set(parsed)), (hook_name, parsed))
            self.assertEqual(sorted(parsed), sorted(schema_authors), hook_name)

        orig_path = list(sys.path)
        try:
            if HOOKS_DIR not in sys.path:
                sys.path.insert(0, HOOKS_DIR)
            import _claim_schema  # noqa: F401
            import _claim_render  # noqa: F401
            scripts_dir = os.path.join(REPO_ROOT, ".laiath", "scripts")
            if scripts_dir not in sys.path:
                sys.path.insert(0, scripts_dir)
            import gen_claim_text as G
        finally:
            sys.path[:] = orig_path

        non_authors = {".claude/agents/claim-audit-dispatcher.md", ".claude/agents/claim-reviewer.md"}
        self.assertTrue(non_authors <= set(G.TARGETS), G.TARGETS)
        self.assertEqual(len(G.TARGETS), len(set(G.TARGETS)), G.TARGETS)
        gen_authors = []
        for target in G.TARGETS:
            if target in non_authors:
                continue
            self.assertTrue(target.startswith(".claude/agents/") and target.endswith(".md"), target)
            gen_authors.append(target[len(".claude/agents/"):-len(".md")])
        self.assertEqual(sorted(gen_authors), sorted(schema_authors))

        canon_path = os.path.join(REPO_ROOT, "docs", "harness", "claim-authoring-unified.md")
        with open(canon_path, encoding="utf-8") as f:
            canon_text = f.read()
        ym = re.search(r"```yaml\n(.*?)\n```", canon_text, re.S)
        self.assertIsNotNone(ym, "missing yaml canon block in claim-authoring-unified.md")
        am = re.search(r"^\s*author_agents:\s*\[([^\]]+)\]", ym.group(1), re.M)
        self.assertIsNotNone(am, "missing author_agents in canon yaml block")
        canon_authors = [x.strip().strip("'\"") for x in am.group(1).split(",") if x.strip()]
        self.assertEqual(len(canon_authors), len(set(canon_authors)))
        self.assertEqual(sorted(canon_authors), sorted(schema_authors))

    def test_settings_handback_entries(self):
        with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
            settings = json.load(f)
        want_args = ["-I", "-S", "${CLAUDE_PROJECT_DIR}/.claude/hooks/claim-handback-ledger.py"]

        post_groups = [
            g for g in settings["hooks"].get("PostToolUse", [])
            if any(str((h.get("args") or [""])[-1]).endswith("/claim-handback-ledger.py") for h in g.get("hooks", []))
        ]
        self.assertEqual(len(post_groups), 1, post_groups)
        self.assertEqual(post_groups[0].get("matcher"), "Agent")
        self.assertEqual(len(post_groups[0]["hooks"]), 1)
        ph = post_groups[0]["hooks"][0]
        self.assertEqual(ph.get("type"), "command")
        self.assertEqual(ph.get("command"), "python")
        self.assertEqual(ph.get("args"), want_args)
        self.assertEqual(ph.get("timeout"), 10)

        ups_hooks = [
            h for g in settings["hooks"].get("UserPromptSubmit", [])
            for h in g.get("hooks", [])
            if str((h.get("args") or [""])[-1]).endswith("/claim-handback-ledger.py")
        ]
        self.assertEqual(len(ups_hooks), 1, ups_hooks)
        uh = ups_hooks[0]
        self.assertEqual(uh.get("type"), "command")
        self.assertEqual(uh.get("command"), "python")
        self.assertEqual(uh.get("args"), want_args)
        self.assertEqual(uh.get("timeout"), 10)


class TwoRoundsOfRegistration(unittest.TestCase):
    def test_every_author_card_has_the_two_round_paragraph(self):
        for name in AGENT_TOOL_CARDS + NO_AGENT_CARDS:
            text = card(name)
            self.assertIn("Claim file and registration (one path for every author):", text, name)
            self.assertIn('Agent(subagent_type="claim-audit-dispatcher", prompt="CLAIMS-YAML: <repo-relative path>[#<label>,<label>...]")', text, name)
            self.assertNotIn("Registration takes two rounds", text, name)

    def test_agent_tool_cards_teach_the_second_call_with_the_id_array(self):
        for name in AGENT_TOOL_CARDS:
            text = card(name)
            self.assertIn("if the call is not rewritten, send the reply's id-only prompt unchanged", text, name)
            self.assertIn("the JSON `claim_id` array, one empty line, `CLAIM-BLOCKS: .laiath/.claim-ledger/blocks/<session>/`", text, name)
            self.assertIn("if you stop with a written file and no dispatcher call, the stop hook registers it and returns that same prompt", text, name)

    def test_agent_tool_cards_keep_the_way_out_when_registration_fails(self):
        for name in AGENT_TOOL_CARDS:
            text = card(name)
            self.assertIn("end your final report with one fenced json block", text, name)
            self.assertIn("`claims`: the ids of the claims you registered, never empty when you registered any.", text, name)

    def test_the_plan_card_says_the_stop_hook_registers_an_unintercepted_call(self):
        plan_text = card("plan.md")
        self.assertIn("claims/plan-<slug>.yaml", plan_text)
        self.assertNotIn("<task>/cl" + "aims.yaml", plan_text)

    def test_no_agent_cards_say_main_makes_both_rounds(self):
        for name in NO_AGENT_CARDS:
            text = card(name)
            self.assertIn("both made by the main thread", text, name)
            self.assertIn("its second call carries the id array", text, name)

    def test_every_author_card_says_ids_are_hook_assigned(self):
        for name in AGENT_TOOL_CARDS + NO_AGENT_CARDS:
            text = card(name)
            # HOOK-CHANGE-TRIAGE: was "Read assigned ids from your stamped file or `python .laiath/scripts/claim_funnel.py ids <task>`", verdict: TEST-WRONG (text change), evidence: the research card (research has no Bash; claim_funnel only when you hold Bash)
            self.assertIn("Read assigned ids from your stamped file (the `claim_id: c<n>` lines); `python .laiath/scripts/claim_funnel.py ids <task>` only when you hold Bash", text, name)
            self.assertIn("Claim ids live in the stamped YAML file and ledger only", text, name)


class EvidenceSeatReadableText(unittest.TestCase):
    def test_research_check_debug_cards_name_seat_readable_evidence(self):   # point 1
        for name in ("research.md", "check.md", "debug.md"):
            text = card(name)
            self.assertIn("repo files or a `cmd:` line a claim-reviewer seat can run itself", text, name)
            self.assertIn("never a ledger, telemetry", text, name)
            self.assertIn("goes in the report, not in the claim", text, name)


class DispatcherInterimHandBack(unittest.TestCase):
    def test_the_dispatcher_card_forbids_an_interim_hand_back(self):
        text = card("claim-audit-dispatcher.md")
        self.assertIn("never return an interim hand-back", text)
        self.assertIn("before every reviewer result of the batch is in and every verdict is decided", text)

    def test_the_dispatcher_card_names_the_final_result_as_its_only_reply(self):
        self.assertIn("Your only reply is the final per-claim result", card("claim-audit-dispatcher.md"))

    def test_the_dispatcher_card_counts_per_round_and_defers_to_the_ledger_decision(self):
        text = card("claim-audit-dispatcher.md")
        self.assertIn("Count per round, never across rounds", text)
        self.assertIn("one CONFIRM in each round is `UNRESOLVED`", text)
        self.assertIn("never the ledger decision", text)
        self.assertIn("claim_funnel.py status <claim id>", text)
        self.assertIn("reported by notifications", text)
        self.assertIn("Never state a quorum figure", text)


if __name__ == "__main__":
    unittest.main()
