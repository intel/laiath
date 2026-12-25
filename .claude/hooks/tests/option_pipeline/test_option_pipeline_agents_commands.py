#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
File-lint tests for the option-pipeline agents and commands (design v2 section 4, 10.1; plan task T8).

The repository has no generic agent or command linter, so this file pins the contract of the four files:
.claude/agents/option-scout.md,.claude/agents/option-reviewer.md frontmatter, read-only tools, output example
.claude/commands/laiath/option-pipeline.md steps, record example validates, no hook-owned writes
.claude/commands/laiath/auto-decide.md the alternatives-and-tier extension
Every JSON example inside them is validated with the embedded schema validator of `_option_pipeline.py`; no text
names the launcher bypass variable.

Run with:
    python3 .claude/hooks/tests/option_pipeline/test_option_pipeline_agents_commands.py -v
    python3 .claude/hooks/tests/run_tests.py --file option_pipeline/test_option_pipeline_agents_commands.py

No external dependencies -- stdlib only.
"""
from __future__ import annotations

import json
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from _testkit_option_pipeline import HOOKS_DIR, LIB, REPO_ROOT  # noqa: E402

AGENTS = os.path.join(REPO_ROOT, ".claude", "agents")
COMMANDS = os.path.join(REPO_ROOT, ".claude", "commands", "laiath")
KNOWN_TOOLS = {"Read", "Edit", "Write", "Glob", "Grep", "Bash", "Skill"}
MODELS = {"opus", "sonnet", "haiku"}
BYPASS_NAME = "OPTION_PIPELINE_BYPASS"


def read(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as fh:
        return fh.read()


def frontmatter(text):
    m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
    assert m, "no frontmatter"
    fm = {}
    key = None
    for ln in m.group(1).split("\n"):
        if re.match(r"^[A-Za-z_][A-Za-z0-9_-]*:", ln):
            key, _, val = ln.partition(":")
            fm[key] = val.strip()
        elif key:
            fm[key] += "\n" + ln.strip()
    return fm, text[m.end():]


def json_blocks(text):
    out = []
    for body in re.findall(r"```json\n(.*?)```", text, re.S):
        out.append(json.loads(body))
    return out


class AgentFiles(unittest.TestCase):
    def check_agent(self, stem, model, direction_words):
        text = read(AGENTS, stem + ".md")
        fm, body = frontmatter(text)
        self.assertEqual(fm["name"], stem)
        self.assertGreater(len(fm["description"].replace("|", "").strip()), 40)
        self.assertEqual(fm["model"], model)
        tools = [t.strip() for t in fm["tools"].split(",")]
        self.assertEqual(sorted(tools), ["Glob", "Grep", "Read"], "read-only: no Write, Edit or Bash (subagents never run git)")
        self.assertTrue(set(tools) <= KNOWN_TOOLS)
        self.assertIn(model, MODELS)
        self.assertRegex(body, r"(?m)^# .+ Agent$")
        for w in direction_words:
            self.assertIn(w, body)
        self.assertIn("Never ask the user", body)
        self.assertNotIn(BYPASS_NAME, text)
        return text

    def test_option_scout(self):
        text = self.check_agent("option-scout", "sonnet", ("MODE: T1", "MODE: T2", "R0", "R1", "R2", "general",
                                                              "You list the real options"))
        self.assertIn("No recommendation", text)
        blocks = json_blocks(text)
        self.assertEqual(len(blocks), 2)                              # the one-decision return and the group return
        self.assertEqual(sorted(blocks[1]), ["groups"])
        b = blocks[0]
        self.assertGreaterEqual(len(b["scout"]["candidates"]), 2)
        # W7-17: the scout writes no review; the example carries none
        self.assertEqual(b["reviews"], [])
        # the candidates validate as part of a T1 record once the independent reviewer's general review is added
        review = json_blocks(read(AGENTS, "option-reviewer.md"))[0] | {"direction": "general"}
        self.assertEqual(LIB.check_record(self.skeleton_record({"scout": b["scout"], "reviews": [review]})), [])

    def test_option_reviewer(self):
        text = self.check_agent("option-reviewer", "opus", ("feasibility", "reversibility-blast", "intent-scope",
                                                               "DIRECTION:"))
        blocks = json_blocks(text)
        self.assertEqual(len(blocks), 1)
        review = blocks[0]
        self.assertIn(review["direction"], ("feasibility", "reversibility-blast", "intent-scope"))
        rec = self.skeleton_record({"scout": {"candidates": [
            {"id": "rename", "summary": "rename in place", "reversibility": "R0"},
            {"id": "keep", "summary": "keep the name", "reversibility": "R0"}]}, "reviews": [review, dict(review, direction="general")]})
        self.assertEqual(LIB.check_record(rec), [])

    @staticmethod
    def skeleton_record(part):
        rec = {
            "v": 1, "record_id": "pr-lint-skeleton", "session_id": "sess-lint", "tier": "T1",
            "scout": part["scout"], "reviews": part["reviews"],
            "synthesis": {"chosen": part["scout"]["candidates"][0]["id"], "why_operable_now": "small and reversible change",
                          "overturn_evidence": ["a caller outside the module fails"], "cheapest_next_check": "run the module tests"},
            "safe_fallback": "keep the current name",
        }
        if "lineage_id" in part:
            rec["lineage_id"] = part["lineage_id"]
        return rec

    def test_the_repo_agent_list_picks_the_new_agents_up(self):
        stems = sorted(f[:-3] for f in os.listdir(AGENTS) if f.endswith(".md"))
        self.assertIn("option-scout", stems)
        self.assertIn("option-reviewer", stems)


class CommandFiles(unittest.TestCase):
    def setUp(self):
        self.text = read(COMMANDS, "option-pipeline.md")

    def test_heading_slash_command_and_steps(self):
        fm, body = frontmatter(self.text)
        self.assertGreater(len(fm.get("description", "").strip()), 20)
        self.assertTrue(body.lstrip("\n").startswith("# Option Pipeline"))
        self.assertIn("`/laiath:option-pipeline`", self.text)
        for n in range(0, 5):
            self.assertRegex(self.text, r"(?m)^## Step %d -- " % n)
        self.assertIn('subagent_type: "option-scout"', self.text)
        self.assertIn("option-reviewer", self.text)
        for d in ("feasibility", "reversibility-blast", "intent-scope"):
            self.assertIn("DIRECTION: " + d, self.text)
        self.assertIn("MODE: T1", self.text)
        self.assertIn("MODE: T2", self.text)
        self.assertNotIn(BYPASS_NAME, self.text)

    def test_record_example_is_a_valid_t1_record_for_a_session(self):
        blocks = json_blocks(self.text)
        self.assertEqual(len(blocks), 1)
        rec = dict(blocks[0], session_id="sess-lint")
        self.assertEqual(LIB.check_record(rec), [])
        self.assertEqual(rec["tier"], "T1")

    def test_record_path_is_agent_owned_and_hook_owned_files_are_named_off_limits(self):
        self.assertIn(".laiath/.option-pipeline/records/<lineage>__<record-id>.json", self.text)
        self.assertIn("nolineage__<record-id>.json", self.text)
        self.assertRegex(self.text, r"Never write\s+`gate/`, `events.jsonl`, `ledger.jsonl` or `runs.jsonl`")
        self.assertIn("scout.agent_id", self.text)                   # NF-08: the record names its runs
        self.assertIn("ask-user rules", self.text)                   # interactive relay rules untouched

    def test_auto_decide_extension(self):
        text = read(COMMANDS, "auto-decide.md")
        self.assertIn("### Step 4b -- Alternatives and tier (option pipeline)", text)
        self.assertIn("at least 2 alternatives", text)
        self.assertIn("/laiath:option-pipeline", text)
        self.assertIn("pipeline_ref", text)
        self.assertNotIn(BYPASS_NAME, text)
        # the original steps and the exceptions list are intact, and the extension sits before the anti-patterns
        for h in ("## Step 1 --", "## Step 2 --", "## Step 3 --", "## Step 4 --", "## Anti-patterns", "### Legitimate exceptions"):
            self.assertIn(h, text)
        self.assertLess(text.index("### Step 4b"), text.index("## Anti-patterns"))
        self.assertGreater(text.index("### Step 4b"), text.index("## Step 4 --"))

    def test_option_pipeline_command_states_one_decision_per_scout(self):
        """one scout run serves one decision; several decisions from one pass are one scout return with one group per
 decision, recorded with decide.py record-bundle (one pipeline record per group)."""
        cmd = " ".join(read(COMMANDS, "option-pipeline.md").split())
        self.assertIn("One scout run serves one decision", cmd)
        self.assertIn("python .laiath/scripts/decide.py record-bundle --from <bundle.json>", cmd)
        raw = read(AGENTS, "option-scout.md")
        scout = " ".join(raw.split())
        self.assertIn("DECISION: <id>: <question>", scout)
        self.assertIn("one group per decision", scout)
        m = re.search(r"```json\n(\{\"groups\".*?)\n```", raw, re.S)
        self.assertIsNotNone(m, "option-scout.md carries a group return example")
        ex = json.loads(m.group(1))
        self.assertGreaterEqual(len(ex["groups"]), 2)
        for g in ex["groups"]:
            self.assertTrue(re.match(r"^d-[a-z0-9-]+$", g["decision"]), g)
            self.assertTrue(2 <= len(g["scout"]["candidates"]) <= 8, g)
            self.assertEqual(g["reviews"], [])


REPO_FILES = {
    "CLAUDE.md": os.path.join(REPO_ROOT, "CLAUDE.md"),
    "conduct": os.path.join(HOOKS_DIR, "_option_pipeline_conduct.json"),
    "debug": os.path.join(AGENTS, "debug.md"),
    "plan": os.path.join(AGENTS, "plan.md"),
}
ALL_AUTHOR_CARDS = ("debug", "plan", "red-team", "check", "kernel-design-impl", "kernel-perf-optimization", "profiling", "scope", "research")


class QuestionAndClaimTexts(unittest.TestCase):
    """Text lints for the scope-first question gate, claim scope, the T1 review and the headless variable (TX-1)."""

    def test_question_texts_four_kinds_lint(self):
        # no instruction text offers the old open relay; every ask-user form carries a d- id
        for name, path in REPO_FILES.items():
            text = read(path)
            for m in re.finditer(r"ask-user(?! <d-id>)", text):
                self.fail("%s: bare ask-user without <d-id>: ...%s..." % (name, text[max(0, m.start() - 40):m.end() + 40]))
            for old in ("relays the answer verbatim", "relayed verbatim", "normally authorization"):
                self.assertNotIn(old, text, "%s still carries the old relay text %r" % (name, old))
        conduct = json.loads(read(REPO_FILES["conduct"]))
        # HOOK-CHANGE-TRIAGE 2026-12-22: verdict: TEST-WRONG: was conduct_version 29; step 7 reworded to D10, version bumped
        self.assertEqual(conduct["conduct_version"], 30)        # v30 step 7 states D10; v29; HOOK-CHANGE-TRIAGE: verdict: TEST-WRONG: conduct text changed on purpose, version bumped; v27 adds RC21 (entries); v25 clarifies --no-pipeline-reason (--escalate only; non-escalation T0 omits it)
        for key in ("full", "short", "subagent_interactive", "subagent_scope"):
            joined = "\n".join(conduct[key])
            self.assertNotIn("relays the answer verbatim", joined)
        self.assertIn("credential, a secret, resource access, an authorization", "\n".join(conduct["full"]))
        self.assertIn("Only four kinds go to the user", read(REPO_FILES["CLAUDE.md"]))

    def test_auto_decide_ask_list_equals_the_four_kinds(self):
        """the exceptions list of auto-decide is the four kinds plus section 4 conditions 3-7, each recorded with
 decide.py record --escalate first; it is the copy of the CLAUDE.md "Questions to the user" bullet, which owns it."""
        text = read(COMMANDS, "auto-decide.md")
        sec = text[text.index("### Legitimate exceptions"):text.index("## Step 1 --")]
        self.assertEqual(re.findall(r"(?m)^- \*\*(.+?)\*\*", sec),
                         ["Credential", "Secret", "Resource access", "Authorization", "A section 4 condition 3-7"])
        items = re.split(r"(?m)^- ", sec)[1:]
        self.assertEqual(len(items), 5)
        for it in items:
            self.assertIn("record it with decide.py record --escalate first", " ".join(it.split()), it[:60])
        flat = " ".join(sec.split())
        self.assertIn('The "Questions to the user" bullet of `CLAUDE.md` owns this list', flat)
        for cond in ("3 binding conflict", "4 irreversible tie", "5 unresolvable evidence", "6 loop guard",
                     "7 departure from a stated user understanding"):
            self.assertIn(cond, flat)
        whole = " ".join(text.split())
        for old in ("Product / business intent", "Irreversible destructive operations", "Explicit scope expansion",
                    "ask the user normally", "(credentials, destructive op, business intent)",
                    "(credentials / business intent / destructive op / scope expansion)", "still gated to the user"):
            self.assertNotIn(old, whole)

    def test_one_owner_of_user_questions(self):
        """exactly one CLAUDE.md text says who owns every question to the user (the "Questions to the
 user" bullet); the preflight STOP sentence lets the agent close a gap it can close itself (OP-1)."""
        flat = " ".join(read(REPO_FILES["CLAUDE.md"]).split())
        self.assertEqual(flat.count("owns every question"), 1)
        self.assertIn('the "Questions to the user" bullet owns every question to the user; auto-decide decides everything else', flat)
        self.assertNotIn("This bullet owns every question", flat)
        self.assertNotIn("it lists the cases that are still asked", flat)
        self.assertNotIn("show the user the listed gaps and wait", flat)
        self.assertIn("Any other install a task needs (a tool outside the environment list) is an authorization", flat)
        self.assertIn("wait for the user to install", flat)

    def test_scope_md_points_to_the_injected_scope_conduct_rule(self):
        """ residual: the injected scope conduct text (key subagent_scope) owns who records a scope decision_log entry
 and which fields an entry above T0 carries; scope.md step 7 only points to it and restates none of it."""
        scope = " ".join(read(AGENTS, "scope.md").split())
        self.assertEqual(scope.count("key `subagent_scope` of `.claude/hooks/_option_pipeline_conduct.json`"), 1)
        self.assertIn("the injected scope conduct text `OPTION PIPELINE (scope agent)`", scope)
        for restated in ("not written to the option-pipeline ledger", "the audit counts them apart from ledger decisions",
                         "--pipeline-ref", "decision_id"):
            self.assertNotIn(restated, scope)

    def test_main_owns_the_scope_hand_back_recording(self):
        """the CLAUDE.md "Tiered model routing" bullet owns main's duty to record a T1 or T2 scope
 decision_log entry at the scope hand-back; the scope conduct text points to it and restates no command."""
        claude = read(REPO_FILES["CLAUDE.md"])
        b = re.search(r"\*\*Tiered model routing\*\*.*?(?=^- \*\*|\Z)", claude, re.M | re.S)
        self.assertIsNotNone(b, "CLAUDE.md has the Tiered model routing bullet")
        bullet = " ".join(b.group(0).split())
        self.assertEqual(" ".join(claude.split()).count("at the scope hand-back main records"), 1)
        for needle in ("at the scope hand-back main records each `decision_log` entry of `scope.json` that carries a tier "
                       "(T1 or T2) and a `decision_id`",
                       "it runs `/laiath:option-pipeline` on that entry",
                       "decide.py record --id <decision_id> --tier <tier>",
                       "--pipeline-ref <pr-id> --recorded-for <scope agent id>",
                       "this bullet owns that main duty"):
            self.assertIn(needle, bullet)
        conduct = json.loads(read(REPO_FILES["conduct"]))
        scope = " ".join(" ".join(conduct["subagent_scope"]).split())
        self.assertIn('records it at the scope hand-back (the CLAUDE.md bullet "Tiered model routing" owns that duty)', scope)
        self.assertNotIn("record --id <decision_id>", scope)
        for key in ("full", "short", "subagent_interactive"):
            self.assertNotIn("scope hand-back", " ".join(conduct[key]), key)
        self.assertNotIn("scope hand-back", read(COMMANDS, "option-pipeline.md"))

    def test_no_text_points_at_the_user_question_owner_through_a_second_bullet(self):
        """ residual: the "Questions to the user" bullet owns every question to the user. A sentence that says who
 goes to the user points at that bullet directly, never only at the "Decide against the stated target" bullet (two hops)."""
        files = {"agents/" + f: os.path.join(AGENTS, f) for f in sorted(os.listdir(AGENTS)) if f.endswith(".md")}
        files.update({"commands/" + f: os.path.join(COMMANDS, f) for f in sorted(os.listdir(COMMANDS)) if f.endswith(".md")})
        files["workflow"] = os.path.join(REPO_ROOT, ".laiath", "workflow.md")
        for name, path in files.items():
            for sent in re.split(r"(?<=[.;])\s+", " ".join(read(path).split())):
                if "Decide against the stated target" in sent and re.search(r"(goes|go|is asked|asks|ask) (to )?the user", sent):
                    self.assertIn('"Questions to the user"', sent, "%s: two-hop pointer: %s" % (name, sent[:200]))
        for agent in ("check.md", "debug.md", "implement.md"):
            self.assertIn('item goes to the user (CLAUDE.md bullet "Questions to the user")', " ".join(read(AGENTS, agent).split()), agent)
        workflow = " ".join(read(REPO_ROOT, ".laiath", "workflow.md").split())
        self.assertIn('asks the user only for a case the CLAUDE.md bullet "Questions to the user" sends to the user', workflow)
        self.assertNotIn("asks the user only for a case that bullet still asks", workflow)

    def test_claim_scope_text_single_owner(self):
        claude = " ".join(read(REPO_FILES["CLAUDE.md"]).split())
        plan = " ".join(read(REPO_FILES["plan"]).split())
        scope = "every technical task (FE/ME/BF/PO) must register at least one claim before Implement, and every author agent registers at least one claim"
        self.assertEqual(claude.count(scope), 1, "CLAUDE.md is the one owner of the claim scope")
        self.assertIn("Claim scope (canon: `docs/harness/claim-authoring-unified.md`, owner of the design", claude)
        self.assertIn(scope, plan, "plan.md Step 4 repeats the owner's scope sentence, not a narrower one")
        self.assertIn("Claim scope (canon: `docs/harness/claim-authoring-unified.md`):", plan)
        self.assertNotIn('Claim scope is owned by the "Claim Audit Verification" bullet of the repository CLAUDE.md', plan)
        self.assertNotIn("Every plan that modifies kernels, alters device memory budgets", plan)

    def test_t1_independent_review_text(self):
        # W7-17: the scout never reviews its own set; one independent option-reviewer writes the T1 review as `general`
        scout = read(AGENTS, "option-scout.md")
        command = read(COMMANDS, "option-pipeline.md")
        self.assertNotIn("MODE T1 only: write one review", scout)
        self.assertNotIn("one `general` review", scout)
        self.assertIn("Write no review, in MODE T1 or MODE T2", scout)
        self.assertIn("`reviews` is always `[]`", scout)
        self.assertIn("ONE `option-reviewer` (an agent other than the scout)", re.sub(r"\s+", " ", command))
        self.assertIn("never by the scout", re.sub(r"\s+", " ", command))
        self.assertNotIn("scout returns candidates and one `general` review", command)
        self.assertNotIn("one `option-scout` dispatch (the combined scout+review)", command)

    def test_authors_no_self_audit_dispatch_text(self):
        # G13 / G39: every author registers its claims only via Agent -> claim-audit-dispatcher; the independent dispatcher and reviewers run the audit
        claude = read(REPO_FILES["CLAUDE.md"])
        self.assertIn("The author only registers: the independent dispatcher and its reviewers run the audit, never the author", claude)
        for stem in ALL_AUTHOR_CARDS:
            text = read(AGENTS, stem + ".md")
            self.assertIn("an author agent may launch only claim-audit-dispatcher", re.sub(r"\s+", " ", text), stem)
            self.assertIn("claim-audit-dispatcher", text, stem)          # the registration call stays allowed
            for bad in ("run the audit yourself", "launch the reviewers yourself", "you run the reviewers"):
                self.assertNotIn(bad, text, stem)
            fm, _ = frontmatter(text)
            self.assertIn("Agent", [t.strip() for t in fm["tools"].split(",")], stem)
        for stem in ("claim-reviewer", "task-done-audit", "option-scout", "option-reviewer"):
            fm, _ = frontmatter(read(AGENTS, stem + ".md"))
            self.assertNotIn("Agent", [t.strip() for t in fm["tools"].split(",")], stem)

    def test_all_author_cards_carry_author_return_without_deferral(self):
        # Every author has the Agent tool and carries the generated author-return block without deferring registration
        for stem in ALL_AUTHOR_CARDS:
            text = read(AGENTS, stem + ".md")
            self.assertNotIn("You have no Agent tool", text, stem)
            self.assertIn("<!-- claim-schema:begin author-return -->", text, stem)

    def test_headless_env_documented(self):
        claude = read(REPO_FILES["CLAUDE.md"])
        self.assertIn("`LAIATH_HEADLESS_GOAL` is a launcher variable, set by whoever starts `claude -p`, never in the `env` of `.claude/settings.json`", claude)
        settings = read(REPO_ROOT, ".claude", "settings.json")
        self.assertNotIn("LAIATH_HEADLESS_GOAL", settings, "the variable must never be set in settings env")

    # ---- wave 4, review round 1, group tx1 (rows 2, 3, 8) ------------------------------------------------------
    @staticmethod
    def flat(*parts):
        import glob
        p = os.path.join(*parts)
        chunks = [read(p)]
        if os.path.basename(p) == "option-pipeline-v2.md":
            mods = sorted(glob.glob(os.path.join(os.path.dirname(p), "modules", "option-pipeline-v2-*.md")))
            chunks.extend(read(m) for m in mods)
        return re.sub(r"\s+", " ", "\n\n".join(chunks))

    def test_r1_tx1_1_registration_call_cap_text_in_plan_claude_and_red_team(self):
        # one registration call holds at most `batch_cap` claim entries (the hook refuses a longer array), so every
        # text that tells an author how to register says "at most 3 claim entries" and that more claims take several calls
        cap = json.loads(read(HOOKS_DIR, "claim_schema.json"))["constants"]["batch_cap"]
        self.assertEqual(cap, 3, "the texts below say 3: a changed cap must change them")
        texts = {"CLAUDE.md": self.flat(REPO_ROOT, "CLAUDE.md"), "plan": self.flat(AGENTS, "plan.md"),
                 "red-team": self.flat(AGENTS, "red-team.md"), "debug": self.flat(AGENTS, "debug.md"),
                 "check": self.flat(AGENTS, "check.md")}
        self.assertIn("at most %d claim entries" % cap, texts["CLAUDE.md"])
        self.assertIn("several calls", texts["CLAUDE.md"])
        self.assertIn("at most %d claim entries" % cap, texts["plan"])
        self.assertIn("several calls", texts["plan"])
        for name, text in texts.items():
            if name != "CLAUDE.md":
                self.assertIn("at most `batch_cap` (%d) entries per file" % cap, text, name)
            self.assertNotIn("no count cap applies", text, name)
            self.assertNotIn("the one dispatcher call itself", text, name)
            self.assertNotIn("making the one `claim-audit-dispatcher` call", text, name)
        self.assertIn("(`batch_cap` in `.claude/hooks/claim_schema.json`; an author with more claims registers them in several calls)",
                      texts["CLAUDE.md"])                      # the claim scope bullet names the constant that owns the cap
        self.assertIn("CLAIMS-YAML: .laiath/tasks/<task>/claims/<agent>-<slug>.yaml", texts["CLAUDE.md"])
        self.assertNotIn("<JSON array of one batch of the claim entries of", texts["CLAUDE.md"])
        self.assertNotIn("with the one call `Agent(", texts["plan"])
        self.assertNotIn("one call with the JSON array of the entries", texts["red-team"])

    def test_r1_tx1_2_t1_independent_reviewer_named_in_all_six_places(self):
        # every text that names who returns the option set says: option-scout, then ONE independent option-reviewer at
        # T1 and three at T2. Six places: conduct tier line, conduct item 6, CLAUDE.md, the design copy of the conduct text, the
        # emitted hook hint and the design copy of the hint.
        conduct = json.loads(read(HOOKS_DIR, "_option_pipeline_conduct.json"))
        full = " ".join(" ".join(conduct["full"]).split())
        doc = self.flat(REPO_ROOT, "docs", "harness", "option-pipeline-v2.md")
        claude = self.flat(REPO_ROOT, "CLAUDE.md")
        hint = " ".join((LIB.auq_reason("lq-0123456789abcdef", "T1", [], 1, 1) + LIB._auq_steps("lq-0123456789abcdef", "T1", [])).split())
        tier = "T1: anything else: option-scout, then one independent option-reviewer"
        item6 = "option-scout, then one option-reviewer for T1 and three for T2, together return the option set"
        hint2 = "T1: option-scout, then one independent option-reviewer"
        hint4 = "the option-scout and the option-reviewer (one for T1, three for T2) return the option set"
        places = [("conduct tier line", full, tier), ("conduct item 6", full, item6),
                  ("CLAUDE.md", claude, "`option-scout`, then one `option-reviewer` for T1 and three for T2, together return the option set"),
                  ("design copy, tier line", doc, tier), ("design copy, item 6", doc, item6),
                  ("hook hint, step 2", hint, hint2), ("hook hint, step 4", hint, hint4),
                  ("design copy of the hint, step 2", doc, hint2), ("design copy of the hint, step 4", doc, hint4)]
        for name, text, phrase in places:
            self.assertIn(phrase, text, name)
        stale = ("one combined scout+review dispatch", "for T2, return the option set", "option-reviewer for T2",
                 "scout+review. T2: scout + 3 reviewers", "`option-reviewer` for T2, return")
        for name, text in (("conduct", full), ("CLAUDE.md", claude), ("design copy", doc), ("hook hint", hint)):
            for old in stale:
                self.assertNotIn(old, text, "%s still carries %r" % (name, old))
        command = self.flat(COMMANDS, "option-pipeline.md")
        self.assertNotIn("(and reviewers for T2)", command)
        self.assertNotIn("(the combined scout+review)", command)

    def test_t1_reviewer_direction_general_in_hint_agent_and_docs(self):
        # The T1 reviewer is dispatched with `DIRECTION: general` (RC5)
        # and no text says another direction; the command file owns the rule and the hint, the agent file and the design copy repeat it
        reviewer = self.flat(AGENTS, "option-reviewer.md")
        self.assertNotIn("Used for T2 decisions", reviewer)
        self.assertIn("Used for T1 decisions (one reviewer, after the scout) and T2 decisions (three in parallel)", reviewer)
        self.assertIn("`DIRECTION: general` (T1, one reviewer)", reviewer)
        self.assertIn("return `\"direction\": \"general\"`", reviewer)
        self.assertNotIn("At T1 the one reviewer is dispatched with `DIRECTION: feasibility`", reviewer)
        hint = " ".join((LIB.auq_reason("lq-0123456789abcdef", "T1", [], 1, 1) + LIB._auq_steps("lq-0123456789abcdef", "T1", [])).split())
        doc = self.flat(REPO_ROOT, "docs", "harness", "option-pipeline-v2.md")
        self.assertNotIn("recorded as general", hint)
        self.assertNotIn("DIRECTION: feasibility", hint)
        self.assertIn("option-reviewer (dispatched with DIRECTION: general)", hint)
        self.assertIn("option-reviewer, dispatched with DIRECTION: general; T2", hint)
        self.assertNotIn("accepts three directions only", doc)
        self.assertNotIn("recorded as general", doc)
        self.assertIn("dispatched with `DIRECTION: general`) writes one review, recorded with direction `general`", doc)
        self.assertIn("A fourth way to pass, the bypass path", doc)
        self.assertNotIn("and the claim-gate bypass subject", doc)
        self.assertNotIn("scout+review. T2: scout + 3 reviewers", doc)
        command = self.flat(COMMANDS, "option-pipeline.md")
        self.assertIn("`DIRECTION: general` plus the candidate set, and copy its returned review", command)
        self.assertNotIn("`DIRECTION: feasibility` plus the candidate set", command)
        for line in ("1. record.session_id = the session_id line of the conduct text.",
                     "2. record.tier = T1 (one reviewer) or T2 (three reviewers).",
                     "3. scout.agent_id = the agentId of the option-scout Agent result.",
                     "4. each review.agent_id = the agentId of its option-reviewer Agent result.",
                     "5. T1: one review with direction general; T2: feasibility, reversibility-blast, intent-scope.",
                     "6. synthesis.chosen = a candidate id = decide.py --chosen; then decide.py record ... --pipeline-ref <record_id>."):
            self.assertIn(line, read(COMMANDS, "option-pipeline.md"))
        # The dispatch hook accepts `general` for T1
        dispatch = read(HOOKS_DIR, "option-pipeline-dispatch.py")
        self.assertIn("DIRECTION: general|feasibility", dispatch)
        m = re.search(r"(?m)^DIRECTION_RE = .*$", dispatch)
        self.assertTrue(m)
        self.assertIn("general", m.group(0))
        # positive control: the unchanged T1 `general` review passes check_record
        gen = dict(json_blocks(read(AGENTS, "option-reviewer.md"))[0], direction="general")
        self.assertEqual(LIB.check_record(AgentFiles.skeleton_record({"scout": {"candidates": [
            {"id": "a", "summary": "take option a", "reversibility": "R0"}, {"id": "b", "summary": "take option b", "reversibility": "R0"}]},
            "reviews": [gen]})), [])

    def test_conditions_3_to_7_need_a_pipeline_ref_text(self):
        # decide.py refuses --section4-condition 3 to 7 without --pipeline-ref (SECTION4_NEEDS_REF) and
        # --no-pipeline-reason with it; the flags sentence of CLAUDE.md and the conduct text say so
        m = re.search(r"(?m)^SECTION4_NEEDS_REF = \(([\d, ]+)\)", read(REPO_ROOT, ".laiath", "scripts", "decide.py"))
        self.assertTrue(m)
        self.assertEqual(tuple(int(x) for x in m.group(1).split(",")), (3, 4, 5, 6, 7), "the texts below name conditions 3 to 7")
        conduct = " ".join(" ".join(json.loads(read(HOOKS_DIR, "_option_pipeline_conduct.json"))["full"]).split())
        self.assertIn("(a section 4 condition needs --pipeline-ref to a /laiath:option-pipeline record with synthesis.not_able_to_decide true, "
                      "tier T1 or T2; --no-pipeline-reason is refused for it)", conduct)
        claude = self.flat(REPO_ROOT, "CLAUDE.md")
        self.assertIn("(a section 4 condition 3-7 needs `--pipeline-ref` to a record with scout, reviewer and `synthesis.not_able_to_decide: true`, "
                      "tier T1 or T2; `--no-pipeline-reason` and T0 no longer apply to it, and a subagent returns the option set to main)", claude)
        v2 = self.flat(REPO_ROOT, "docs", "harness", "option-pipeline-v2.md")
        self.assertIn("every condition 3-7 needs `--pipeline-ref`", v2)
        self.assertIn("not_able_to_decide", self.flat(REPO_ROOT, ".claude", "commands", "laiath", "option-pipeline.md"))
        card = json.loads(read(HOOKS_DIR, "_rule_card.json"))
        rc8 = next(ln["text"] for ln in card["lines"] if ln["id"] == "RC8")
        self.assertIn("a section 4 one needs a pipeline record (scout, reviewer, not-able-to-decide)", rc8)
        self.assertLessEqual(len(rc8), 200)

    def test_r1_tx1_8_lint_set_covers_agents_command_workflow_and_scope_stage(self):
        # the ask-user and relay lint covers every agent file (scope.md included), the option-pipeline command, the
        # workflow and the scope-stage design; each new sentence is pinned
        files = {"agents/" + f: os.path.join(AGENTS, f) for f in sorted(os.listdir(AGENTS)) if f.endswith(".md")}
        self.assertIn("agents/scope.md", files)
        files["command option-pipeline.md"] = os.path.join(COMMANDS, "option-pipeline.md")
        files["workflow"] = os.path.join(REPO_ROOT, ".laiath", "workflow.md")
        files["scope-stage"] = os.path.join(REPO_ROOT, "docs", "harness", "scope-stage.md")
        for name, path in files.items():
            text = read(path)
            for m in re.finditer(r"ask-user(?! <d-id>| rules)", text):
                self.fail("%s: bare ask-user without <d-id>: ...%s..." % (name, text[max(0, m.start() - 40):m.end() + 40]))
            for old in ("relays the answer verbatim", "relayed verbatim", "normally authorization", "main relays a plan",
                        "interactive: main relays an ask-user", "headless has no such relay"):
                self.assertNotIn(old, text, "%s still carries the old relay text %r" % (name, old))
        claude = self.flat(REPO_ROOT, "CLAUDE.md")
        self.assertIn("plan decides each one through the option pipeline (`laiath:auto-decide`) in every run", claude)
        self.assertIn("only through the `ask-user <d-id>` rule of plan.md", self.flat(AGENTS, "scope.md"))
        workflow = self.flat(REPO_ROOT, ".laiath", "workflow.md")
        self.assertIn("plan decides each deferred item through the option pipeline (`laiath:auto-decide`) in every run", workflow)
        self.assertIn("main relays only such an item, asking with that d- id", workflow)
        self.assertIn("every other plan question is decided and recorded, never relayed", workflow)
        stage = self.flat(REPO_ROOT, "docs", "harness", "scope-stage.md")
        self.assertIn("in every run plan decides each deferred item through the option pipeline (`laiath:auto-decide`)", stage)
        self.assertIn("main relays only an item that carries such a d- id, asking with that id", stage)
        command = self.flat(COMMANDS, "option-pipeline.md")
        self.assertIn("only when the worker returned it as `ask-user <d-id>: <question>` with a valid escalation d- id", command)


if __name__ == "__main__":
    unittest.main(verbosity=2)
