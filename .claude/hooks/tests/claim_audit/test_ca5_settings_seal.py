#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
CA-5 tests (rows G12 matcher half, G35, G36, G37, G38 of the claim-audit fix task; carried notes N1 and N2): the claim-audit registrations in
`.claude/settings.json` and the promotion records.

 G12/N1 the hold and register-gate matchers list exactly the `author_agents` of `claim_schema.json` (every author type, red-team included)
 G35 the shipped settings carry none of the canary env variables, and the env block holds only the allowlisted names
 G36 one pending promotion record per registered slice (`claim_promotion.json`); a record that is not pending has every count filled
 G38 the seal key provisioner is the first hook of every SessionStart matcher that starts or continues a conversation
 N2 the agent texts and the README name the whole author list (no `plan`-and-`red-team`-only text)

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_ca5_settings_seal.py
    python3 .claude/hooks/tests/claim_audit/test_ca5_settings_seal.py -v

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
for _p in (HERE, TESTS_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

SETTINGS = os.path.join(REPO_ROOT, ".claude", "settings.json")
PROMOTION = os.path.join(HOOKS_DIR, "claim_promotion.json")      # the snapshot copy: a `.json` file of the hooks folder
PROVISIONER = "claim-seal-key-provision.py"
BYPASS_APPROVAL = "claim-bypass-approval.py"   # AskUserQuestion sibling that writes a user-approved kill-switch line; it gates no slice, so no promotion record
# HOOK-CHANGE-TRIAGE 2026-12-23: settings.json env gains CLAUDE_CODE_DISABLE_AGENT_PROGRESS_SUMMARIES (token saving: no per-subagent progress-summary model calls); failure was "['CLAUDE_CODE_DISABLE_AGENT_PROGRESS_SUMMARIES'] != []"; verdict: TEST-WRONG; evidence: .claude/settings.json env block (a UI flag, not a claim-gate switch; the CLAIM_* and canary checks stay); action: allowlist extended by that one name.
ENV_ALLOWLIST = {"GIT_CONFIG_COUNT", "GIT_CONFIG_KEY_0", "GIT_CONFIG_VALUE_0", "CLAUDE_CODE_DISABLE_AGENT_PROGRESS_SUMMARIES"}
CANARY_ENV = ("CLAIM_GATE_PROVE", "CLAIM_GATE_PROVE_UPDATE", "CLAIM_GATE_PROVE_REG_UPDATE", "CLAIM_ENFORCE_NULL_CHECK")
SESSION_SOURCES = ("startup", "resume", "clear", "compact")      # the sources that start or continue a conversation (a `fork` has no provisioner: see the CA-5 report)
SLICE_OF_UNOWNED_HOOK = {"claim-author-register-gate.py": "S3",   # no event of the schema names it as an owner: it is the second hook of slice S3 (the author stop)
                         "claim-handback-ledger.py": "S2"}         # the reader of the S2 verdict rows for main (UserPromptSubmit), no event of its own


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _hook_names(command):
    return re.findall(r"hooks/([\w.-]+\.py)", command)


def _registered(settings, event):
    """[(matcher, [hook script names in order])] of one event."""
    return [(m.get("matcher"), [n for h in m.get("hooks", []) for n in _hook_names(_reg_text(h))]) for m in settings["hooks"].get(event, [])]


class TestSettings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = _load(SETTINGS)
        cls.schema = _load(os.path.join(HOOKS_DIR, "claim_schema.json"))

    def matchers_of(self, hook):
        out = [m for ev in self.settings["hooks"] for (m, names) in _registered(self.settings, ev) if hook in names]
        self.assertTrue(out, "%s is not registered" % hook)
        return out

    def test_settings_matcher_covers_author_agents(self):
        """G12 and N1: the author list has one owner (`author_agents`); both stop hooks of an author type match exactly that list (anchored regex)."""
        want = set(self.schema["author_agents"])
        self.assertIn("red-team", want)
        for hook in ("claim-author-hold.py", "claim-author-register-gate.py"):
            for matcher in self.matchers_of(hook):
                m = re.fullmatch(r"\^\(([^()]+)\)\$", matcher)
                self.assertIsNotNone(m, "%s matcher %r is not anchored ^(...)$" % (hook, matcher))
                names = m.group(1).split("|")
                self.assertEqual(set(names), want, "%s matcher %r" % (hook, matcher))
                self.assertEqual(len(names), len(want), "%s matcher %r repeats a name" % (hook, matcher))

    def test_settings_no_canary_env(self):
        """G35: no canary switch is set in the shipped settings (a canary is set by a run, never shipped)."""
        env = self.settings.get("env", {})
        self.assertEqual([k for k in CANARY_ENV if k in env], [])
        self.assertEqual([k for k in env if k.startswith("CLAIM_")], [])

    def test_settings_env_allowlist(self):
        """G35: the env block holds only the allowlisted names."""
        self.assertEqual(sorted(set(self.settings.get("env", {})) - ENV_ALLOWLIST), [])

    def test_seal_key_provision_registered_first_in_every_session_start_source(self):
        """G38: the provisioner is registered once per source that starts or continues a conversation, and runs before any other hook of it."""
        got = {m: names for m, names in _registered(self.settings, "SessionStart")}
        for source in SESSION_SOURCES:
            self.assertIn(source, got, "no SessionStart matcher %r" % source)
            self.assertEqual(got[source][:1], [PROVISIONER], "%s: %s" % (source, got[source]))
            self.assertEqual(got[source].count(PROVISIONER), 1)
        for ev, ms in self.settings["hooks"].items():
            if ev != "SessionStart":
                self.assertTrue(all(PROVISIONER not in names for _, names in _registered(self.settings, ev)), ev)
        groups = {m.get("matcher"): m for m in self.settings["hooks"]["SessionStart"]}
        for source in SESSION_SOURCES:                  # the timeout is asserted on the provisioner entry of EVERY source group, not only the first
            first = groups[source]["hooks"][0]
            self.assertIn(PROVISIONER, _reg_text(first), source)
            self.assertIsInstance(first.get("timeout"), (int, float), source)
            self.assertGreater(first["timeout"], 0, source)


class TestSubagentStopRegistration(unittest.TestCase):
    """CA-5c: the option-pipeline stop hook is registered for SubagentStop; `combo_proved` says which tools."""

    # HOOK-CHANGE-TRIAGE 2026-12-10 stop-gate-rename: the Stop hook file is now stop-gate.py; failure was the old file name option-pipeline-stop.py; verdict: TEST-WRONG; evidence: .claude/hooks/stop-gate.py; action: file name only, expectations unchanged.
    OP_STOP = "stop-gate.py"

    @classmethod
    def setUpClass(cls):
        cls.settings = _load(SETTINGS)

    def test_r1_ca5c_1_subagent_stop_registers_option_pipeline_stop_once_without_matcher(self):
        groups = self.settings["hooks"]["SubagentStop"]
        names = [n for g in groups for h in g["hooks"] for n in _hook_names(_reg_text(h))]
        self.assertEqual(names.count(self.OP_STOP), 1, names)
        entry = next(g for g in groups if any(self.OP_STOP in _reg_text(h) for h in g["hooks"]))      # its position has no meaning: hooks of one event run in parallel
        self.assertNotIn("matcher", entry)                                               # option A: every subagent type
        stop_hooks = [h for g in self.settings["hooks"]["Stop"] for h in g["hooks"] if self.OP_STOP in _reg_text(h)]
        self.assertEqual(len(stop_hooks), 1)
        self.assertEqual(entry["hooks"], stop_hooks)                                      # the same command and the same timeout as its Stop entry

    def test_r2_ca5r2_3_combo_proved_docstring_names_the_listed_tools(self):
        """the docstring of `combo_proved` names the tool list of `deny_delivery_proved`, not `Agent` or `Skill` only."""
        if HOOKS_DIR not in sys.path:
            sys.path.insert(0, HOOKS_DIR)
        import _claim_schema as S
        doc = S.combo_proved.__doc__
        self.assertIn("deny_delivery_proved", doc)
        self.assertIn("Bash", doc)
        self.assertNotIn("S1 enforces only these combinations", doc)
        listed = {c.partition(":")[2] for c in S.schema()["deny_delivery_proved"]}
        self.assertEqual([t for t in sorted(listed) if t not in doc], [], "the docstring omits a listed tool")


class TestPromotion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.settings = _load(SETTINGS)
        cls.schema = _load(os.path.join(HOOKS_DIR, "claim_schema.json"))
        cls.promo = _load(PROMOTION)
        cls.records = {r["slice"]: r for r in cls.promo["records"]}

    def registered_claim_hooks(self):
        names = set()
        for ev in self.settings["hooks"]:
            for _, ns in _registered(self.settings, ev):
                names.update(n for n in ns if n.startswith("claim-") and n not in (PROVISIONER, BYPASS_APPROVAL))
        return names

    def test_registered_slice_has_promotion_record(self):
        """G36: every registered claim hook is in exactly one slice record; every slice that owns an event of the schema has a record naming its hook;
 a record names no hook that is not registered; a pending record has no count; a record that is not pending has every count filled."""
        self.assertEqual(len(self.records), len(self.promo["records"]), "a slice has two records")
        listed = [h for r in self.promo["records"] for h in r["hooks"]]
        self.assertEqual(sorted(listed), sorted(set(listed)), "a hook is in two records")
        self.assertEqual(set(listed), self.registered_claim_hooks())
        for owner in set(self.schema["events"].values()):
            hook, _, sl = owner.partition(":")
            if hook.startswith("claim-"):
                self.assertIn(sl, self.records, owner)
                self.assertIn(hook + ".py", self.records[sl]["hooks"], owner)
        for hook, sl in SLICE_OF_UNOWNED_HOOK.items():
            self.assertIn(hook, self.records[sl]["hooks"])
        self.assertTrue(set(self.records) <= set(self.schema["slice_ids"]), self.records.keys())
        for sl, r in self.records.items():
            self.assertIn(r["status"], self.promo["statuses"], sl)
            self.assertEqual(set(r["window"]), {"claims", "sessions"}, sl)
            if r["status"] == "pending":
                self.assertEqual([k for k, v in r["counts"].items() if v is not None], [], "%s: a pending record holds a count" % sl)
            else:
                self.assertTrue(all(v is not None for v in r["counts"].values()) and all(v is not None for v in r["window"].values()), sl)

    def test_promotion_counts_are_the_funnel_criteria_of_the_slice(self):
        """G36: the count names of a record are the criteria `claim_funnel.py` computes for that slice (CRITERIA and LATER), no more and no fewer."""
        sys.path.insert(0, os.path.join(REPO_ROOT, ".laiath", "scripts"))
        import claim_funnel as CF
        want = {}
        for name, spec in CF.CRITERIA.items():
            want.setdefault(spec[2], set()).add(name)
        for name, spec in CF.LATER.items():
            want.setdefault(spec[1], set()).add(name)
        for sl, r in self.records.items():
            self.assertEqual(set(r["counts"]), want.get(sl, set()), sl)


class TestAuthorTexts(unittest.TestCase):
    def test_agent_texts_list_the_full_author_list(self):
        """N2: no author card says registration is optional or limited to `plan` and `red-team`, and each carries the
 generated `author-register` block with `claim_role: author`; `CLAUDE.md` names every `author_agents` type."""
        authors = _load(os.path.join(HOOKS_DIR, "claim_schema.json"))["author_agents"]
        for must in ("debug.md", "check.md"):
            self.assertTrue(any(f"{a}.md" == must for a in authors), must)
        for a in authors:
            rel = f".claude/agents/{a}.md"
            with open(os.path.join(REPO_ROOT, rel), encoding="utf-8") as f:
                text = f.read()
            self.assertNotIn("Registering claims is optional", text, rel)
            self.assertNotIn("do not register claims", text, rel)                      # CA-5b item 7: kernel-design-impl said it registers none
            self.assertNotIn("only `plan` and `red-team` must", text, rel)
            self.assertIn("claim_role: author", text, rel)
            self.assertIn("<!-- claim-schema:begin author-register -->", text, rel)
        with open(os.path.join(REPO_ROOT, "CLAUDE.md"), encoding="utf-8") as f:
            claude = f.read()
        i = claude.index("Claim scope (canon:")
        self.assertEqual([a for a in authors if "`%s`" % a not in claude[i:i + 700]], [], "CLAUDE.md")
        # the README half (the row of the register gate names every author type) lives in test_claim_step_gate.py: the snapshot holds no README
        # and only that file may read the live one (meta/test_runner_manifest.py allowlist)


def _reg_text(h):
    """Command plus args of one settings.json registration: the merge of the claim-audit and option-pipeline series into the
 exec-form series registers every hook as `"command": "python"` with `"args": ["-I", "-S", "<hook path>"]`."""
    return " ".join([h.get("command", "")] + [str(a) for a in h.get("args", [])])


if __name__ == "__main__":
    unittest.main()
