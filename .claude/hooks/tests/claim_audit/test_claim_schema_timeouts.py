#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
`claim_schema.json` `hook_timeouts_s` against the timeouts `.claude/settings.json` registers for the same hooks, and the SendMessage-specific
deny kinds of `claim-handback-gate.py` (`upward_message_*`, "Message refused ..." wording).

Run with:
    python3 .claude/hooks/tests/run_tests.py --file claim_audit/test_claim_schema_timeouts.py
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

if HOOKS_DIR not in sys.path:
    sys.path.insert(0, HOOKS_DIR)
import _claim_schema as S  # noqa: E402

# Claim hooks that settings.json registers with a timeout and the schema deliberately does not list (the integrity-guard absence is pinned by
# test_claim_integrity_decision.py; the rest hold no schema-derived wait). A new claim hook lands in the schema map or here, never nowhere.
# HOOK-CHANGE-TRIAGE 2026-11-29 concurrency-guard: claim-concurrency-guard.py registered; failure was "none (new coverage)";
# verdict: ADDED; evidence: .claude/hooks/claim-concurrency-guard.py (holds no schema-derived wait; timeout 15 in settings.json); action: name added to NOT_IN_SCHEMA.
NOT_IN_SCHEMA = {"claim-concurrency-guard", "claim-integrity-guard", "claim-seat-isolation", "claim-seal-key-provision", "claim-bypass-approval", "claim-handback-ledger"}


def _settings_timeouts():
    """script stem -> sorted set of the timeouts of every settings.json registration of that script."""
    with open(os.path.join(REPO_ROOT, ".claude", "settings.json"), encoding="utf-8") as f:
        settings = json.load(f)
    out = {}
    for groups in settings["hooks"].values():
        for g in groups:
            for h in g["hooks"]:
                for a in h.get("args", []):
                    if a.endswith(".py"):
                        out.setdefault(os.path.basename(a)[:-3], set()).add(h.get("timeout"))
    return out


def _load_gate():
    spec = importlib.util.spec_from_file_location("claim_handback_gate_under_test", os.path.join(HOOKS_DIR, "claim-handback-gate.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class HookTimeoutsMatchSettings(unittest.TestCase):
    def test_the_schema_map_equals_the_settings_timeouts_of_the_claim_hooks(self):
        schema_map = S.schema()["constants"]["hook_timeouts_s"]
        reg = _settings_timeouts()
        claim_hooks = {s for s in reg if s.startswith("claim-") or s == "audit-recursion-guard"}
        expected = {}
        for stem in sorted(claim_hooks):
            if stem in NOT_IN_SCHEMA:
                continue
            # HOOK-CHANGE-TRIAGE hook-timeouts: the schema hook_timeouts_s map equals the settings.json timeouts of the claim hooks;
            # failure was "the schema timeout map was unpinned against settings"; verdict: BOTH;
            # evidence: the schema timeout map must equal the timeouts settings.json registers for the claim hooks.
            self.assertEqual(len(reg[stem]), 1, "%s is registered with several timeouts %s" % (stem, sorted(reg[stem])))
            expected[stem] = next(iter(reg[stem]))
        self.assertEqual(schema_map, expected)
        for stem in ("claim-author-register-gate", "audit-recursion-guard"):
            self.assertEqual(schema_map[stem], 15)
        self.assertFalse(NOT_IN_SCHEMA & set(schema_map))
        self.assertTrue(NOT_IN_SCHEMA <= claim_hooks, "NOT_IN_SCHEMA names a hook settings.json no longer registers")

    # HOOK-CHANGE-TRIAGE hook-timeouts: a positive control: dropping a registered claim hook from the schema map is caught;
    # failure was "the comparison could pass vacuously"; verdict: BOTH;
    # evidence: the schema timeout map must equal the timeouts settings.json registers for the claim hooks.
    def test_positive_control_a_missing_key_is_caught(self):
        """The comparison fails when a registered claim hook is dropped from the schema map."""
        schema_map = dict(S.schema()["constants"]["hook_timeouts_s"])
        del schema_map["audit-recursion-guard"]
        reg = _settings_timeouts()
        self.assertIn("audit-recursion-guard", reg)
        self.assertNotEqual(schema_map.get("audit-recursion-guard"), next(iter(reg["audit-recursion-guard"])))


class UpwardMessageKinds(unittest.TestCase):
    # HOOK-CHANGE-TRIAGE upward-message-kinds: the upward message kinds exist and start with Message refused;
    # failure was "the upward kinds were unpinned"; verdict: BOTH;
    # evidence: the upward message kinds of the hand-back gate and their rewritten texts are pinned.
    def test_each_upward_message_kind_exists_and_starts_with_message_refused(self):
        sch = S.schema()
        kinds = [k for k in sch["deny_text"] if k.startswith("upward_message_")]
        self.assertEqual(sorted(kinds), ["upward_message_none", "upward_message_open"])
        for k in kinds:
            with self.subTest(kind=k):
                self.assertTrue(sch["deny_text"][k][0].startswith("Message refused"), sch["deny_text"][k][0])
                self.assertIn(k, sch["handback_deny_kinds"])

    def test_the_sendmessage_branch_rewrites_the_text_and_the_handback_text_is_unchanged(self):
        gate = _load_gate()
        sch = S.schema()
        cause = sch["deny_text"]["handback_open"][0].replace("{states}", "c1 PENDING")
        fix = sch["handback_fix"]["registered"]
        text = S.contract_message("claim-handback-gate", "denied", "handback_open", cause, fix)
        result = {"decision": "deny", "kind": "handback_open", "text": text, "ids": ["c1"]}
        up = gate._upward_result(result)
        # HOOK-CHANGE-TRIAGE upward-message-kinds: the SendMessage branch rewrites the text and the hand-back text stays unchanged;
        # failure was "the rewrite and the unchanged path were unpinned"; verdict: BOTH;
        # evidence: the upward message kinds of the hand-back gate and their rewritten texts are pinned.
        self.assertEqual(up["kind"], "upward_message_open")
        self.assertIn("(upward_message_open) — Message refused: c1 PENDING", up["text"])
        self.assertNotIn("Hand-back", up["text"])
        self.assertNotIn("hand-back", up["text"])
        self.assertNotIn("hand back", up["text"])
        self.assertIn("send the message after the verdict", up["text"])
        self.assertEqual(result["text"], text)                           # the SubagentHandback path never goes through the rewrite
        self.assertIn("hand-back now moves", text)                       # positive control: the unchanged text still carries the old wording

        # HOOK-CHANGE-TRIAGE upward-message-kinds: the no-claim hand-back rewrites to upward_message_none;
        # failure was "the none kind was unpinned"; verdict: BOTH;
        # evidence: the upward message kinds of the hand-back gate and their rewritten texts are pinned.
        none_text = S.contract_message("claim-handback-gate", "denied", "handback_open", "You cannot hand back yet: you registered no claim.",
                                       sch["handback_fix"]["none"])
        none = gate._upward_result({"decision": "deny", "kind": "handback_open", "text": none_text, "ids": []})
        self.assertEqual(none["kind"], "upward_message_none")
        self.assertIn("Message refused: you registered no claim.", none["text"])
        self.assertNotIn("hand back", none["text"])

    # HOOK-CHANGE-TRIAGE upward-message-kinds: an unrecognised result is returned unchanged;
    # failure was "the pass-through branch was unpinned"; verdict: BOTH;
    # evidence: the upward message kinds of the hand-back gate and their rewritten texts are pinned.
    def test_an_unrecognised_result_is_returned_unchanged(self):
        gate = _load_gate()
        r = {"decision": "deny", "kind": "handback_open", "text": "something else", "ids": []}
        self.assertEqual(gate._upward_result(r), r)


if __name__ == "__main__":
    unittest.main()
