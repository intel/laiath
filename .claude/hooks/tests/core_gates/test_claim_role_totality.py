#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Role totality tests (R50, canon clause 6): claim_role membership, derived tools/launch limits, and list parity.

Run with:
    python3 .claude/hooks/tests/core_gates/test_claim_role_totality.py -v
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_claim_role_totality.py
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
import tempfile
import unittest

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT, load_hook  # noqa: E402

AGENTS_DIR = os.path.join(REPO_ROOT, ".claude", "agents")
CANON_PATH = os.path.join(REPO_ROOT, "docs", "harness", "claim-authoring-unified.md")
SCHEMA_PATH = os.path.join(HOOKS_DIR, "claim_schema.json")

EXPECTED_ROLES = frozenset({
    "author",
    "executor",
    "lite-plan",
    "claim-dispatch",
    "claim-review",
    "task-audit",
    "option",
})
LAUNCH_TARGETS = ("claim-audit-dispatcher", "claim-reviewer", "implement", "option-scout")
_FALLBACK_ROLE_RE = re.compile(r"^\s*<!--\s*claim_role:\s*([A-Za-z0-9_-]+)\s*-->\s*$")


def _load_canon() -> dict:
    with open(CANON_PATH, encoding="utf-8") as fh:
        text = fh.read()
    m = re.search(r"```yaml\n(.*?)\n```", text, re.S)
    if not m:
        raise AssertionError("missing yaml canon block in docs/harness/claim-authoring-unified.md")
    data = yaml.safe_load(m.group(1))
    if not isinstance(data, dict) or not isinstance(data.get("canon"), dict):
        raise AssertionError("invalid canon yaml mapping in docs/harness/claim-authoring-unified.md")
    return data["canon"]


def _load_schema() -> dict:
    with open(SCHEMA_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def _parse_tools(raw_tools) -> tuple[str, set[str]]:
    if isinstance(raw_tools, str):
        tools_line = raw_tools.strip()
        tools_set = {t.strip() for t in tools_line.split(",") if t.strip()}
        return tools_line, tools_set
    if isinstance(raw_tools, list):
        items = [str(t).strip() for t in raw_tools if str(t).strip()]
        return ", ".join(items), set(items)
    return "", set()


def _parse_card(path: str) -> dict:
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    if not text.startswith("---\n"):
        raise AssertionError(f"{os.path.basename(path)}: missing YAML front matter")
    end = text.find("\n---\n", 4)
    if end == -1:
        if text.rstrip().endswith("\n---"):
            end = text.rfind("\n---")
        else:
            raise AssertionError(f"{os.path.basename(path)}: unterminated YAML front matter")
    fm = yaml.safe_load(text[4:end]) or {}
    if not isinstance(fm, dict):
        raise AssertionError(f"{os.path.basename(path)}: front matter is not a mapping")

    # Role is read ONLY from claim_role (or the R-ROLE-FM fallback comment); never inferred from tools.
    claim_role = fm.get("claim_role")
    if isinstance(claim_role, str):
        claim_role = claim_role.strip() or None
    else:
        claim_role = None
    if claim_role is None:
        body = text[end + 5:]
        for line in body.splitlines():
            if not line.strip():
                continue
            m = _FALLBACK_ROLE_RE.match(line)
            if m:
                claim_role = m.group(1)
            break

    tools_line, tools_set = _parse_tools(fm.get("tools"))
    filename = os.path.basename(path)
    stem, _ = os.path.splitext(filename)
    return {
        "path": path,
        "file": filename,
        "stem": stem,
        "name": fm.get("name"),
        "claim_role": claim_role,
        "tools_line": tools_line,
        "tools_set": tools_set,
    }


def _load_cards(agents_dir: str) -> list[dict]:
    paths = sorted(glob.glob(os.path.join(agents_dir, "*.md")))
    return [_parse_card(p) for p in paths]


def _validate_card_roles(cards: list[dict], valid_roles: set[str] | frozenset[str]) -> list[str]:
    errors = []
    for card in cards:
        role = card["claim_role"]
        if not role:
            errors.append(
                f"{card['file']}: missing claim_role (canon clause 6: no default; never infer role from tools)"
            )
        elif role not in valid_roles:
            errors.append(
                f"{card['file']}: unknown claim_role {role!r}, expected one of {sorted(valid_roles)} (canon clause 6)"
            )
        if card["name"] != card["stem"]:
            errors.append(
                f"{card['file']}: front-matter name {card['name']!r} does not match file stem {card['stem']!r} (canon clause 6)"
            )
    return errors


def _validate_card_tools(cards: list[dict], claim_roles: dict) -> list[str]:
    errors = []
    for card in cards:
        role = card["claim_role"]
        if role not in claim_roles:
            errors.append(f"{card['file']}: cannot validate tools without valid claim_role (canon clause 6)")
            continue
        spec = claim_roles[role]
        tools_set = card["tools_set"]
        tools_line = card["tools_line"]

        agent_req = spec.get("agent")
        if agent_req == "required" and "Agent" not in tools_set:
            errors.append(
                f"{card['file']} (role={role}): add Agent to the tools line ({tools_line!r}) per canon clause 6"
            )
        elif agent_req == "absent" and "Agent" in tools_set:
            errors.append(
                f"{card['file']} (role={role}): remove Agent from the tools line ({tools_line!r}) per canon clause 6"
            )

        write_req = spec.get("write")
        if write_req == "required" and "Write" not in tools_set:
            errors.append(
                f"{card['file']} (role={role}): add Write to the tools line ({tools_line!r}) per canon clause 6"
            )
        elif write_req == "absent" and "Write" in tools_set:
            errors.append(
                f"{card['file']} (role={role}): remove Write from the tools line ({tools_line!r}) per canon clause 6"
            )
    return errors


class ClaimRoleTotalityTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.canon = _load_canon()
        cls.claim_roles = cls.canon["claim_roles"]
        cls.cards = _load_cards(AGENTS_DIR)
        cls.schema = _load_schema()
        cls.guard = load_hook("audit-recursion-guard.py")

    def test_every_card_has_valid_claim_role(self):
        self.assertEqual(set(self.claim_roles), EXPECTED_ROLES)
        # HOOK-CHANGE-TRIAGE 2026-12-23: the executor card (.claude/agents/executor.md) is a new top-level agent card; failure was "19 != 18"; verdict: TEST-WRONG; evidence: .claude/agents/executor.md, claim_schema.json agent list; action: expected card count 18 -> 19.
        self.assertEqual(
            len(self.cards),
            19,
            f"expected 19 top-level agent cards in {AGENTS_DIR}, got {len(self.cards)}: {[c['file'] for c in self.cards]}",
        )
        errors = _validate_card_roles(self.cards, EXPECTED_ROLES)
        self.assertEqual(errors, [], "\n".join(errors))

    def test_tools_derived_from_role(self):
        errors = _validate_card_tools(self.cards, self.claim_roles)
        self.assertEqual(errors, [], "\n".join(errors))

    def test_launch_limits_derived_from_role(self):
        for card in self.cards:
            role = card["claim_role"]
            allowed_targets = set(self.claim_roles[role]["launches"])
            for target in LAUNCH_TARGETS:
                with self.subTest(card=card["stem"], role=role, target=target):
                    payload = {
                        "tool_name": "Agent",
                        "tool_input": {"subagent_type": target, "prompt": "x"},
                        "agent_type": card["name"],
                        "agent_id": "sub-1",
                    }
                    res = self.guard.decide(payload)
                    expected = target in allowed_targets
                    self.assertEqual(
                        res.get("decision") == "allow",
                        expected,
                        f"{card['file']} (role={role}) -> {target}: got {res.get('decision')!r}, "
                        f"expected allow={expected} per canon clause 6",
                    )

    def test_role_sets_equal_lists(self):
        by_role: dict[str, set[str]] = {r: set() for r in EXPECTED_ROLES}
        for card in self.cards:
            by_role[card["claim_role"]].add(card["stem"])

        schema_authors = self.schema["author_agents"]
        canon_authors = self.canon["author_agents"]
        self.assertEqual(len(schema_authors), len(set(schema_authors)), "duplicate in schema author_agents")
        self.assertEqual(len(canon_authors), len(set(canon_authors)), "duplicate in canon author_agents")
        self.assertEqual(by_role["author"], set(schema_authors), "author cards != schema author_agents (canon clause 6)")
        self.assertEqual(by_role["author"], set(canon_authors), "author cards != canon author_agents (canon clause 6)")

        schema_audit = self.schema["audit_agents"]
        self.assertEqual(len(schema_audit), len(set(schema_audit)), "duplicate in schema audit_agents")
        self.assertEqual(
            by_role["claim-dispatch"] | by_role["claim-review"],
            set(schema_audit),
            "claim-dispatch + claim-review cards != schema audit_agents (canon clause 6)",
        )

        self.assertEqual(
            by_role["claim-dispatch"] | by_role["claim-review"] | by_role["task-audit"],
            set(self.guard.AUDIT_ROLES),
            "claim-dispatch + claim-review + task-audit cards != guard AUDIT_ROLES (canon clause 6)",
        )

        dispatch_map = self.canon["dispatch"]
        for role, spec in self.claim_roles.items():
            members = spec["members"]
            self.assertEqual(len(members), len(set(members)), f"duplicate in canon claim_roles.{role}.members")
            self.assertEqual(by_role[role], set(members), f"cards for role {role!r} != canon claim_roles.{role}.members")
            self.assertEqual(list(spec["launches"]), list(dispatch_map[role]), f"canon dispatch.{role} != claim_roles.{role}.launches")

    def test_role_never_inferred_from_tools(self):
        with tempfile.TemporaryDirectory(prefix="role-totality-") as tmpdir:
            exec_path = os.path.join(tmpdir, "fake-exec.md")
            with open(exec_path, "w", encoding="utf-8") as fh:
                fh.write("---\nname: fake-exec\nclaim_role: executor\ntools: Read, Write, Agent\n---\n# Fake\n")

            missing_path = os.path.join(tmpdir, "fake-missing.md")
            with open(missing_path, "w", encoding="utf-8") as fh:
                fh.write("---\nname: fake-missing\ntools: Read, Write, Agent\n---\n# Fake\n")

            exec_card = _parse_card(exec_path)
            self.assertEqual(_validate_card_roles([exec_card], EXPECTED_ROLES), [])
            exec_tool_errors = _validate_card_tools([exec_card], self.claim_roles)
            self.assertEqual(len(exec_tool_errors), 1, exec_tool_errors)
            self.assertIn("remove Agent from the tools line", exec_tool_errors[0])
            self.assertIn("fake-exec.md", exec_tool_errors[0])
            self.assertIn("Read, Write, Agent", exec_tool_errors[0])
            self.assertIn("canon clause 6", exec_tool_errors[0])

            missing_card = _parse_card(missing_path)
            missing_role_errors = _validate_card_roles([missing_card], EXPECTED_ROLES)
            self.assertEqual(len(missing_role_errors), 1, missing_role_errors)
            self.assertIn("missing claim_role", missing_role_errors[0])
            self.assertIn("fake-missing.md", missing_role_errors[0])
            self.assertIn("canon clause 6", missing_role_errors[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
