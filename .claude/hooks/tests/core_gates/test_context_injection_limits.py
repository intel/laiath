#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Regression suite for SID-010 context-injection size limits and context_size_guard.py.

Covers:
- Live repository compliance across C-CI01..C-CI10 and SID-010 self-checks C-CIS01..C-CIS04
- Negative fixtures proving every check C-CI01..C-CI10 exits 1 when violated
- Descriptive exemption for docs/standards/hook-script-programming-standard.md in C-CI06
- Progressive-disclosure exemption for skills/**/references/*.md in C-CI09

Run with:
    python3 .claude/hooks/tests/core_gates/test_context_injection_limits.py -v
    python3 .claude/hooks/tests/run_tests.py --file core_gates/test_context_injection_limits.py

No external dependencies -- stdlib only.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS_DIR = os.path.dirname(HERE)
if TESTS_DIR not in sys.path:
    sys.path.insert(0, TESTS_DIR)

from _hookharness import HOOKS_DIR, REPO_ROOT  # noqa: E402

GUARD_SCRIPT = Path(REPO_ROOT) / ".laiath" / "scripts" / "context_size_guard.py"


def _load_guard_module():
    spec = importlib.util.spec_from_file_location("_test_guard_mod", GUARD_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


GUARD = _load_guard_module()


def _make_minimal_compliant_repo(tmp: str) -> Path:
    """Construct a fast, self-contained compliant synthetic repo root under tmp."""
    root = Path(tmp) / "repo"
    hooks = root / ".claude" / "hooks"
    rules = root / ".claude" / "rules"
    agents = root / ".claude" / "agents"
    cmds = root / ".claude" / "commands" / "laiath"
    laiath_scripts = root / ".laiath" / "scripts"
    skills_demo = root / "skills" / "demo"
    docs_std = root / "docs" / "standards"
    docs_arch = root / "docs" / "architecture"
    for d in (hooks, rules, agents, cmds, laiath_scripts, skills_demo, docs_std, docs_arch):
        d.mkdir(parents=True, exist_ok=True)

    (root / "CLAUDE.md").write_text(
        "# Kernel Instructions\n\nKeep root instructions concise.\n",
        encoding="utf-8",
    )
    (root / "AGENTS.md").write_text("# Agents\n\nSee CLAUDE.md.\n", encoding="utf-8")
    (hooks / "AGENTS.md").write_text("# Hook Agents\n\nBounded hooks.\n", encoding="utf-8")
    (rules / "core.md").write_text("# Core Rule\n\nModular rule fragment.\n", encoding="utf-8")

    for name in (
        "claim-reviewer",
        "claim-audit-dispatcher",
        "option-scout",
        "option-reviewer",
        "runner",
        "executor",
        "kernel-implement",
    ):
        (agents / f"{name}.md").write_text(
            f"---\nname: {name}\ndescription: Bounded leaf agent for {name}.\n"
            "omitClaudeMd: true\n---\n\n# Leaf Agent\n",
            encoding="utf-8",
        )
    (agents / "plan.md").write_text(
        "---\nname: plan\ndescription: Orchestrated planning agent.\n---\n\n# Plan\n",
        encoding="utf-8",
    )

    (skills_demo / "SKILL.md").write_text(
        "---\nname: demo\ndescription: Concise skill description for testing.\n---\n\n# Demo\n",
        encoding="utf-8",
    )
    (cmds / "start.md").write_text(
        "---\ndescription: Start workflow session.\n---\n\n# Start\n",
        encoding="utf-8",
    )
    (docs_std / "sample-standard.md").write_text(
        "---\nstandard_id: SID-999\nname: sample\ndescription: Sample.\n"
        "load_conditions: Sample.\n---\n\n# Sample\n",
        encoding="utf-8",
    )

    settings = {
        "hooks": {
            "SessionStart": [
                {
                    "matcher": m,
                    "hooks": [
                        {"type": "command", "command": "python", "args": [f".claude/hooks/{h}"]}
                        for h in (
                            [
                                "session-start.py",
                                "inject-workflow-context.py",
                                "inject-guidelines-context.py",
                                "option-pipeline-conduct.py",
                            ]
                            + (["inject-subtasks-ledger.py"] if m == "compact" else [])
                        )
                    ],
                }
                for m in ("startup", "clear", "compact")
            ],
            "PostToolUse": [
                {
                    "matcher": "Write|Edit|MultiEdit",
                    "hooks": [
                        {
                            "type": "command",
                            "command": "python",
                            "args": [".claude/hooks/check-doc-tier.py"],
                        }
                    ],
                }
            ],
        }
    }
    (root / ".claude" / "settings.json").write_text(json.dumps(settings), encoding="utf-8")

    stub_hook = (
        "import json\n"
        "MAX_CHARS = 8500\n"
        'print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", '
        '"additionalContext": "ok"}}))\n'
    )
    for hname in GUARD.SESSION_START_INJECTORS:
        (hooks / hname).write_text(stub_hook, encoding="utf-8")

    (hooks / "check-doc-tier.py").write_text(
        "import json\n"
        'print(json.dumps({"hookSpecificOutput": {"hookEventName": "PostToolUse", '
        '"additionalContext": "Doc-tier warning"}}))\n',
        encoding="utf-8",
    )

    (root / ".laiath" / "workflow.md").write_text(
        "# Workflow\n\n## Core Rules\n\nKeep slices compact.\n",
        encoding="utf-8",
    )
    (root / ".laiath" / "context-types.json").write_text(
        json.dumps({"types": {"general": {"headings": ["Core Rules"]}}}),
        encoding="utf-8",
    )
    (laiath_scripts / "context_load.py").write_text(
        "def render(type_, state_dir=None, types_path=None):\n"
        "    return '## Core Rules\\nKeep slices compact.\\n'\n",
        encoding="utf-8",
    )
    return root


class ContextInjectionLimitsTests(unittest.TestCase):
    def test_live_repo_passes_all_ten_checks(self):
        proc = subprocess.run(
            [
                sys.executable,
                str(GUARD_SCRIPT),
                "--root",
                str(REPO_ROOT),
                "--hooks-dir",
                str(HOOKS_DIR),
                "--json",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=180,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stdout={proc.stdout}\nstderr={proc.stderr}")
        report = json.loads(proc.stdout)
        self.assertTrue(report["ok"], msg=json.dumps(report["violations"], indent=2))
        for idx in range(1, 11):
            cid = f"C-CI{idx:02d}"
            self.assertIn(cid, report["checks"])
            self.assertTrue(report["checks"][cid]["ok"], msg=f"{cid} failed: {report['checks'][cid]}")

    def test_sid_010_standard_self_checks(self):
        std_path = Path(REPO_ROOT) / "docs" / "standards" / "context-injection-size-standard.md"
        idx_path = Path(REPO_ROOT) / "docs" / "standards" / "INDEX.md"
        self.assertTrue(std_path.is_file())
        text = std_path.read_text(encoding="utf-8")

        # C-CIS01: exact 4-key frontmatter and INDEX.md registration
        fm = GUARD.parse_frontmatter(text)
        self.assertIsNotNone(fm)
        self.assertEqual(
            set(fm.keys()),
            {"standard_id", "name", "description", "load_conditions"},
        )
        self.assertEqual(fm["standard_id"], "SID-010")
        self.assertIn("SID-010", idx_path.read_text(encoding="utf-8"))

        # C-CIS02: required headings in canonical order
        headings = [ln.strip() for ln in text.splitlines() if ln.startswith("## ")]
        expected_prefixes = [
            "## § 0",
            "## § 1",
            "## § 2",
            "## § 3",
            "## § 4",
            "## § 5",
            "## § 6",
            "## §C",
            "## §P",
            "## §R",
            "## §F",
            "## §E",
            "## §Z",
            "## §V",
        ]
        self.assertEqual(len(headings), len(expected_prefixes))
        for actual, prefix in zip(headings, expected_prefixes):
            self.assertTrue(actual.startswith(prefix), msg=f"{actual!r} != {prefix!r}")

        # C-CIS03: opening CRITICAL-GATE verbatim equal to §Z block
        after_h1 = text.split("# Context Injection Size Standard\n\n", 1)[1]
        opening_gate = after_h1.split("\n\n> [!IMPORTANT]", 1)[0].strip()
        closing_sec = text.split("## §Z — Closing Gate Digest\n\n", 1)[1]
        closing_gate = closing_sec.split("\n\n______________________________________________________________________", 1)[0].strip()
        self.assertEqual(opening_gate, closing_gate)

        # C-CIS04: < 500 chars/line and <= 90,000 bytes
        self.assertLessEqual(std_path.stat().st_size, 90000)
        for line in text.splitlines():
            self.assertLess(len(line), 500)

    def test_synthetic_baseline_passes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_minimal_compliant_repo(tmp)
            report = GUARD.run_all_checks(root)
            self.assertTrue(report["ok"], msg=json.dumps(report["violations"], indent=2))

    def test_c_ci01_negative_oversized_hook_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_minimal_compliant_repo(tmp)
            (root / ".claude" / "hooks" / "session-start.py").write_text(
                "import json\n"
                'print(json.dumps({"hookSpecificOutput": {"hookEventName": "SessionStart", '
                '"additionalContext": "x" * 9001}}))\n',
                encoding="utf-8",
            )
            report = GUARD.run_all_checks(root)
            self.assertFalse(report["ok"])
            self.assertFalse(report["checks"]["C-CI01"]["ok"])

    def test_c_ci02_negative_full_true_and_oversized_slice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_minimal_compliant_repo(tmp)
            (root / ".laiath" / "context-types.json").write_text(
                json.dumps({"types": {"general": {"full": True}}}),
                encoding="utf-8",
            )
            (root / ".laiath" / "scripts" / "context_load.py").write_text(
                "def render(type_, state_dir=None, types_path=None):\n"
                "    return 'w' * 8000\n",
                encoding="utf-8",
            )
            report = GUARD.run_all_checks(root)
            self.assertFalse(report["checks"]["C-CI02"]["ok"])
            self.assertGreaterEqual(len(report["checks"]["C-CI02"]["violations"]), 2)

    def test_c_ci03_negative_plain_stdout_or_missing_matcher(self):
        # (1) Exit-0 plain stdout is dropped by Claude Code PostToolUse
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_minimal_compliant_repo(tmp)
            (root / ".claude" / "hooks" / "check-doc-tier.py").write_text(
                'print("plain stdout dropped by PostToolUse")\n',
                encoding="utf-8",
            )
            report = GUARD.run_all_checks(root)
            self.assertFalse(report["checks"]["C-CI03"]["ok"])

        # (2) Exit-0 JSON carrying only systemMessage without hookSpecificOutput.additionalContext
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_minimal_compliant_repo(tmp)
            (root / ".claude" / "hooks" / "check-doc-tier.py").write_text(
                'import json\nprint(json.dumps({"systemMessage": "dropped"}))\n',
                encoding="utf-8",
            )
            report_sm = GUARD.run_all_checks(root)
            self.assertFalse(report_sm["checks"]["C-CI03"]["ok"])

        # (3) .claude/settings.json missing Edit and MultiEdit matchers for check-doc-tier.py
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_minimal_compliant_repo(tmp)
            settings_path = root / ".claude" / "settings.json"
            settings = json.loads(settings_path.read_text(encoding="utf-8"))
            settings["hooks"]["PostToolUse"] = [
                {
                    "matcher": "Write",
                    "hooks": [
                        {
                            "type": "command",
                            "command": "python",
                            "args": [".claude/hooks/check-doc-tier.py"],
                        }
                    ],
                }
            ]
            settings_path.write_text(json.dumps(settings), encoding="utf-8")
            report_matcher = GUARD.run_all_checks(root)
            self.assertFalse(report_matcher["checks"]["C-CI03"]["ok"])
            details = " ".join(v["detail"] for v in report_matcher["checks"]["C-CI03"]["violations"])
            self.assertIn("Edit", details)
            self.assertIn("MultiEdit", details)

    def test_c_ci04_negative_dangling_repo_literal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_minimal_compliant_repo(tmp)
            (root / ".claude" / "hooks" / "extra-check.py").write_text(
                'MISSING = ".claude/commands/laiath/deleted-checklist.md"\n',
                encoding="utf-8",
            )
            report = GUARD.run_all_checks(root)
            self.assertFalse(report["checks"]["C-CI04"]["ok"])

    def test_c_ci05_negative_missing_or_oversized_descriptions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_minimal_compliant_repo(tmp)
            (root / "skills" / "demo" / "SKILL.md").write_text(
                f"---\nname: demo\ndescription: {'a' * 1100}\n---\n\n# Demo\n",
                encoding="utf-8",
            )
            flat_skill = root / "skills" / "governance" / "flat_probe.md"
            flat_skill.parent.mkdir(parents=True, exist_ok=True)
            flat_skill.write_text(
                f"---\nname: flat-probe\ndescription: {'b' * 1100}\n---\n\n# Flat Probe\n",
                encoding="utf-8",
            )
            (root / ".claude" / "commands" / "laiath" / "start.md").write_text(
                "# Missing frontmatter\n",
                encoding="utf-8",
            )
            report = GUARD.run_all_checks(root)
            self.assertFalse(report["checks"]["C-CI05"]["ok"])
            self.assertEqual(len(report["checks"]["C-CI05"]["violations"]), 3)

    def test_c_ci06_negative_long_line_and_sid009_exemption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_minimal_compliant_repo(tmp)
            # Exempt descriptive standard SID-009 may carry wide schema rows >= 500 chars
            (root / "docs" / "standards" / "hook-script-programming-standard.md").write_text(
                "# SID-009\n\n" + ("x" * 620) + "\n",
                encoding="utf-8",
            )
            report_ok = GUARD.run_all_checks(root)
            self.assertTrue(report_ok["checks"]["C-CI06"]["ok"])

            # Non-exempt instruction file >= 500 chars MUST fail C-CI06
            (root / "CLAUDE.md").write_text(
                "# Kernel\n\n" + ("y" * 505) + "\n",
                encoding="utf-8",
            )
            report_bad = GUARD.run_all_checks(root)
            self.assertFalse(report_bad["checks"]["C-CI06"]["ok"])

        # Nested .claude/agents/references/*.md >= 500 chars MUST also fail C-CI06
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_minimal_compliant_repo(tmp)
            agent_refs = root / ".claude" / "agents" / "references"
            agent_refs.mkdir(parents=True, exist_ok=True)
            (agent_refs / "ref_probe.md").write_text(
                "# Agent Reference\n\n" + ("r" * 520) + "\n",
                encoding="utf-8",
            )
            report_nested = GUARD.run_all_checks(root)
            self.assertFalse(report_nested["checks"]["C-CI06"]["ok"])

    def test_c_ci07_negative_claude_md_lines_and_rule_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_minimal_compliant_repo(tmp)
            (root / "CLAUDE.md").write_text("line\n" * 205, encoding="utf-8")
            (root / ".claude" / "rules" / "core.md").write_text("r" * 32500, encoding="utf-8")
            report = GUARD.run_all_checks(root)
            self.assertFalse(report["checks"]["C-CI07"]["ok"])
            self.assertEqual(len(report["checks"]["C-CI07"]["violations"]), 2)

    def test_c_ci08_negative_agent_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_minimal_compliant_repo(tmp)
            (root / ".claude" / "agents" / "runner.md").write_text(
                f"---\nname: runner\ndescription: {'d' * 650}\n---\n\n# Runner\n",
                encoding="utf-8",
            )
            report = GUARD.run_all_checks(root)
            self.assertFalse(report["checks"]["C-CI08"]["ok"])
            self.assertEqual(len(report["checks"]["C-CI08"]["violations"]), 2)

    def test_c_ci09_negative_entry_cap_and_references_exemption(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_minimal_compliant_repo(tmp)
            refs = root / "skills" / "demo" / "references"
            refs.mkdir(parents=True, exist_ok=True)
            (refs / "deep-details.md").write_text("z" * 24000, encoding="utf-8")
            report_ok = GUARD.run_all_checks(root)
            self.assertTrue(report_ok["checks"]["C-CI09"]["ok"])

            (root / "skills" / "demo" / "SKILL.md").write_text(
                "---\nname: demo\ndescription: Short.\n---\n\n" + ("body\n" * 510),
                encoding="utf-8",
            )
            report_bad = GUARD.run_all_checks(root)
            self.assertFalse(report_bad["checks"]["C-CI09"]["ok"])

        # Standalone skill entry .md with no ancestor SKILL.md > 18,000 chars MUST fail C-CI09
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_minimal_compliant_repo(tmp)
            standalone = root / "skills" / "kernel" / "oversized_probe.md"
            standalone.parent.mkdir(parents=True, exist_ok=True)
            standalone.write_text("# Standalone Skill\n\n" + ("k" * 19000) + "\n", encoding="utf-8")
            report_standalone = GUARD.run_all_checks(root)
            self.assertFalse(report_standalone["checks"]["C-CI09"]["ok"])

    def test_c_ci10_negative_oversized_doc_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _make_minimal_compliant_repo(tmp)
            (root / "docs" / "architecture" / "oversized.md").write_bytes(b"a" * 90500)
            report = GUARD.run_all_checks(root)
            self.assertFalse(report["checks"]["C-CI10"]["ok"])


if __name__ == "__main__":
    unittest.main()
