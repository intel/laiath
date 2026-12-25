#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for `skills/governance/telemetry-forensics/scripts/suite_check.py` (rules S1-S7)."""

from __future__ import annotations

import importlib.util
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SUITE = REPO / "skills" / "governance" / "telemetry-forensics"
MOD_PATH = SUITE / "scripts" / "suite_check.py"
SPEC = importlib.util.spec_from_file_location("suite_check", MOD_PATH)
assert SPEC and SPEC.loader
SC = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SC)


def _copy(tmp_path: Path) -> Path:
    dst = tmp_path / "skills" / "governance" / "telemetry-forensics"
    shutil.copytree(SUITE, dst, ignore=shutil.ignore_patterns("__pycache__"))
    return dst


def _run(root: Path, capsys, rule: str = "") -> tuple[int, str]:
    argv = ["--root", str(root), "--repo", str(REPO)]
    if rule:
        argv += ["--rule", rule]
    rc = SC.main(argv)
    return rc, capsys.readouterr().out


def test_real_suite_ok(capsys):
    rc, out = _run(SUITE, capsys)
    assert rc == 0, out
    assert out.strip().splitlines()[-1] == "SUITE-CHECK: ok"


def test_s1_long_skill_fails(tmp_path, capsys):
    root = _copy(tmp_path)
    skill = root / "SKILL.md"
    skill.write_text(skill.read_text(encoding="utf-8") + "\nfiller\n" * 600, encoding="utf-8")
    rc, out = _run(root, capsys, "S1")
    assert rc == 1
    assert "SUITE-FAIL S1 SKILL.md" in out and "lines > 500" in out


def test_s3_broken_link_fails(tmp_path, capsys):
    root = _copy(tmp_path)
    readme = root / "README.md"
    readme.write_text(readme.read_text(encoding="utf-8") + "\n[x](references/nope.md)\n", encoding="utf-8")
    rc, out = _run(root, capsys, "S3")
    assert rc == 1
    assert "SUITE-FAIL S3 README.md: broken link references/nope.md" in out


def test_s4_frontmatter_in_template_fails(tmp_path, capsys):
    root = _copy(tmp_path)
    tpl = root / "templates" / "checkpoint.md"
    tpl.write_text("---\nname: x\n---\n" + tpl.read_text(encoding="utf-8"), encoding="utf-8")
    rc, out = _run(root, capsys, "S4")
    assert rc == 1
    assert "SUITE-FAIL S4 templates/checkpoint.md" in out


def test_s6_percent_figure_and_altered_definition_fail(tmp_path, capsys):
    root = _copy(tmp_path)
    doc = root / "references" / "pause-stop-verify-replay.md"
    text = doc.read_text(encoding="utf-8")
    assert "- TP:" in text
    doc.write_text(text + "\nrate was 12.5% here\n", encoding="utf-8")
    rc, out = _run(root, capsys, "S6")
    assert rc == 1 and "copied rate token" in out
    doc.write_text(text.replace("- TP:", "- TP: altered", 1), encoding="utf-8")
    rc, out = _run(root, capsys, "S6")
    assert rc == 1 and "definition line - TP: missing or altered" in out


def test_s7_unknown_agent_type_fails(tmp_path, capsys):
    root = _copy(tmp_path)
    card = root / "templates" / "agents" / "auditor.md"
    lines = card.read_text(encoding="utf-8").splitlines()
    lines[0] = "Agent type: no-such-agent"
    card.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rc, out = _run(root, capsys, "S7")
    assert rc == 1
    assert "SUITE-FAIL S7 templates/agents/auditor.md" in out
