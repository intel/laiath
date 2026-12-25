# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for doc_resolve.py (advisory doc resolver) and the seed docs/_doc-index.yaml."""
from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / ".laiath" / "scripts"))

import doc_resolve  # noqa: E402

TASK = ".laiath/tasks/t1"


def _write(root: Path, rel: str, text: str = "x\n") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _make_repo(tmp_path: Path, index: list[dict], plan: dict | None = None, task_type: str = "feature-enable",
               phase: str = "implement", types: dict | None = None) -> Path:
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True)
    for e in index:
        _write(root, e["path"])
    _write(root, "docs/_doc-index.yaml", yaml.safe_dump(index))
    _write(root, f"{TASK}/task.json", json.dumps({"meta": {"task_type": task_type, "phase_name": phase}}))
    if plan is not None:
        _write(root, f"{TASK}/context-plan.yaml", yaml.safe_dump(plan))
    if types is not None:
        _write(root, ".laiath/context-types.json", json.dumps({"types": types}))
    return root


def _paths(result: dict) -> list[str]:
    return [r["path"] for r in result["rows"]]


def test_order_pins_normative_ranked_legacy_channel_a(tmp_path):
    index = [
        {"path": "docs/n.md", "class": "normative", "agent": ["implement"], "stage": ["implement"]},
        {"path": "docs/r.md", "class": "guide", "topics": ["kv"]},
        {"path": "docs/pin.md", "class": "guide"},
        {"path": "docs/legacy.md", "class": "guide"},
        {"path": "docs/chan.md", "class": "guide"},
    ]
    plan = {"topics": ["kv"], "stages": {"implement": {"pins": [{"path": "docs/pin.md", "why": "edits kv"}]}}}
    root = _make_repo(tmp_path, index, plan, types={"feature-enable": {"files": ["docs/chan.md"]}})
    _write(root, f"{TASK}/implement.jsonl", json.dumps({"file": "docs/legacy.md", "reason": "manual"}) + "\n")
    result = doc_resolve.resolve(TASK, "implement", repo_root=root)
    assert _paths(result) == ["docs/pin.md", "docs/n.md", "docs/r.md", "docs/legacy.md", "docs/chan.md"]
    assert result["rows"][0]["reason"].startswith("pin: edits kv")


def test_type_files_agent_filter(tmp_path):
    index = [{"path": "docs/plan-card.md", "class": "guide"}, {"path": "docs/any.md", "class": "guide"}]
    types = {"general": {"files": [{"path": "docs/plan-card.md", "agent": ["plan", "plan-lite"]}, "docs/any.md"]}}
    root = _make_repo(tmp_path, index, task_type="general", types=types)
    assert _paths(doc_resolve.resolve(TASK, "research", repo_root=root)) == ["docs/any.md"]
    for agent in ("plan", "plan-lite"):
        assert _paths(doc_resolve.resolve(TASK, agent, repo_root=root)) == ["docs/plan-card.md", "docs/any.md"]
    assert doc_resolve.type_files({"files": ["a.md", {"path": "b.md"}]}, "research") == ["a.md", "b.md"]


def test_shipped_types_keep_plan_card_off_other_agents():
    types = json.loads((REPO_ROOT / ".laiath" / "context-types.json").read_text(encoding="utf-8"))["types"]
    for name in ("general", "feature-lite"):
        assert ".claude/agents/plan.md" not in doc_resolve.type_files(types[name], "research")
        assert ".claude/agents/plan.md" in doc_resolve.type_files(types[name], "plan")


@pytest.mark.parametrize("agent,stage,expected", [
    ("plan", "design", ["docs/plan-only.md"]),
    ("implement", "implement", ["docs/impl-only.md"]),
    ("check", "check", []),
])
def test_per_agent_and_stage_fixtures(tmp_path, agent, stage, expected):
    index = [
        {"path": "docs/plan-only.md", "class": "normative", "agent": ["plan"], "stage": ["design"]},
        {"path": "docs/impl-only.md", "class": "normative", "agent": ["implement"], "stage": ["implement"]},
    ]
    root = _make_repo(tmp_path, index)
    assert _paths(doc_resolve.resolve(TASK, agent, stage, repo_root=root)) == expected


def test_task_type_filter(tmp_path):
    index = [{"path": "docs/me.md", "class": "normative", "task-type": ["model-enable"]}]
    root = _make_repo(tmp_path, index, task_type="feature-enable")
    assert _paths(doc_resolve.resolve(TASK, "plan", repo_root=root)) == []


def test_stage_defaults_from_phase(tmp_path):
    index = [{"path": "docs/d.md", "class": "normative", "stage": ["design"]}]
    root = _make_repo(tmp_path, index, phase="design")
    assert _paths(doc_resolve.resolve(TASK, "plan", repo_root=root)) == ["docs/d.md"]


def test_path_cap_and_truncation_printed(tmp_path):
    index = [{"path": f"docs/n{i:02d}.md", "class": "normative"} for i in range(15)]
    root = _make_repo(tmp_path, index)
    result = doc_resolve.resolve(TASK, "plan", repo_root=root)
    assert len(result["rows"]) == doc_resolve.MAX_PATHS == 12
    assert "TRUNCATED 3 paths beyond cap 12" in doc_resolve.format_output(result)


def test_inline_cap_boundary(tmp_path):
    index = [{"path": "docs/small.md", "class": "normative"}, {"path": "docs/big.md", "class": "normative"}]
    root = _make_repo(tmp_path, index)
    _write(root, "docs/small.md", "a" * 4000)
    _write(root, "docs/big.md", "a" * 4001)
    modes = {r["path"]: r["mode"] for r in doc_resolve.resolve(TASK, "plan", repo_root=root)["rows"]}
    assert modes == {"docs/small.md": "inline", "docs/big.md": "read"}


def test_missing_printed_and_not_counted(tmp_path):
    index = [{"path": "docs/a.md", "class": "normative"}]
    plan = {"stages": {"plan": {"pins": [{"path": "docs/gone.md", "why": "w"}]}}}
    root = _make_repo(tmp_path, index, plan)
    result = doc_resolve.resolve(TASK, "plan", repo_root=root)
    assert result["missing"] == ["docs/gone.md"]
    assert _paths(result) == ["docs/a.md"]
    assert "MISSING docs/gone.md" in doc_resolve.format_output(result)


def test_exclude_honoured_but_not_for_pins(tmp_path):
    index = [{"path": "docs/a.md", "class": "normative"}, {"path": "docs/b.md", "class": "normative"}]
    plan = {"exclude": ["docs/a.md", "docs/b.md"], "stages": {"plan": {"pins": [{"path": "docs/b.md", "why": "w"}]}}}
    root = _make_repo(tmp_path, index, plan)
    assert _paths(doc_resolve.resolve(TASK, "plan", repo_root=root)) == ["docs/b.md"]


def test_requires_one_hop_only(tmp_path):
    index = [
        {"path": "docs/a.md", "class": "normative", "requires": ["docs/b.md"]},
        {"path": "docs/b.md", "class": "reference-only", "requires": ["docs/c.md"]},
        {"path": "docs/c.md", "class": "reference-only"},
    ]
    root = _make_repo(tmp_path, index)
    result = doc_resolve.resolve(TASK, "plan", repo_root=root)
    assert _paths(result) == ["docs/a.md", "docs/b.md"]
    assert result["rows"][1]["reason"] == "required by docs/a.md"


def test_ranked_by_topic_and_wp_glob(tmp_path):
    index = [
        {"path": "docs/t.md", "class": "guide", "topics": ["kv"]},
        {"path": "docs/g.md", "class": "guide", "paths": ["src/kv/**"]},
        {"path": "docs/none.md", "class": "guide", "topics": ["other"]},
    ]
    root = _make_repo(tmp_path, index, {"topics": ["kv"]})
    _write(root, f"{TASK}/wp/{"W" + "P2"}.md", "# s\n\n## Files\n- new `src/kv/cache.rs`\n\n## ULT\n")
    result = doc_resolve.resolve(TASK, "implement", wp="2", repo_root=root)
    assert _paths(result) == ["docs/t.md", "docs/g.md"]


def test_deterministic_and_read_only(tmp_path):
    index = [{"path": f"docs/n{i}.md", "class": "normative"} for i in range(4)]
    root = _make_repo(tmp_path, index)
    before = sorted(str(p) for p in root.rglob("*"))
    first = doc_resolve.format_output(doc_resolve.resolve(TASK, "plan", repo_root=root))
    second = doc_resolve.format_output(doc_resolve.resolve(TASK, "plan", repo_root=root))
    assert first == second
    assert sorted(str(p) for p in root.rglob("*")) == before


def test_task_dir_missing_and_banner(tmp_path, capsys):
    root = _make_repo(tmp_path, [])
    result = doc_resolve.resolve(".laiath/tasks/absent", "plan", repo_root=root)
    assert result["notes"] == ["LOAD-FALLBACK task-dir-missing .laiath/tasks/absent"]
    assert doc_resolve.format_output(result).startswith(doc_resolve.ADVISORY_BANNER)


def test_banner_text():
    assert doc_resolve.ADVISORY_BANNER.startswith("DOCS-ADVISORY: This list is a starting set, not a limit.")
    assert "HARNESS-GAP: <doc path>:<line> | stale|conflict |" in doc_resolve.ADVISORY_BANNER
    assert doc_resolve.ADVISORY_BANNER.endswith("Loaded: <paths you read>.")


def test_find_repo_root_accepts_git_file(tmp_path):
    root = tmp_path / "wt"
    (root / "a" / "b").mkdir(parents=True)
    (root / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")
    assert doc_resolve.find_repo_root(root / "a" / "b") == root.resolve()


# ---- index lint (positive controls: each rule fires on a mutated index) ----

def _lint(tmp_path, index):
    root = tmp_path / "repo"
    (root / ".git").mkdir(parents=True, exist_ok=True)
    for e in index:
        _write(root, e["path"])
    return doc_resolve.lint_index(index, root, today=datetime.date(2026, 12, 22))


def test_lint_clean_index_has_no_findings(tmp_path):
    assert _lint(tmp_path, [{"path": "docs/a.md", "class": "guide", "agent": ["plan"], "stage": ["design"]}]) == []


def test_lint_unknown_agent_and_stage(tmp_path):
    out = _lint(tmp_path, [{"path": "docs/a.md", "class": "guide", "agent": ["nope"], "stage": ["bogus"]}])
    assert any("unknown agent nope" in p for p in out) and any("unknown stage bogus" in p for p in out)


def test_lint_dead_glob(tmp_path):
    out = _lint(tmp_path, [{"path": "docs/a.md", "class": "guide", "paths": ["nothing/**.rs"]}])
    assert any("glob matches no file" in p for p in out)


def test_lint_requires_cycle(tmp_path):
    out = _lint(tmp_path, [
        {"path": "docs/a.md", "class": "guide", "requires": ["docs/b.md"]},
        {"path": "docs/b.md", "class": "guide", "requires": ["docs/a.md"]},
    ])
    assert any(p.startswith("requires cycle") for p in out)


def test_lint_future_verified(tmp_path):
    out = _lint(tmp_path, [{"path": "docs/a.md", "class": "guide", "verified": datetime.date(2027, 1, 1)}])
    assert any("in the future" in p for p in out)


def test_seed_index_is_clean():
    index = doc_resolve.load_index(REPO_ROOT)
    assert index and len(index) >= 20
    assert doc_resolve.lint_index(index, REPO_ROOT) == []


def test_cli_prints_banner_and_fallback_for_absent_task(capsys, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    rc = doc_resolve.main(["--task", ".laiath/tasks/absent-task", "--agent", "plan"])
    out = capsys.readouterr().out
    assert rc == 0 and out.startswith(doc_resolve.ADVISORY_BANNER)
    assert "LOAD-FALLBACK task-dir-missing" in out
