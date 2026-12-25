# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Reachability ratchet: every docs/**/*.md is selected by the resolver, cited by an instruction file,
or tagged class reference-only|archive. The orphans that remain are listed in doc-orphans-baseline.txt;
a new orphan fails, and so does a baseline entry that is no longer an orphan (the baseline only shrinks).

Regenerate the baseline once, deliberately: python3 .laiath/scripts/tests/test_doc_reachability.py --write-baseline
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT / ".laiath" / "scripts"))

import doc_resolve  # noqa: E402

BASELINE = Path(__file__).resolve().parent / "doc-orphans-baseline.txt"
INSTRUCTION_ROOTS = [".claude", ".harness"]
INSTRUCTION_FILES = ["CLAUDE.md", "AGENTS.md", ".laiath/workflow.md"]
TEXT_SUFFIXES = {".md", ".json", ".py", ".yaml", ".yml", ".txt", ".sh", ".toml"}


def _docs(root: Path) -> list[str]:
    out: list[str] = []
    for base, dirs, files in os.walk(root / "docs"):
        dirs[:] = [d for d in dirs if d not in {"tmp", "__pycache__"}]
        for f in files:
            if f.endswith(".md"):
                out.append(os.path.relpath(os.path.join(base, f), root).replace(os.sep, "/"))
    return sorted(out)


def _instruction_text(root: Path) -> str:
    chunks: list[str] = []
    files = [root / f for f in INSTRUCTION_FILES]
    for sub in INSTRUCTION_ROOTS:
        for base, dirs, names in os.walk(root / sub):
            dirs[:] = [d for d in dirs if d not in {"__pycache__", "tmp", "tests"}]
            files += [Path(base) / n for n in names if Path(n).suffix in TEXT_SUFFIXES]
    for f in files:
        try:
            chunks.append(f.read_text(encoding="utf-8", errors="replace"))
        except OSError:
            continue
    return "\n".join(chunks)


def _task_types(root: Path, index: list[dict]) -> list:
    types = set((doc_resolve._read_json(root / doc_resolve.CONTEXT_TYPES_REL).get("types") or {}))
    for e in index:
        types.update(doc_resolve._as_list(e.get("task-type")))
    return [None] + sorted(types)


def resolver_selected(root: Path, index: list[dict]) -> set[str]:
    """Paths the resolver can select for some (type, stage, agent): normative matches, topic-ranked
    guides (the plan supplies the topics, so every indexed topic is offered), and one `requires` hop."""
    all_topics = {t for e in index for t in doc_resolve._as_list(e.get("topics"))}
    selected: set[str] = set()
    for task_type in _task_types(root, index):
        for stage in sorted(doc_resolve.KNOWN_STAGES):
            for agent in sorted(doc_resolve.KNOWN_AGENTS):
                for e in index:
                    if e.get("class") == "normative" and doc_resolve._matches(e, "agent", agent) \
                            and doc_resolve._matches(e, "stage", stage) and doc_resolve._matches(e, "task-type", task_type):
                        selected.add(e["path"])
                for _, e in doc_resolve._ranked(index, all_topics, [], agent, stage, task_type):
                    selected.add(e["path"])
    by_path = {e["path"]: e for e in index}
    for path in list(selected):
        selected.update(doc_resolve._as_list((by_path.get(path) or {}).get("requires")))
    return selected


def compute_orphans(root: Path, index: list[dict]) -> list[str]:
    tagged = {e["path"] for e in index if e.get("class") in ("reference-only", "archive")}
    selected = resolver_selected(root, index)
    text = _instruction_text(root)
    return [d for d in _docs(root) if d not in tagged and d not in selected and d not in text]


def _baseline() -> list[str]:
    return [l.strip() for l in BASELINE.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]


def _current(root: Path = REPO_ROOT) -> list[str]:
    return compute_orphans(root, doc_resolve.load_index(root) or [])


def check_ratchet(orphans: list[str], baseline: list[str]) -> list[str]:
    problems = [f"new orphan doc (tag it in docs/_doc-index.yaml or cite it): {p}" for p in orphans if p not in baseline]
    problems += [f"baseline entry is no longer an orphan (remove it from the baseline): {p}" for p in baseline if p not in orphans]
    return problems


def test_ratchet_on_tree():
    assert check_ratchet(_current(), _baseline()) == []


def test_new_orphan_fails_and_stale_baseline_fails():
    orphans, base = _current(), _baseline()
    assert any("new orphan" in p for p in check_ratchet(orphans + ["docs/zz-new-orphan.md"], base))
    assert any("no longer an orphan" in p for p in check_ratchet(orphans, base + ["docs/zz-fixed.md"]))


def _mini_repo(tmp_path: Path, extra_index: list[dict], instruction: str = "") -> tuple[Path, list[dict]]:
    root = tmp_path / "repo"
    for rel in ("docs/a.md", "docs/b.md", "docs/c.md", "docs/d.md"):
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text("x\n", encoding="utf-8")
    (root / ".claude").mkdir()
    (root / ".laiath").mkdir()
    (root / "CLAUDE.md").write_text(instruction, encoding="utf-8")
    return root, extra_index


def test_reachability_rules(tmp_path):
    index = [
        {"path": "docs/a.md", "class": "normative", "agent": ["plan"], "stage": ["design"]},
        {"path": "docs/b.md", "class": "guide", "topics": ["t"]},
        {"path": "docs/c.md", "class": "archive"},
    ]
    root, index = _mini_repo(tmp_path, index, instruction="see docs/d.md")
    assert compute_orphans(root, index) == []  # selected, ranked, tagged, cited
    root2, index2 = _mini_repo(tmp_path / "two", index)
    # positive control: remove the citation and the tag of c and d, and an unselectable guide stays orphan
    index2 = [e for e in index2 if e["path"] != "docs/c.md"] + [{"path": "docs/b.md", "class": "guide"}]
    index2 = [e for e in index2 if not (e["path"] == "docs/b.md" and e.get("topics"))]
    assert sorted(compute_orphans(root2, index2)) == ["docs/b.md", "docs/c.md", "docs/d.md"]


def test_doc_cited_only_under_tests_dir_stays_orphan(tmp_path):
    root, index = _mini_repo(tmp_path, [])
    fixture = root / ".claude/hooks/tests/test_x.py"
    fixture.parent.mkdir(parents=True)
    fixture.write_text('CITES = "docs/d.md"\n', encoding="utf-8")
    assert "docs/d.md" in compute_orphans(root, index)


if __name__ == "__main__":
    if "--write-baseline" in sys.argv:
        found = _current()
        BASELINE.write_text(
            "# Docs not selected by the resolver, not cited by an instruction file and not tagged reference-only|archive.\n"
            "# The list may only shrink: tag or cite a doc, then delete its line.\n" + "".join(f"{p}\n" for p in found),
            encoding="utf-8")
        print(f"orphans: {len(found)} of {len(_docs(REPO_ROOT))} docs")
