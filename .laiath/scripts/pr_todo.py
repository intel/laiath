#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Render the PR-description "TODO: enable in nightly" block from a task's testset.

Usage:
    python3 .laiath/scripts/pr_todo.py [<task-dir>] [--repo <root>]

Lists `enroll: todo-nightly` cases and ci/nightly landings with no catalog row
(`workloads/tests_catalog.csv`). Prints the block (or nothing) to stdout; exit 0
always unless the arguments are bad (2). Never fails its caller.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import yaml  # noqa: E402

BEGIN = "<!-- laiath:nightly-todo -->"
END = "<!-- /laiath:nightly-todo -->"
_KERNELS_TESTS = "laiath/crates/laiath-kernels/tests/"


def _catalog_path(repo: Path) -> Path | None:
    local = repo / "workloads" / "tests_catalog.csv"
    if local.is_file():
        return local
    return None


def catalog_available(repo: Path) -> bool:
    return _catalog_path(repo) is not None


def _catalog_rows(repo: Path) -> list[dict]:
    path = _catalog_path(repo)
    if path is None:
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _covered(rows: list[dict], lands_at: str, enroll: str) -> bool:
    want = "CI" if enroll == "ci" else "Nightly"
    parts = lands_at.split("/")
    crate_id = f"rust/{parts[2]}" if lands_at.startswith("laiath/crates/") and len(parts) > 2 else None
    for row in rows:
        if row.get("file") == lands_at or (crate_id and row.get("id") == crate_id):
            if want in (row.get("suite") or "").split(";"):
                return True
    return False


def todo_items(testset: dict, repo: Path) -> list[tuple[str, str, str]]:
    rows = _catalog_rows(repo)
    have_catalog = catalog_available(repo)
    items: list[tuple[str, str, str]] = []
    cases = testset.get("cases") if isinstance(testset, dict) else None
    for c in cases or []:
        if not isinstance(c, dict) or c.get("new") is not True:
            continue
        cid, la, en = str(c.get("id")), c.get("lands_at"), c.get("enroll")
        if en == "todo-nightly":
            items.append((cid, str(la), str(c.get("todo") or "").strip()))
        elif have_catalog and en in ("ci", "nightly") and isinstance(la, str) and la != "none" and not la.startswith(_KERNELS_TESTS):
            if not _covered(rows, la, en):
                want = "CI" if en == "ci" else "Nightly"
                items.append((cid, la, f"no `workloads/tests_catalog.csv` row with `{want}` in `suite` covers it"))
    return items


def render(items: list[tuple[str, str, str]]) -> str:
    if not items:
        return ""
    lines = [
        BEGIN,
        "## TODO: enable in nightly",
        "",
        "These new tests pass in this PR's validation run, but no CI/nightly quality-test suite runs them yet:",
        "",
    ]
    lines += [f"- [ ] `{cid}` `{la}` — {text}" for cid, la, text in items]
    lines.append(END)
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task", nargs="?", help="task directory (default: current task)")
    ap.add_argument("--repo", help="repo root (default: this checkout)")
    args = ap.parse_args()
    repo = Path(args.repo).resolve() if args.repo else Path(__file__).resolve().parents[2]
    try:
        if args.task:
            task_dir = Path(args.task)
        else:
            from common.paths import get_current_task

            cur = get_current_task(repo)
            task_dir = (repo / cur) if cur else None
        ts = task_dir / "validation-testset.yaml" if task_dir else None
        if ts is None or not ts.is_file():
            print("pr_todo: no task/testset, nothing to list", file=sys.stderr)
            return 0
        if not catalog_available(repo):
            print("PR-TODO catalog unavailable: workloads/tests_catalog.csv not found, quality-test catalog coverage not checked")
        sys.stdout.write(render(todo_items(yaml.safe_load(ts.read_text(encoding="utf-8")) or {}, repo)))
    except Exception as e:  # never fail the caller
        print(f"pr_todo: skipped ({e})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
