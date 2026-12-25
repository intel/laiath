#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for pr_todo.py (rows p1-p5, p7-p9). Exits non-zero on failure."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).parent
SCRIPTS_DIR = (HERE / "..").resolve()
sys.path.insert(0, str(SCRIPTS_DIR))

from pr_todo import BEGIN, END, render, todo_items  # noqa: E402

PY = os.environ.get("PYTHON", sys.executable)
SCRIPT = SCRIPTS_DIR / "pr_todo.py"


def expect(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)


def _row(name: str, cond: bool, msg: str = "") -> None:
    expect(cond, f"{name} {msg}")
    print(f"{name} ... ok")


def _repo(tmp: Path) -> Path:
    (tmp / "workloads").mkdir()
    (tmp / "workloads" / "tests_catalog.csv").write_text(
        "id,file,suite\n"
        "rust/c,laiath/crates/c,CI;Pre-Checkin\n"
        "e2e/x,workloads/tests_e2e/test_x.py,CI\n",
        encoding="utf-8",
    )
    return tmp


def _case(cid: str, **kw) -> dict:
    return {"id": cid, "new": True, **kw}


def _task(tmp: Path, cases: list | None, prd: str = "PRD text\n") -> Path:
    t = tmp / "task"
    t.mkdir(exist_ok=True)
    (t / "prd.md").write_text(prd, encoding="utf-8")
    if cases is not None:
        (t / "validation-testset.yaml").write_text(yaml.safe_dump({"cases": cases}), encoding="utf-8")
    return t


def _cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([PY, str(SCRIPT), *args], capture_output=True, text=True, encoding="utf-8")


def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        repo = _repo(tmp)

        ts = {"cases": [
            _case("V05", enroll="todo-nightly", lands_at="laiath/crates/laiath-kernels/tests/k.rs",
                  todo="run in nightly gpu job"),
            {"id": "V06", "new": False, "enroll": "todo-nightly", "todo": "should not list this"},
            _case("V07"),
        ]}
        items = todo_items(ts, repo)
        _row("p1", items == [("V05", "laiath/crates/laiath-kernels/tests/k.rs", "run in nightly gpu job")], repr(items))

        ts = {"cases": [_case("V08", lands_at="laiath/crates/c/src/lib.rs", enroll="ci")]}
        _row("p2", todo_items(ts, repo) == [])

        ts = {"cases": [
            _case("V09", lands_at="workloads/tests_e2e/test_x.py", enroll="nightly"),
            _case("V10", lands_at="laiath/crates/laiath-kernels/tests/k.rs", enroll="nightly"),
        ]}
        items = todo_items(ts, repo)
        _row("p3", len(items) == 1 and items[0][0] == "V09" and "tests_catalog.csv" in items[0][2] and "Nightly" in items[0][2],
             repr(items))

        out = render([("V05", "a/b.rs", "txt")])
        _row("p4", render([]) == "" and out.startswith(BEGIN) and "## TODO: enable in nightly" in out
             and "- [ ] `V05`" in out and out.rstrip().endswith(END), repr(out))

        # p5: CLI
        t = _task(tmp, None)
        r = _cli(str(t), "--repo", str(repo))
        ok = r.returncode == 0 and r.stdout == ""
        r = _cli("--repo", str(repo))
        ok = ok and r.returncode == 0 and r.stdout == ""
        t = _task(tmp, [_case("V05", enroll="todo-nightly", lands_at="x/y.rs", todo="run in nightly gpu job")])
        r = _cli(str(t), "--repo", str(repo))
        ok = ok and r.returncode == 0 and BEGIN in r.stdout and "`V05`" in r.stdout
        _row("p5", ok, repr((r.returncode, r.stdout, r.stderr)))

        # p7-p9: catalog location. Row p3 above covers the catalog in the temp repo.
        cov = [_case("V11", lands_at="workloads/tests_e2e/test_x.py", enroll="nightly"),
               _case("V12", enroll="todo-nightly", lands_at="x/y.rs", todo="t")]
        t3 = _task(tmp, cov)
        bare = tmp / "bare"
        bare.mkdir()
        (bare / "workloads").mkdir()
        (bare / "workloads" / "tests_catalog.csv").write_text(
            "id,file,suite" + chr(10) + "e2e/x,workloads/tests_e2e/test_x.py,CI;Nightly" + chr(10), encoding="utf-8")
        r = _cli(str(t3), "--repo", str(bare))
        _row("p7", "catalog unavailable" not in r.stdout and "`V11`" not in r.stdout and "`V12`" in r.stdout,
             repr((r.stdout, r.stderr)))
        (bare / "workloads" / "tests_catalog.csv").unlink()
        r = _cli(str(t3), "--repo", str(bare))
        _row("p8", r.stdout.startswith("PR-TODO catalog unavailable: workloads/tests_catalog.csv not found, quality-test catalog coverage not checked" + chr(10))
             and "`V12`" in r.stdout and "`V11`" not in r.stdout, repr((r.stdout, r.stderr)))
        _row("p9", not __import__("pr_todo").catalog_available(bare) and __import__("pr_todo").catalog_available(repo))

    print("SUITE pr-todo OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
