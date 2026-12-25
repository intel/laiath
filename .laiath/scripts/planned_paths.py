#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Classify changed protected paths as GUARD / PLANNED / UNPLANNED (check.md integrity `path:` items).

Moved from the inline snippet in .claude/agents/check.md; same output lines, plus a rule that a
trailing-slash directory entry of a completed brief covers files under a directory the task created.

Usage (from the repo root): python .laiath/scripts/planned_paths.py <task-dir> <base>
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

GUARD = {".claude/hooks/protected-path-gate.py", ".claude/settings.json", ".laiath/scripts/validation_status.py",
         ".laiath/scripts/validation_lint.py", ".claude/hooks/_hook_errors.py", ".claude/hooks/hook-compile-check.py",
         ".laiath/scripts/repo_ult.py", ".laiath/scripts/repo_ult_stages_local.py"}
PROT = (".claude/", ".laiath/scripts/", ".harness/")
# Files pytest or the interpreter load implicitly: a directory entry never covers them (RT-12).
HOOK_NAMES = {"conftest.py", "__init__.py", "sitecustomize.py", "usercustomize.py"}


def _git(repo_root, *a):
    return subprocess.run(["git", *a], cwd=repo_root, capture_output=True, text=True, check=True).stdout.splitlines()


def _toks(s):
    return [re.sub(r":[\d,-]+$", "", t) for t in re.findall(r"`([^`]+)`", s)]


def _new_dir(x, base, repo_root, _cache={}):
    """True when entry x is a bounded directory entry whose directory is absent at base (fail-closed)."""
    if not x.endswith("/") or x in ("", ".", "./", "/"):
        return False
    if ".." in x.split("/") or any(c in x for c in "*?["):
        return False
    if not x.startswith(PROT) or x in PROT:
        return False
    key = (str(repo_root), base, x)
    if key not in _cache:
        try:
            ok = subprocess.run(["git", "rev-parse", "--verify", "-q", base + "^{commit}"], cwd=repo_root,
                                capture_output=True).returncode == 0
            absent = ok and subprocess.run(["git", "cat-file", "-e", f"{base}:{x.rstrip('/')}"], cwd=repo_root,
                                           capture_output=True).returncode != 0
        except OSError:
            absent = False
        _cache[key] = absent
    return _cache[key]


def _covers(x, p, t, base, repo_root):
    if x == p:
        return True
    if x.endswith("/") and p.startswith(x) and p[len(x):] in t:
        return True
    name = p.rsplit("/", 1)[-1].lower()
    if name in HOOK_NAMES or name.endswith(".pth"):
        return False
    return p.startswith(x) and _new_dir(x, base, repo_root)


def classify(task_dir, base, repo_root):
    task, repo_root = Path(task_dir), Path(repo_root)
    paths = sorted(set(_git(repo_root, "diff", "--name-only", base))
                   | set(_git(repo_root, "ls-files", "--others", "--exclude-standard")))
    plan = (task / "plan.md").read_text(encoding="utf-8")
    cov = []  # (stem, backticked tokens)
    # the WP ledger is $LAIATH_SUBTASKS_FILE when set, else <task>/subtasks.json (as validation_status._wp_pending; HG-003)
    env_ledger = os.environ.get("LAIATH_SUBTASKS_FILE")
    ledger = Path(env_ledger or (task / "subtasks.json"))
    items = {}
    try:  # a missing or unreadable ledger (env or default) is an empty ledger plus a marker (HG-006)
        items = json.loads(ledger.read_text(encoding="utf-8"))["items"]
    except (OSError, ValueError, KeyError, TypeError):
        print(f"WP-LEDGER-MISSING {ledger}", file=sys.stderr)
    brief_re = re.compile(r"(^|/)%s/wp/[^/]+\.md$" % re.escape(task.name))
    for it in items.values():
        b = it.get("brief")
        if it.get("kind") != "implement" or it.get("status") != "completed" or not b:
            continue
        if not brief_re.search(str(b).replace("\\", "/")):
            continue
        if not re.search(r"\b%s\b" % re.escape(Path(b).stem), plan):
            continue
        # the brief lives in this task's wp/ dir, which may sit in another checkout than the measured code (HG-006)
        bf = task / "wp" / Path(str(b).replace("\\", "/")).name
        try:
            text = bf.read_text(encoding="utf-8")
        except OSError:
            print(f"WP-BRIEF-MISSING {bf}", file=sys.stderr)
            continue
        m = re.search(r"^## Files\s*\n(.*?)(?=^## |\Z)", text, re.M | re.S)
        cov.append((Path(b).stem, _toks(m.group(1)) if m else []))
    for ln in plan.splitlines():
        m = re.match(r"\s*-?\s*Scope additions: (\S+?): (.*)", ln)
        if m:
            cov.append((m.group(1), _toks(m.group(2))))
    out = []
    for p in paths:
        if not p.startswith(PROT) and p.rsplit("/", 1)[-1] != "Cargo.toml":
            continue
        stem = next((s for s, t in cov if any(_covers(x, p, t, base, repo_root) for x in t)), None)
        out.append(("GUARD", p, None) if p in GUARD else ("PLANNED", p, stem) if stem else ("UNPLANNED", p, None))
    return out


def main(argv):
    if len(argv) != 3:
        print("usage: planned_paths.py <task-dir> <base>", file=sys.stderr)
        return 2
    for kind, p, stem in classify(Path(argv[1]), argv[2], Path.cwd()):
        print(f"{kind} {p} {stem}" if kind == "PLANNED" else f"{kind} {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
