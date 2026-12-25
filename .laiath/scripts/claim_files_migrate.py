#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""One-shot migration of active task dirs from the retired top-level/id-map claim layout to `claims/<agent>-<slug>.yaml`.

Moves:
  - `<task>/claims.yaml` (or `.yml`) -> `<task>/claims/plan-legacy.yaml`
  - `<task>/claims-<agent>.yaml` (or `.yml`) -> `<task>/claims/<agent>-legacy.yaml`
  - `<task>/claims/<unprefixed>.yaml` (or `.yml`) -> `<task>/claims/main-legacy-<unprefixed>.yaml`
    (where `<unprefixed>` starts with no `<agent>-` of `claim_schema.json` `author_agents` and not `main-`)

Deletes:
  - `<task>/claims-id-map.json` (and any `<task>/*.id-map.json`)
  - `<task>/claims/*.id-map.json`

Refuses (exit 2, nothing moved or deleted for that task) when a target already exists or two moves collide.
With `--check`, prints pending items and exits 1 if any active task is unmigrated (0 if all clean), writing nothing.

Usage:
  python .laiath/scripts/claim_files_migrate.py <task>|--all [--check] [--root <dir>]
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TOP_AGENT_RE = re.compile(r"^claims-([a-z][a-z0-9_-]*)\.ya?ml$")

USAGE = (
    "Usage: python .laiath/scripts/claim_files_migrate.py <task>|--all [--check] [--root <dir>]\n"
    "\n"
    "Migrate active task dirs to the per-batch claims/<agent>-<slug>.yaml layout.\n"
    "  <task>     Task slug, repo-relative path, or path to a task directory.\n"
    "  --all      Check/migrate every directory under <root>/.laiath/tasks/ except archive/.\n"
    "  --check    Read-only: exit 1 if any target task has unmigrated files, 0 if clean.\n"
    "  --root D   Repository root (default: repo containing this script).\n"
    "  -h, --help Show this help and exit.\n"
)


def load_valid_prefixes(root: str) -> tuple[str, ...]:
    """Read `<agent>-` prefixes from `claim_schema.json` (`author_agents` + `main`) at runtime."""
    candidates = [
        os.path.join(root, ".claude", "hooks", "claim_schema.json"),
        os.path.join(REPO_ROOT, ".claude", "hooks", "claim_schema.json"),
    ]
    schema_path = next((p for p in candidates if os.path.isfile(p)), None)
    if not schema_path:
        raise RuntimeError("claim_schema.json not found")
    with open(schema_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    authors = data.get("author_agents")
    if not isinstance(authors, list) or not all(isinstance(a, str) and a.strip() for a in authors):
        raise RuntimeError(f"invalid author_agents in {schema_path}")
    main_prefix = data.get("main_prefix", "main")
    if not isinstance(main_prefix, str) or not main_prefix.strip():
        main_prefix = "main"
    seen: list[str] = []
    for name in [*authors, main_prefix]:
        pref = f"{name.strip()}-"
        if pref not in seen:
            seen.append(pref)
    return tuple(seen)


def _rel(path: str, root: str) -> str:
    try:
        rel = os.path.relpath(os.path.abspath(path), os.path.abspath(root))
        if not rel.startswith("..") and rel != ".":
            return rel.replace(os.sep, "/")
    except ValueError:
        pass
    return path


def _resolve_task_dir(root: str, task_arg: str) -> str:
    t = task_arg.strip().rstrip("/\\")
    if not t:
        raise ValueError("empty task argument")
    if os.path.isabs(t):
        cand = t
    elif t.startswith(".laiath/") or t.startswith(".laiath\\"):
        cand = os.path.join(root, t)
    elif t.startswith("tasks/") or t.startswith("tasks\\"):
        cand = os.path.join(root, ".laiath", t)
    elif "/" not in t and "\\" not in t:
        cand = os.path.join(root, ".laiath", "tasks", t)
    else:
        cand = os.path.join(root, t)
    if not os.path.isdir(cand):
        raise ValueError(f"task directory not found: {cand}")
    return os.path.abspath(cand)


def _active_task_dirs(root: str) -> list[str]:
    tasks_dir = os.path.join(root, ".laiath", "tasks")
    if not os.path.isdir(tasks_dir):
        return []
    dirs: list[str] = []
    for entry in sorted(os.listdir(tasks_dir)):
        if entry == "archive" or entry.startswith("."):
            continue
        full = os.path.join(tasks_dir, entry)
        if os.path.isdir(full):
            dirs.append(os.path.abspath(full))
    return dirs


def _has_valid_prefix(stem: str, valid_prefixes: tuple[str, ...]) -> bool:
    return any(stem.startswith(p) and len(stem) > len(p) for p in valid_prefixes)


def plan_task_actions(task_dir: str, valid_prefixes: tuple[str, ...]):
    """Return `(moves, deletes, conflicts)` for one task directory without mutating disk."""
    moves: list[tuple[str, str]] = []
    deletes: list[str] = []
    claims_dir = os.path.join(task_dir, "claims")

    for name in sorted(os.listdir(task_dir)):
        full = os.path.join(task_dir, name)
        if not os.path.isfile(full):
            continue
        if name in ("claims.yaml", "claims.yml"):
            moves.append((full, os.path.join(claims_dir, "plan-legacy.yaml")))
            continue
        m = TOP_AGENT_RE.fullmatch(name)
        if m:
            agent = m.group(1)
            moves.append((full, os.path.join(claims_dir, f"{agent}-legacy.yaml")))
            continue
        if name == "claims-id-map.json" or name.endswith(".id-map.json"):
            deletes.append(full)

    if os.path.isdir(claims_dir):
        for name in sorted(os.listdir(claims_dir)):
            full = os.path.join(claims_dir, name)
            if not os.path.isfile(full):
                continue
            if name.endswith(".id-map.json"):
                deletes.append(full)
                continue
            if name.startswith("."):
                continue
            if name.endswith(".yaml") or name.endswith(".yml"):
                stem = name[:-5] if name.endswith(".yaml") else name[:-4]
                if not _has_valid_prefix(stem, valid_prefixes):
                    moves.append((full, os.path.join(claims_dir, f"main-legacy-{stem}.yaml")))

    conflicts: list[tuple[str, str, str]] = []
    seen_targets: dict[str, str] = {}
    for src, dst in moves:
        dst_abs = os.path.abspath(dst)
        if os.path.lexists(dst) and dst_abs != os.path.abspath(src):
            conflicts.append((src, dst, "target exists"))
        elif dst_abs in seen_targets:
            conflicts.append((src, dst, f"collides with {_rel(seen_targets[dst_abs], task_dir)}"))
        else:
            seen_targets[dst_abs] = src

    return moves, deletes, conflicts


def _process_task(task_dir: str, root: str, valid_prefixes: tuple[str, ...], check: bool) -> tuple[bool, bool]:
    """Process one task dir. Returns `(unmigrated, error)`."""
    moves, deletes, conflicts = plan_task_actions(task_dir, valid_prefixes)
    task_label = _rel(task_dir, root)

    if check:
        if not moves and not deletes and not conflicts:
            return False, False
        for src, dst, reason in conflicts:
            print(f"unmigrated {task_label}: conflict {_rel(src, root)} -> {_rel(dst, root)} ({reason})")
        conflict_srcs = {s for s, _d, _r in conflicts}
        for src, dst in moves:
            if src not in conflict_srcs:
                print(f"unmigrated {task_label}: move {_rel(src, root)} -> {_rel(dst, root)}")
        for path in deletes:
            print(f"unmigrated {task_label}: delete {_rel(path, root)}")
        return True, False

    if conflicts:
        for src, dst, reason in conflicts:
            print(
                f"claim_files_migrate: refused {task_label}: {_rel(dst, root)} ({reason}, from {_rel(src, root)}); nothing moved",
                file=sys.stderr,
            )
        return False, True

    if moves:
        os.makedirs(os.path.join(task_dir, "claims"), exist_ok=True)
    for src, dst in moves:
        shutil.move(src, dst)
        print(f"move {_rel(src, root)} -> {_rel(dst, root)}")
    for path in deletes:
        os.unlink(path)
        print(f"delete {_rel(path, root)}")
    return False, False


def _parse_args(argv: list[str]):
    check = False
    all_tasks = False
    root = REPO_ROOT
    pos: list[str] = []
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg in ("-h", "--help"):
            return "help", None, None, None
        if arg == "--check":
            check = True
            i += 1
        elif arg == "--all":
            all_tasks = True
            i += 1
        elif arg == "--root":
            if i + 1 >= len(argv):
                raise ValueError("--root requires a directory argument")
            root = os.path.abspath(argv[i + 1])
            i += 2
        elif arg.startswith("--"):
            raise ValueError(f"unknown option: {arg}")
        else:
            pos.append(arg)
            i += 1
    if all_tasks and pos:
        raise ValueError("cannot specify both <task> and --all")
    if not all_tasks and len(pos) != 1:
        raise ValueError("specify exactly one <task> or --all")
    return ("all" if all_tasks else pos[0]), check, root, all_tasks


def main(argv: list[str]) -> int:
    try:
        target, check, root, all_tasks = _parse_args(argv)
    except ValueError as e:
        print(f"claim_files_migrate: {e}", file=sys.stderr)
        return 2
    if target == "help":
        print(USAGE, end="")
        return 0

    try:
        valid_prefixes = load_valid_prefixes(root)
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as e:
        print(f"claim_files_migrate: {e}", file=sys.stderr)
        return 2

    if all_tasks:
        task_dirs = _active_task_dirs(root)
    else:
        try:
            task_dirs = [_resolve_task_dir(root, target)]
        except ValueError as e:
            print(f"claim_files_migrate: {e}", file=sys.stderr)
            return 2

    any_unmigrated = False
    any_error = False
    for task_dir in task_dirs:
        unmigrated, error = _process_task(task_dir, root, valid_prefixes, check)
        any_unmigrated = any_unmigrated or unmigrated
        any_error = any_error or error

    if any_error:
        return 2
    if check and any_unmigrated:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
