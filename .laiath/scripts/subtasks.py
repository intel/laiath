#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Subtask Ledger CLI — persistent JSON tracking of subtasks within a Laiath
task, so long agent sessions don't lose track of in-flight work across
context-compaction.

Schema: laiath.subtasks/v1 (see docs/harness/subtask-ledger.md).

Usage:
    python3 subtasks.py add --title T [--parent P] [--depends-on a,b]
        [--input I ...] [--output O ...] [--criteria C ...] [--owner OWNER]
        [--brief PATH] [--est-calls N] [--split-from ID]
    python3 subtasks.py set <id> --status S [--evidence E] [--note N]
    python3 subtasks.py edit <id> [--add-depends-on a,b] [--add-output O]
        [--add-input I] [--title T] [--parent P] [--brief PATH] [--est-calls N]
    python3 subtasks.py summary [--all]
    python3 subtasks.py show <id> [--tree]

File resolution order:
    1. $LAIATH_SUBTASKS_FILE env var, if set.
    2. `.laiath/tasks/<current-task>/subtasks.json`, resolved the same way
       `.claude/hooks/session-start.py` resolves the current task directory
       (the session pointer `.laiath/.sessions/<sid>.task`; the legacy `.current-task` only without a session id).
    3. Otherwise: exit non-zero with an error naming both options.

Never Read/Write `subtasks.json` directly — always go through this CLI so
locking, id allocation, and status-transition gates are respected.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Force UTF-8 stdout on Windows.
if sys.platform == "win32":
    import io as _io
    try:  # an in-process importer may have redirected stdout to a stream with no buffer (io.StringIO)
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        elif hasattr(sys.stdout, "detach"):
            sys.stdout = _io.TextIOWrapper(sys.stdout.detach(), encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except (_io.UnsupportedOperation, AttributeError, ValueError):
        pass

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common.paths import get_repo_root, get_current_task_abs, session_id, repo_relative  # noqa: E402

SCHEMA = "laiath.subtasks/v1"
STATUSES = ("pending", "in_progress", "completed", "cancelled")
KINDS = ("design", "implement", "validate", "debug", "check", "audit", "other")

_OWNER_KIND = {
    "plan": "design",
    "plan-lite": "design",
    "research": "design",
    "scope": "design",
    "implement": "implement",
    "kernel-implement": "implement",
    "kernel-design-impl": "implement",
    "runner": "validate",
    "executor": "validate",
    "debug": "debug",
    "check": "check",
    "red-team": "check",
    "task-done-audit": "audit",
}


def default_kind(owner: str | None) -> str:
    return _OWNER_KIND.get(owner or "", "other")


def item_kind(item: dict) -> str:
    return item.get("kind") or default_kind(item.get("owner"))

LOCK_RETRY_DELAY_SECONDS = 0.05
LOCK_MAX_WAIT_SECONDS = 5.0


class SubtasksError(Exception):
    """User-facing CLI error; reported to stderr with a non-zero exit."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# File resolution
# ---------------------------------------------------------------------------

def resolve_subtasks_file() -> Path:
    """Resolve the subtasks.json path per the documented resolution order."""
    env_path = os.environ.get("LAIATH_SUBTASKS_FILE")
    if env_path:
        return Path(env_path)

    repo_root = get_repo_root()
    task_dir = get_current_task_abs(repo_root, session_id())  # env sid; None -> legacy file
    if task_dir is not None and task_dir.is_dir():
        return task_dir / "subtasks.json"

    raise SubtasksError(
        "Cannot resolve a subtasks ledger location. Either:\n"
        "  1. Set $LAIATH_SUBTASKS_FILE to an explicit path, or\n"
        "  2. Run this from a session with an active Laiath task "
        "(the session pointer, see `task.py current`, must name a valid task directory)."
    )


# ---------------------------------------------------------------------------
# Locking + atomic load/save
# ---------------------------------------------------------------------------

class FileLock:
    """O_CREAT|O_EXCL lockfile with short retry/backoff."""

    def __init__(self, target: Path):
        self.lock_path = target.parent / (target.name + ".lock")

    def __enter__(self) -> "FileLock":
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        deadline = time.monotonic() + LOCK_MAX_WAIT_SECONDS
        while True:
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.close(fd)
                return self
            except (FileExistsError, PermissionError) as e:
                # Windows: creating a lockfile that another writer is still
                # deleting (delete-pending) raises PermissionError, not
                # FileExistsError; it is the same contention, so retry.
                if time.monotonic() >= deadline:
                    raise SubtasksError(
                        f"Timed out waiting for lock: {self.lock_path} "
                        f"(last error: {type(e).__name__}: {e}; another writer may be stuck; "
                        "remove it manually if stale)"
                    ) from e
                time.sleep(LOCK_RETRY_DELAY_SECONDS)

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.lock_path.unlink()
        except OSError:
            pass


def _empty_ledger(scope: str) -> dict:
    return {
        "schema": SCHEMA,
        "scope": scope,
        "next_id": 1,
        "updated_at": _now(),
        "items": {},
    }


def load_ledger(path: Path) -> dict:
    if not path.is_file():
        return _empty_ledger(path.parent.name)
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        return _empty_ledger(path.parent.name)
    return json.loads(text)


def save_ledger(path: Path, data: dict) -> None:
    data["updated_at"] = _now()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / (path.name + ".tmp")
    tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def with_ledger(path: Path, mutator):
    """Acquire the lock, load, call mutator(data), save, release (always)."""
    with FileLock(path):
        data = load_ledger(path)
        result = mutator(data)
        save_ledger(path, data)
        return result


def normalize_brief(p: str, repo_root: Path | None = None) -> str:
    """Return the repo-relative posix path of an existing brief file."""
    root = repo_root or get_repo_root()
    q = Path(p)
    q = q if q.is_absolute() else root / q
    if not q.is_file():
        raise SubtasksError(f"brief not found: {p}")
    rel = repo_relative(q, root)
    if rel is None:
        raise SubtasksError(f"brief outside repo: {p}")
    return rel


def find_item_by_brief(data: dict, brief: str, owner: str | None = None) -> dict | None:
    """Non-cancelled item whose brief equals `brief` (only items of `owner` when given).

    A brief may sit on one item per owner (e.g. a research facts card and the implement
    item of the same WP brief). With several matches an open (pending / in_progress) item
    wins, else the first one, so a single match behaves as before.
    """
    if brief.startswith("./"):
        brief = brief[2:]
    matches = [item for item in data.get("items", {}).values()
               if item.get("status") != "cancelled" and item.get("brief") == brief
               and (owner is None or item.get("owner") == owner)]
    for item in matches:
        if item.get("status") in ("pending", "in_progress"):
            return item
    return matches[0] if matches else None


def _set_agent_calls(item: dict, agent_id: str, n: int) -> str:
    calls = item.setdefault("agent_calls", {})
    calls[agent_id] = n
    item["actual_calls"] = sum(calls.values())
    item["updated_at"] = _now()
    return item["id"]


def record_agent_calls(path: Path, brief: str, agent_id: str, n: int) -> str | None:
    """Record per-agent call count on the item owning `brief`; never creates ledgers/items."""
    if not path.is_file():
        return None

    def mutate(data: dict):
        item = find_item_by_brief(data, brief)
        return None if item is None else _set_agent_calls(item, agent_id, n)

    return with_ledger(path, mutate)


def record_agent_calls_by_id(path: Path, item_id: str, agent_id: str, n: int) -> str | None:
    """Like record_agent_calls but looks the item up by id; unknown id -> None, no write."""
    if not path.is_file():
        return None

    def mutate(data: dict):
        item = data.get("items", {}).get(item_id)
        return None if item is None else _set_agent_calls(item, agent_id, n)

    return with_ledger(path, mutate)


def _check_est_calls(n) -> None:
    if n is not None and n < 1:
        raise SubtasksError("--est-calls must be >= 1")


def _check_brief_unique(data: dict, brief: str, owner: str | None,
                        self_id: str | None = None) -> None:
    """A brief is unique per owner: refuse a second non-cancelled item of the same owner."""
    for item in data.get("items", {}).values():
        if (item.get("status") != "cancelled" and item.get("brief") == brief
                and item.get("owner") == owner and item["id"] != self_id):
            raise SubtasksError(
                f"brief already registered on {item['id']} (owner {owner}): {brief}")


# ---------------------------------------------------------------------------
# Cycle detection
# ---------------------------------------------------------------------------

def _would_cycle_parent(items: dict, node: str, new_parent: str) -> bool:
    seen = set()
    cur = new_parent
    while cur is not None:
        if cur == node:
            return True
        if cur in seen:
            break
        seen.add(cur)
        cur = items.get(cur, {}).get("parent")
    return False


def _would_cycle_deps(items: dict, node: str, new_deps_for_node: list[str]) -> bool:
    graph = {k: list(v.get("depends_on", [])) for k, v in items.items()}
    graph[node] = list(new_deps_for_node)

    visited: set[str] = set()

    def dfs(n: str, stack: set[str]) -> bool:
        if n in stack:
            return True
        if n in visited:
            return False
        visited.add(n)
        stack.add(n)
        for nxt in graph.get(n, []):
            if dfs(nxt, stack):
                return True
        stack.discard(n)
        return False

    return dfs(node, set())


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_add(path: Path, args: argparse.Namespace) -> None:
    if args.title and args.title_pos:
        raise SubtasksError("give the title either positionally or via --title, not both")
    title = args.title or args.title_pos
    if not title:
        raise SubtasksError("a title is required (positional or --title)")
    owner = args.owner or ("implement" if args.brief else "main")

    def mutate(data: dict):
        for other in data["items"].values():
            if (other.get("title") == title and other.get("owner") == owner
                    and other.get("status") == "pending"):
                print(f"reusing {other['id']}")
                return None
        if args.parent and args.parent not in data["items"]:
            raise SubtasksError(f"unknown parent id: {args.parent}")
        for dep in args.depends_on:
            if dep not in data["items"]:
                raise SubtasksError(f"unknown depends-on id: {dep}")
        brief = normalize_brief(args.brief) if args.brief else None
        if brief:
            _check_brief_unique(data, brief, owner)
        if args.split_from and args.split_from not in data["items"]:
            raise SubtasksError(f"unknown split-from id: {args.split_from}")
        _check_est_calls(args.est_calls)
        new_id = f"t{data['next_id']}"
        data["next_id"] += 1
        now = _now()
        data["items"][new_id] = {
            "id": new_id,
            "title": title,
            "parent": args.parent,
            "depends_on": list(args.depends_on),
            "status": "pending",
            "owner": owner,
            "kind": args.kind or default_kind(owner),
            "inputs": list(args.input),
            "outputs": list(args.output),
            "pass_criteria": list(args.criteria),
            "evidence": None,
            "note": None,
            "brief": brief,
            "est_calls": args.est_calls,
            "actual_calls": None,
            "agent_calls": {},
            "split_from": args.split_from,
            "created_at": now,
            "started_at": None,
            "ended_at": None,
            "updated_at": now,
        }
        if getattr(args, "box", None):
            data["items"][new_id]["box"] = args.box
        return new_id

    new_id = with_ledger(path, mutate)
    if new_id is not None:
        print(new_id)


def cmd_set(path: Path, args: argparse.Namespace) -> None:
    if args.status and args.status_pos:
        raise SubtasksError("give the status either positionally or via --status, not both")
    status = args.status or args.status_pos
    if not status:
        raise SubtasksError("a status is required (positional or --status)")
    if status == "completed" and not args.evidence:
        args.evidence = "manual"
    if status == "cancelled" and not args.note:
        raise SubtasksError("--note is required when setting status=cancelled")

    def mutate(data: dict):
        item = data["items"].get(args.id)
        if item is None:
            raise SubtasksError(f"unknown id: {args.id}")

        if status == "in_progress":
            for dep in item.get("depends_on", []):
                dep_item = data["items"].get(dep)
                if dep_item is None or dep_item["status"] != "completed":
                    raise SubtasksError(
                        f"cannot set {args.id} in_progress: dependency "
                        f"{dep} is not completed"
                    )

        if status == "completed":
            open_children = [
                child["id"]
                for child in data["items"].values()
                if child.get("parent") == args.id
                and child["status"] not in ("completed", "cancelled")
            ]
            if open_children:
                raise SubtasksError(
                    f"cannot complete {args.id}: open children "
                    f"{', '.join(open_children)}"
                )

        now = _now()
        item["status"] = status
        item["updated_at"] = now
        if status == "in_progress" and item.get("started_at") is None:
            item["started_at"] = now
        if status in ("completed", "cancelled"):
            item["ended_at"] = now
        if args.evidence:
            item["evidence"] = args.evidence
        if args.note:
            item["note"] = args.note

    with_ledger(path, mutate)
    print(f"{args.id}: {status}")


def cmd_edit(path: Path, args: argparse.Namespace) -> None:
    def mutate(data: dict):
        item = data["items"].get(args.id)
        if item is None:
            raise SubtasksError(f"unknown id: {args.id}")

        if args.title:
            item["title"] = args.title

        if args.parent is not None:
            new_parent = args.parent or None
            if new_parent is not None:
                if new_parent not in data["items"]:
                    raise SubtasksError(f"unknown parent id: {new_parent}")
                if _would_cycle_parent(data["items"], args.id, new_parent):
                    raise SubtasksError(
                        f"setting parent to {new_parent} would create a parent cycle"
                    )
            item["parent"] = new_parent

        if args.add_depends_on:
            for dep in args.add_depends_on:
                if dep not in data["items"]:
                    raise SubtasksError(f"unknown depends-on id: {dep}")
            combined = list(item.get("depends_on", []))
            for dep in args.add_depends_on:
                if dep not in combined:
                    combined.append(dep)
            if _would_cycle_deps(data["items"], args.id, combined):
                raise SubtasksError(
                    "adding these dependencies would create a dependency cycle"
                )
            item["depends_on"] = combined

        if args.add_output:
            item.setdefault("outputs", [])
            for out in args.add_output:
                if out not in item["outputs"]:
                    item["outputs"].append(out)

        if args.add_input:
            item.setdefault("inputs", [])
            for inp in args.add_input:
                if inp not in item["inputs"]:
                    item["inputs"].append(inp)

        if args.brief:
            brief = normalize_brief(args.brief)
            _check_brief_unique(data, brief, item.get("owner"), args.id)
            item["brief"] = brief

        if args.est_calls is not None:
            _check_est_calls(args.est_calls)
            item["est_calls"] = args.est_calls

        if args.kind:
            item["kind"] = args.kind

        item["updated_at"] = _now()

    with_ledger(path, mutate)
    print(f"{args.id}: updated")


def _is_ready(item: dict, items: dict) -> bool:
    if item["status"] != "pending":
        return False
    for dep in item.get("depends_on", []):
        dep_item = items.get(dep)
        if dep_item is None or dep_item["status"] != "completed":
            return False
    return True


def _sort_key(item_id: str):
    try:
        return (0, int(item_id[1:]))
    except (ValueError, IndexError):
        return (1, item_id)


def _depth(item_id: str, items: dict) -> int:
    depth = 0
    seen = set()
    cur = items.get(item_id, {}).get("parent")
    while cur is not None and cur in items and cur not in seen:
        seen.add(cur)
        depth += 1
        cur = items[cur].get("parent")
    return depth


def cmd_summary(path: Path, args: argparse.Namespace) -> None:
    data = load_ledger(path)
    items = data["items"]

    completed = sorted((k for k, v in items.items() if v["status"] == "completed"), key=_sort_key)
    cancelled = sorted((k for k, v in items.items() if v["status"] == "cancelled"), key=_sort_key)
    show_ids = set(items.keys()) if args.all else {
        k for k, v in items.items() if v["status"] in ("pending", "in_progress")
    }

    lines: list[str] = []
    for item_id in sorted(items.keys(), key=_sort_key):
        if item_id not in show_ids:
            continue
        item = items[item_id]
        indent = "  " * _depth(item_id, items)
        extras = []
        deps = item.get("depends_on") or []
        if deps:
            extras.append("<-" + ",".join(deps))
        if item.get("parent"):
            extras.append("^" + item["parent"])
        if item.get("box"):
            extras.append("@" + item["box"])
        calls = []
        if item.get("est_calls") is not None:
            calls.append(f"est={item['est_calls']}")
        if item.get("actual_calls") is not None:
            calls.append(f"act={item['actual_calls']}")
        if item.get("split_from"):
            calls.append(f"split<-{item['split_from']}")
        if calls:
            extras.append(" ".join(calls))
        extra_str = ("  " + "  ".join(extras)) if extras else ""
        lines.append(f"{indent}{item_id} [{item['status']}] {item['title']}{extra_str}")

    ready = [item_id for item_id in sorted(items.keys(), key=_sort_key) if _is_ready(items[item_id], items)]
    lines.append("ready: " + (", ".join(ready) if ready else "none"))
    lines.append(
        f"completed: {len(completed)} ({','.join(completed)}) "
        f"cancelled: {len(cancelled)} ({','.join(cancelled)})"
    )
    print("\n".join(lines))


def cmd_progress(path: Path, args: argparse.Namespace) -> None:
    # External consumers parse this line with the regex ^SUBTASKS_PROGRESS (\{.*\})$;
    # keep the prefix/format stable.
    items = load_ledger(path)["items"]
    top = [items[k] for k in sorted(items, key=_sort_key) if not items[k].get("parent")]
    counted = [i for i in top if i["status"] != "cancelled"]
    kinds: dict[str, dict] = {}
    for kind in KINDS:
        of_kind = [i for i in counted if item_kind(i) == kind]
        if of_kind:
            kinds[kind] = {
                "total": len(of_kind),
                "done": sum(1 for i in of_kind if i["status"] == "completed"),
            }
    design = [i for i in top if item_kind(i) == "design"]
    design_ended = (
        bool(design)
        and all(i["status"] in ("completed", "cancelled") for i in design)
        and any(item_kind(i) != "design" for i in counted)
    )
    payload = {
        "total": len(counted),
        "done": sum(1 for i in counted if i["status"] == "completed"),
        "cancelled": len(top) - len(counted),
        "design_ended": design_ended,
        "kinds": kinds,
        "items": [
            {
                "id": i["id"],
                "title": i["title"],
                "kind": item_kind(i),
                "status": i["status"],
                "note": i.get("note"),
            }
            for i in top
        ],
    }
    print("SUBTASKS_PROGRESS " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")))


def _children(parent_id: str, items: dict) -> list[str]:
    return sorted(
        (k for k, v in items.items() if v.get("parent") == parent_id),
        key=_sort_key,
    )


def _append_tree_lines(item_id: str, items: dict, root_depth: int, lines: list[str]) -> None:
    item = items[item_id]
    indent = "  " * (_depth(item_id, items) - root_depth)
    lines.append(f"{indent}{item_id} [{item['status']}] {item['title']}")
    for criterion in item.get("pass_criteria") or []:
        lines.append(f"{indent}    criteria: {criterion}")
    if item.get("evidence"):
        lines.append(f"{indent}    evidence: {item['evidence']}")
    if item.get("note"):
        lines.append(f"{indent}    note: {item['note']}")
    for child_id in _children(item_id, items):
        _append_tree_lines(child_id, items, root_depth, lines)


def cmd_show(path: Path, args: argparse.Namespace) -> None:
    data = load_ledger(path)
    item = data["items"].get(args.id)
    if item is None:
        raise SubtasksError(f"unknown id: {args.id}")

    if args.tree:
        items = data["items"]
        root_depth = _depth(args.id, items)
        lines: list[str] = []
        _append_tree_lines(args.id, items, root_depth, lines)
        print("\n".join(lines))
        return

    print(json.dumps(item, indent=2, ensure_ascii=False))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _split_csv(value: str | None) -> list[str]:
    if not value:
        return []
    return [v.strip() for v in value.split(",") if v.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="subtasks.py")
    sub = parser.add_subparsers(dest="command", required=True)

    p_add = sub.add_parser("add", help="Add a new pending subtask")
    p_add.add_argument("title_pos", nargs="?", metavar="title")
    p_add.add_argument("--title")
    p_add.add_argument("--parent")
    p_add.add_argument("--depends-on")
    p_add.add_argument("--input", action="append", default=[])
    p_add.add_argument("--output", action="append", default=[])
    p_add.add_argument("--criteria", action="append", default=[])
    p_add.add_argument("--owner", default=None)
    p_add.add_argument("--brief", help="WP brief path; unique per owner among non-cancelled items")
    p_add.add_argument("--box", default=None)
    p_add.add_argument("--est-calls", type=int)
    p_add.add_argument("--split-from")
    p_add.add_argument("--kind", choices=KINDS)

    p_set = sub.add_parser("set", help="Set a subtask's status")
    p_set.add_argument("id")
    p_set.add_argument("status_pos", nargs="?", choices=STATUSES, metavar="status")
    p_set.add_argument("--status", choices=STATUSES)
    p_set.add_argument("--evidence")
    p_set.add_argument("--note")

    p_edit = sub.add_parser("edit", help="Mutate subtask fields")
    p_edit.add_argument("id")
    p_edit.add_argument("--add-depends-on")
    p_edit.add_argument("--add-output", action="append", default=[])
    p_edit.add_argument("--add-input", action="append", default=[])
    p_edit.add_argument("--title")
    p_edit.add_argument("--parent")
    p_edit.add_argument("--brief", help="WP brief path; unique per owner among non-cancelled items")
    p_edit.add_argument("--est-calls", type=int)
    p_edit.add_argument("--kind", choices=KINDS)

    p_summary = sub.add_parser("summary", help="Print open subtasks as a tree")
    p_summary.add_argument("--all", action="store_true")

    p_show = sub.add_parser("show", help="Print the full record for one subtask")
    p_show.add_argument("id")
    p_show.add_argument("--tree", action="store_true")

    sub.add_parser("progress", help="Print one SUBTASKS_PROGRESS json line (read-only)")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        path = resolve_subtasks_file()
        if args.command == "add":
            args.depends_on = _split_csv(args.depends_on)
            cmd_add(path, args)
        elif args.command == "set":
            cmd_set(path, args)
        elif args.command == "edit":
            args.add_depends_on = _split_csv(args.add_depends_on)
            cmd_edit(path, args)
        elif args.command == "summary":
            cmd_summary(path, args)
        elif args.command == "show":
            cmd_show(path, args)
        elif args.command == "progress":
            cmd_progress(path, args)
        else:  # pragma: no cover - argparse enforces valid choices
            raise SubtasksError(f"unknown command: {args.command}")
    except SubtasksError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as exc:
        print(f"error: subtasks.json is not valid JSON: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
