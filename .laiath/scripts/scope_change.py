#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""scope_change.py - scope-shrink ledger CLI (laiath.scope-changes/v1).

Sole writer of <task>/scope-changes.json. Agents register a change here BEFORE
shrinking, excluding or DEFERRING a component out of scope.

  scope_change.py add --agent A --phase P --before X --after Y --reason R
                      --scope-missed M --evidence file:line [--evidence ...] [--task DIR]
  scope_change.py review SC<n> --status confirmed|overturned|pending --by A [--note N] [--task DIR]
  scope_change.py list [--task DIR]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from subtasks import FileLock, SubtasksError, save_ledger, _now  # noqa: E402
from common.paths import get_repo_root, get_current_task_abs  # noqa: E402

SCHEMA = "laiath.scope-changes/v1"
REVIEW = ("pending", "confirmed", "overturned")
FILENAME = "scope-changes.json"


def resolve_task_dir(task: str | None) -> Path:
    if task:
        p = Path(task)
        if not p.is_absolute():
            p = get_repo_root() / p
        return p
    task_dir = get_current_task_abs(get_repo_root())
    if task_dir is not None and task_dir.is_dir():
        return task_dir
    raise SubtasksError("Cannot resolve a task dir: pass --task <dir> or activate a Laiath task.")


def _empty(task_name: str) -> dict:
    return {"schema": SCHEMA, "task": task_name, "items": [], "updated_at": _now()}


def load(path: Path) -> dict:
    if path.is_file():
        text = path.read_text(encoding="utf-8")
        if text.strip():
            return json.loads(text)
    return _empty(path.parent.name)


def _mutate(path: Path, mutator):
    with FileLock(path):
        data = load(path)
        result = mutator(data)
        save_ledger(path, data)
        return result


def cmd_add(args) -> int:
    path = resolve_task_dir(args.task) / FILENAME

    def mut(data):
        nums = [int(i["id"][2:]) for i in data["items"]
                if str(i.get("id", "")).startswith("SC") and str(i["id"])[2:].isdigit()]
        item = {
            "id": f"SC{max(nums, default=0) + 1}",
            "agent": args.agent,
            "task": path.parent.name,
            "phase": args.phase,
            "time": _now(),
            "before": args.before,
            "after": args.after,
            "reason": args.reason,
            "scope_missed": args.scope_missed,
            "review": "pending",
            "evidence": list(args.evidence),
            "review_by": None,
            "review_note": None,
        }
        data["items"].append(item)
        return item["id"]

    print(_mutate(path, mut))
    return 0


def cmd_review(args) -> int:
    path = resolve_task_dir(args.task) / FILENAME

    def mut(data):
        for item in data["items"]:
            if item.get("id") == args.id:
                item["review"] = args.status
                item["review_by"] = args.by
                item["review_note"] = args.note
                return
        raise SubtasksError(f"no such item: {args.id}")

    _mutate(path, mut)
    print(f"{args.id} {args.status}")
    return 0


def cmd_list(args) -> int:
    data = load(resolve_task_dir(args.task) / FILENAME)
    for i in data["items"]:
        print(f"{i['id']}\t{i['review']}\t{i['agent']}\t{i['phase']}\t{i['before']} -> {i['after']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="scope_change.py", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    for f in ("agent", "phase", "before", "after", "reason", "scope-missed"):
        a.add_argument("--" + f, required=True)
    a.add_argument("--evidence", action="append", required=True, help="file:line (repeatable)")
    a.add_argument("--task")
    a.set_defaults(fn=cmd_add)
    r = sub.add_parser("review")
    r.add_argument("id")
    r.add_argument("--status", required=True, choices=REVIEW)
    r.add_argument("--by", required=True)
    r.add_argument("--note")
    r.add_argument("--task")
    r.set_defaults(fn=cmd_review)
    ls = sub.add_parser("list")
    ls.add_argument("--task")
    ls.set_defaults(fn=cmd_list)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.fn(args)
    except SubtasksError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
