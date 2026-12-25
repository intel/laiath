#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Task management CLI: parses arguments and dispatches to task_cmds / task_laiath.

Usage: python .laiath/scripts/task.py <command> [args]   (no command prints usage)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import task_cmds  # noqa: E402
import task_laiath  # noqa: E402
from task_laiath import _METADATA_PREFIXES, _is_metadata_path  # noqa: E402,F401

_MODES = ["inline", "read"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="task.py", description="Manage .laiath/tasks directories"
    )
    sub = parser.add_subparsers(dest="command")

    def add(name: str, handler, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.set_defaults(func=handler)
        return p

    p = add("create", task_cmds.cmd_create, "Create a task directory")
    p.add_argument("title")
    p.add_argument("--slug", "-s")
    p.add_argument("--assignee", "-a")
    p.add_argument("--priority", "-p", default="P2")
    p.add_argument("--description", "-d")
    p.add_argument("--parent")
    p.add_argument("--workflow", choices=["research"])
    p.add_argument("--type")
    p.add_argument("--pr")
    p.add_argument("--force", action="store_true")

    p = add("init-context", task_cmds.cmd_init_context, "No-op kept for compatibility; doc lists come from the resolver")
    p.add_argument("dir")
    p.add_argument("type")

    p = add("add-context", task_cmds.cmd_add_context, "Add a file to a context jsonl")
    p.add_argument("dir")
    p.add_argument("file")
    p.add_argument("path")
    p.add_argument("reason", nargs="?")
    p.add_argument("--mode", choices=_MODES, default=None)
    p.add_argument("--allow-scratch", action="store_true")

    p = add("validate", task_cmds.cmd_validate, "Validate the context jsonl files")
    p.add_argument("dir")

    p = add("list-context", task_cmds.cmd_list_context, "List context entries")
    p.add_argument("dir")

    p = add("start", task_cmds.cmd_start, "Set the current task")
    p.add_argument("dir")

    p = add("resume", task_cmds.cmd_resume, "List resume candidates, or bind a prior task with the resume checks")
    p.add_argument("dir", nargs="?")
    p.add_argument("--takeover", action="store_true", help="bind even when another session holds the task live")
    p.add_argument("--adopt", metavar="SID", help="copy the pointer of a dead prior session id")

    p = add("current", task_cmds.cmd_current, "Print this session's bound task dir")

    p = add("finish", task_cmds.cmd_finish, "Clear the current task")
    p.add_argument("--complete", action="store_true", help="mark the task completed (refused while subtasks items are open)")
    p.add_argument("--cross-session", action="store_true", help="close a task another session holds; only when the user explicitly asked for it")
    p.add_argument("dir", nargs="?")

    p = add("set-branch", task_cmds.cmd_set_branch, "Set the task branch")
    p.add_argument("dir")
    p.add_argument("branch")

    p = add("sync", task_laiath.cmd_sync, "Sync task state")
    p.add_argument("dir")
    p.add_argument("--agent")
    p.add_argument("--status")
    p.add_argument("--pr-url")
    p.add_argument("--keep-git", action="store_true",
                   help="never rewrite the stored branch and commit (status-only completion)")

    p = add("set-base-branch", task_cmds.cmd_set_base_branch, "Set the base branch")
    p.add_argument("dir")
    p.add_argument("base_branch")

    p = add("set-base-commit", task_laiath.cmd_set_base_commit, "Record the base commit")
    p.add_argument("dir")
    p.add_argument("rev", nargs="?", default=None)

    p = add("set-scope", task_cmds.cmd_set_scope, "Set the task scope")
    p.add_argument("dir")
    p.add_argument("scope")

    p = add("set-type", task_laiath.cmd_set_type, "Set the task type")
    p.add_argument("dir")
    p.add_argument("type")

    p = add("archive", task_cmds.cmd_archive, "Archive a completed task")
    p.add_argument("name")
    p.add_argument("--cross-session", action="store_true", help="archive a task another session holds; only when the user explicitly asked for it")
    p.add_argument("--no-commit", action="store_true")
    p.add_argument("--force", action="store_true")

    p = add("list", task_cmds.cmd_list, "List active tasks")
    p.add_argument("--mine", "-m", action="store_true")
    p.add_argument("--status", "-s")

    p = add("add-subtask", task_cmds.cmd_add_subtask, "Link a child task")
    p.add_argument("parent_dir")
    p.add_argument("child_dir")

    p = add("remove-subtask", task_cmds.cmd_remove_subtask, "Unlink a child task")
    p.add_argument("parent_dir")
    p.add_argument("child_dir")

    p = add("list-archive", task_cmds.cmd_list_archive, "List archived tasks")
    p.add_argument("month", nargs="?")

    p = add("design-scaffold", task_laiath.cmd_design_scaffold, "Scaffold design docs")
    p.add_argument("task")
    p.add_argument("--force", action="store_true")

    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.command:
        parser.print_help()
        return 1
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
