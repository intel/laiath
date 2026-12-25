#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""LAIATH-specific task.py commands (sync, set-base-commit, set-type, design-scaffold)
and the helpers they and other tools share (stage hint printing, repo-path escape
check, touched-file / commit attribution for design scaffolds)."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import laiath_resolve
import task_base
from common.git_context import _run_git_command
from common.paths import FILE_TASK_JSON, get_repo_root, get_tasks_dir
from task_store import GREEN, NC, RED, YELLOW, load_task, resolve_task_dir, save_task



def worktree_base_branch(root) -> str:
    """Base branch name from `laiath_resolve.base_branch` (`main` is the documented last-resort default)."""
    return laiath_resolve.base_branch(root)


def _print_stage_next(task_dir: Path) -> None:
    """Print the `STAGE-IO next` line(s) to stdout; never fail the caller."""
    try:
        import stage_io
        print(stage_io.next_stage(str(task_dir))[1])
    except Exception as e:  # missing stage-io.json etc.
        print(f"STAGE-IO next: unavailable ({e})", file=sys.stderr)


CONTEXT_JSONL_NAMES = [
    "implement.jsonl", "check.jsonl", "finish.jsonl", "debug.jsonl",
    "research.jsonl", "plan.jsonl", "red-team.jsonl", "spec.jsonl",
    "scope.jsonl", "runner.jsonl", "executor.jsonl",
]

# Read-access registration list for `task.py add-context --allow-scratch`: the same roots as `scratch_roots` in
# `.claude/hooks/plan-write-gate.py` (the model-enable plan/scope roots; logic copied, keep both in step). It is NOT a
# place tooling writes; temp output goes under `.laiath/tmp/` per `.claude/rules/environment-and-shell.md` 'Temp & scratch'.
SANCTIONED_SCRATCH_PREFIXES = (".laiath/tmp/", ".laiath/cache/")


def scratch_roots(repo_root: Path) -> list:
    """Resolved scratch roots: .laiath/tmp, .laiath/cache, $LAIATH_CACHE_DIR, absolute roots of $LAIATH_SCRATCH_ROOTS."""
    roots = [Path(repo_root) / ".laiath" / "tmp", Path(repo_root) / ".laiath" / "cache"]
    cache = os.environ.get("LAIATH_CACHE_DIR", "").strip()
    if cache and os.path.isabs(cache):
        roots.append(Path(cache))
    for item in os.environ.get("LAIATH_SCRATCH_ROOTS", "").split(os.pathsep):
        item = item.strip()
        if item and os.path.isabs(item):
            roots.append(Path(item))
    out = []
    for r in roots:
        try:
            out.append(r.resolve())
        except OSError:
            continue
    return out


def _path_escapes_repo(repo_root: Path, path: str, allow_scratch: bool = False) -> bool:
    """True for a path resolving outside repo_root (unless allow_scratch is True and it resolves under a scratch root)."""
    root = repo_root.resolve()
    p = Path(path)
    target = (p if p.is_absolute() else root / p).resolve()
    if target == root or root in target.parents:
        return False
    if allow_scratch and any(target == r or r in target.parents for r in scratch_roots(repo_root)):
        return False
    return True


def _next_k_id(knowledge_dir: Path) -> str:
    """No-op retained as a stub.

    Previously scanned a knowledge tree to allocate the next K-NNN id for
    pointer articles. Workspace design docs no longer issue K-NNN ids, so
    callers should not depend on this return value. Kept for API stability
    in case external scripts still import it. Returns an empty string.
    """
    _ = knowledge_dir  # unused; kept for signature stability
    return ""


# Max commits to return when we can't narrow the window (empty createdAt
# AND the name-heuristic matches zero subjects). Prevents bleeding the
# entire repo history into the scaffold.
_COMMIT_FALLBACK_CAP = 20


# Path-class taxonomy for _touched_files_for_task.
#
# _METADATA_PREFIXES are workflow/runtime state that gets mutated as a
# side-effect of normal task operations (task-context writes, auto-commits,
# per-developer runtime files). They are NEVER implementation of the task
# being audited/documented, so always exclude.
#
# Everything else, including .laiath/scripts/, .laiath/workflow.md,
# .laiath/docs/, .claude/hooks/, .claude/commands/, .claude/agents/ and
# .claude/settings.json, is candidate implementation and is included by default.
_METADATA_PREFIXES = (
    ".laiath/tasks/",      # task.json / prd.md / plan.md / *.jsonl: the task
                            # subject, not code.
    ".laiath/workspace/",  # per-developer runtime state (session pointers,
                            # .developer), never implementation.
    ".laiath/.",           # .laiath/.ralph-state/<sid>.json, .audit-loop-state/<sid>.json,
                            # .step-audit-state.json, etc. Gitignored runtime state (mostly).
    ".claude/hooks/__pycache__/",  # Python bytecode cache.
)


def _is_metadata_path(path: str) -> bool:
    """True if the path is workflow/runtime metadata (never implementation)."""
    return any(path.startswith(p) for p in _METADATA_PREFIXES)


def _touched_files_for_task(repo_root: Path, task_dir: Path,
                            commit_shas: list[str]) -> list[str]:
    """Return sorted unique file paths touched by the given commits.

    Filters out workflow metadata (see _METADATA_PREFIXES). Implementation
    files — including .laiath/scripts/, .laiath/workflow.md,
    .laiath/docs/, all of .claude/ — are included regardless of which task
    type.

    The previous boolean `include_laiath` toggle was removed because it
    over-corrected in both directions: True bled task metadata into
    inference-task design docs, False hid harness-task implementation.
    """
    files: set[str] = set()
    for sha in commit_shas:
        rc, out, _ = _run_git_command(
            ["show", "--stat", "--format=", "--name-only", sha], cwd=repo_root
        )
        if rc != 0:
            continue
        for line in out.splitlines():
            line = line.strip()
            if not line:
                continue
            if _is_metadata_path(line):
                continue
            files.add(line)
    return sorted(files)


def _commits_since_task_started(repo_root: Path, task_json: dict,
                                task_dir: Path) -> tuple[list[tuple[str, str]], bool]:
    """Best-effort: return ([(sha, subject)], name_matched).

    Strategy:
    1. `git log --since=<createdAt>` (or unbounded if createdAt empty).
    2. Filter by subjects containing task name/slug tokens.
    3. If filter matches something -> return (matched, True).
    4. If filter matches nothing AND createdAt is set -> return (all since, False).
    5. If filter matches nothing AND createdAt is empty -> return
       (last _COMMIT_FALLBACK_CAP commits, False). Prevents returning
       entire repo history.

    The caller (skill) treats name_matched=False as "scaffolder could not
    narrow the window — prune manually".
    """
    task_name = task_json.get("name") or task_json.get("id") or task_dir.name
    created_at = task_json.get("createdAt", "")
    since_args: list[str] = []
    if created_at:
        since_args = [f"--since={created_at}"]

    rc, out, _ = _run_git_command(
        ["log", "--oneline"] + since_args, cwd=repo_root
    )
    if rc != 0:
        return [], False

    commits: list[tuple[str, str]] = []
    for line in out.splitlines():
        parts = line.split(" ", 1)
        if len(parts) < 2:
            continue
        sha, subject = parts[0], parts[1]
        commits.append((sha, subject))

    slug_tokens = {task_name.lower(), task_dir.name.lower()}
    filtered = [
        (sha, sub) for sha, sub in commits
        if any(tok and tok in sub.lower() for tok in slug_tokens)
    ]
    if filtered:
        return filtered, True

    # Fallback path: no name match.
    if created_at:
        # createdAt bounded the window, return all commits in it.
        return commits, False
    # No createdAt AND no name match — cap to prevent repo-history bleed.
    return commits[:_COMMIT_FALLBACK_CAP], False


def cmd_design_scaffold(args: argparse.Namespace) -> int:
    """Gather context for a design-doc skill invocation.

    Does NOT write the design doc itself (that needs LLM reasoning and is the
    skill's job). Instead, prints a JSON blob to stdout containing:
      - task_dir, task_json, prd, acceptance, plan (contents if they exist)
      - commits (sha + subject) heuristically attributed to the task
      - touched_files (from those commits)
      - suggested_slug (derived from task name)
      - suggested_paths.design_doc (.laiath/tasks/<task>/design-doc.md)

    The skill (.claude/commands/laiath/task-design-doc.md) consumes this JSON
    as structured context, then writes the workspace design doc.
    """
    repo_root = get_repo_root()
    name_or_path = args.task

    task_dir = resolve_task_dir(name_or_path, repo_root)
    if not task_dir.is_dir():
        # Also accept an already-archived task name (archive/<month>/<name>)
        archive_dir = get_tasks_dir(repo_root) / "archive"
        if archive_dir.is_dir():
            matches = list(archive_dir.glob(f"*/{name_or_path}"))
            if matches:
                task_dir = matches[0]

    if not task_dir.is_dir():
        print(f"{RED}Error: Task not found: {name_or_path}{NC}", file=sys.stderr)
        return 1

    task_json: dict = load_task(task_dir) or {}

    def _read_if_exists(name: str) -> str:
        p = task_dir / name
        if p.is_file():
            try:
                return p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                return ""
        return ""

    prd = _read_if_exists("prd.md")
    acceptance = _read_if_exists("acceptance.md")
    plan = _read_if_exists("plan.md")

    # Gap #4: Respect SKIP_DESIGN_DOC consistently — hook honors it on auto-
    # trigger; scaffolder honors it on manual skill invocation too. User can
    # still force via --force flag.
    skip_marker_hits: list[str] = []
    force_scaffold = bool(getattr(args, "force", False))
    for field_name in ("description", "subject", "title"):
        val = task_json.get(field_name, "") or ""
        if "SKIP_DESIGN_DOC" in val:
            skip_marker_hits.append(f"task.json.{field_name}")
    if not force_scaffold and skip_marker_hits:
        print(
            f"{YELLOW}Error: Task has SKIP_DESIGN_DOC marker in "
            f"{', '.join(skip_marker_hits)}.{NC}",
            file=sys.stderr,
        )
        print(
            "  The design-doc skill is bypassed for this task by request.\n"
            "  To force scaffold generation anyway: add --force.",
            file=sys.stderr,
        )
        return 1

    commits, name_matched = _commits_since_task_started(
        repo_root, task_json, task_dir
    )
    commit_shas = [sha for sha, _ in commits]

    # _touched_files_for_task filters by path-class (metadata vs
    # implementation), not by directory prefix. See _METADATA_PREFIXES for
    # the taxonomy. Harness-task implementation (.laiath/scripts/, .claude/
    # hooks/, etc.) is included; task-metadata noise (.laiath/tasks/<x>/
    # task.json, .laiath/workspace/ runtime files, etc.) is excluded.
    touched = _touched_files_for_task(repo_root, task_dir, commit_shas)

    # Slug: prefer task.json.name/id, else dir name; strip leading date prefix.
    slug_raw = task_json.get("name") or task_json.get("id") or task_dir.name
    slug = re.sub(r"^\d{2}-\d{2}-", "", slug_raw).lower()
    slug = re.sub(r"[^a-z0-9\-]+", "-", slug).strip("-")

    # The is_harness_task heuristic is retained for informational purposes
    # (consumers may inspect it) but no longer affects routing — the design
    # doc always lands at .laiath/tasks/<task>/design-doc.md, co-located
    # with the task per HLD §2.1.
    laiath_touched = sum(1 for f in touched if f.startswith(".laiath/")
                          or f.startswith(".claude/"))
    is_harness_task = (
        len(touched) > 0 and laiath_touched * 2 > len(touched)
    )

    task_dir_rel = str(task_dir.relative_to(repo_root)).replace("\\", "/")
    suggested_paths = {
        "design_doc": f"{task_dir_rel}/design-doc.md",
    }

    scaffold = {
        "task_dir": task_dir_rel,
        "task_json": task_json,
        "prd": prd,
        "acceptance": acceptance,
        "plan": plan,
        "commits": [{"sha": sha, "subject": sub} for sha, sub in commits],
        "commits_name_matched": name_matched,
        "commits_capped": (not name_matched) and len(commits) == _COMMIT_FALLBACK_CAP,
        "touched_files": touched,
        "touched_files_empty": len(touched) == 0,
        "is_harness_task": is_harness_task,
        "has_prd": bool(prd.strip()),
        "suggested_slug": slug,
        "suggested_paths": suggested_paths,
    }

    print(json.dumps(scaffold, ensure_ascii=False, indent=2))
    return 0


_ACTIVE_KINDS = ("implement", "validate", "debug", "check", "audit")


def cmd_sync(args: argparse.Namespace) -> int:
    """Refresh task.json (status/phase/branch/commit/pr_url/ledger link); write only on change."""
    repo_root = get_repo_root()
    target_dir = resolve_task_dir(args.dir, repo_root)
    data = load_task(target_dir)
    if not data:
        print(f"{RED}Error: task.json not found at {target_dir}{NC}")
        return 1
    old = json.dumps(data, sort_keys=True)

    keep_git = getattr(args, "keep_git", False)
    if not keep_git:
        _, out, _ = _run_git_command(["branch", "--show-current"], cwd=repo_root)
        if out.strip():
            data["branch"] = out.strip()
    if not data.get("base_branch"):
        data["base_branch"] = worktree_base_branch(repo_root)
    if not keep_git:
        rc, out, _ = _run_git_command(["rev-parse", "--short", "HEAD"], cwd=repo_root)
        if rc == 0 and out.strip():
            data["commit"] = out.strip()

    ledger = os.environ.get("LAIATH_SUBTASKS_FILE") or str(target_dir / "subtasks.json")
    try:
        ledger = Path(ledger).resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError:
        pass
    meta = data.get("meta")
    if not isinstance(meta, dict):
        meta = data["meta"] = {}
    meta["subtasks_file"] = ledger

    kind = "other"
    if args.agent:
        try:
            from subtasks import default_kind
            kind = default_kind(args.agent)
        except Exception:
            pass
        if kind != "other":
            meta["phase_name"] = kind

    if args.status:
        data["status"] = args.status
    elif data.get("status") == "planning" and kind in _ACTIVE_KINDS:
        data["status"] = "in_progress"

    if args.pr_url == "auto":
        try:
            res = subprocess.run(
                ["gh", "pr", "view", "--json", "url", "-q", ".url"],
                cwd=repo_root, capture_output=True, text=True, timeout=20,
            )
            if res.returncode == 0 and res.stdout.strip():
                data["pr_url"] = res.stdout.strip()
        except Exception:
            pass
    elif args.pr_url:
        data["pr_url"] = args.pr_url

    if json.dumps(data, sort_keys=True) != old:
        data["updated_at"] = datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")
        save_task(target_dir, data)
    return 0


def cmd_set_base_commit(args: argparse.Namespace) -> int:
    """Record the validation base (the code before the task's changes) in task.json."""
    repo_root = get_repo_root()
    target_dir = resolve_task_dir(args.dir, repo_root)
    if not (target_dir / FILE_TASK_JSON).is_file():
        print(f"{RED}Error: task.json not found at {target_dir}{NC}")
        return 1
    data = load_task(target_dir)
    if not data:
        return 1

    try:
        rec = task_base.capture(repo_root, "manual", args.rev or "HEAD")
    except ValueError as e:
        print(f"{RED}Error: {e}{NC}", file=sys.stderr)
        return 1

    data[task_base.FIELD] = rec
    save_task(target_dir, data)

    print(f"{GREEN}✓ Base commit set to: {rec['sha']}{NC}")
    return 0


def cmd_set_type(args: argparse.Namespace) -> int:
    """Set meta.task_type on an existing task and print the STAGE-IO next line."""
    import task_types
    if args.type not in task_types.TYPES:
        print(f"{RED}Error: unknown task type {args.type!r} (one of: {', '.join(task_types.TYPES)}){NC}", file=sys.stderr)
        return 2
    repo_root = get_repo_root()
    target_dir = resolve_task_dir(args.dir, repo_root)
    if not (target_dir / FILE_TASK_JSON).is_file():
        print(f"{RED}Error: task.json not found at {target_dir}{NC}", file=sys.stderr)
        return 1
    data = load_task(target_dir)
    if not data:
        return 1
    meta = data.get("meta")
    if not isinstance(meta, dict):
        meta = data["meta"] = {}
    meta["task_type"] = args.type
    save_task(target_dir, data)
    print(f"task_type={args.type}")
    _print_stage_next(target_dir)
    return 0
