#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""LAIATH_GPU_SYNC hook for exec=local (plan.md D3): pick the tree for a commit, verify it, print the
SYNCED / EXEC lines `validation_status.py` parses.

Env in: LAIATH_SYNC_COMMIT (full sha), LAIATH_CASE_CMD, LAIATH_TASK_DIR (repo-relative),
optional LAIATH_SYNC_TREE=base. Exit 0 ok / 1 refused (reason on stderr, never a SYNCED line).
Read-only git calls plus baseline_worktree.py; never edits a tree.
Contract of the three hooks: docs/harness/gpu-sync-contract.md.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = Path(__file__).resolve().parents[2]


def _default_runner(cmd: list, cwd=None):
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def _fail(msg: str) -> int:
    print(f"local_sync: {msg}", file=sys.stderr)
    return 1


def main(argv=None, env=None, runner=None) -> int:
    env = os.environ if env is None else env
    runner = runner or _default_runner
    commit = (env.get("LAIATH_SYNC_COMMIT") or "").strip()
    case_cmd = env.get("LAIATH_CASE_CMD") or ""
    task_rel = (env.get("LAIATH_TASK_DIR") or "").strip()

    if not task_rel or Path(task_rel).is_absolute() or task_rel.startswith(("/", "\\")):
        return _fail("task-dir-empty")
    task_dir = (ROOT / task_rel).resolve()
    try:
        task_dir.relative_to(ROOT.resolve())
    except ValueError:
        return _fail("task-dir-empty (outside trusted root)")
    intake_path = task_dir / "pr-intake.json"
    if not intake_path.is_file():
        return _fail("intake-missing")
    try:
        intake = json.loads(intake_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        return _fail(f"intake-missing (unreadable: {e})")
    if not commit:
        return _fail("commit-missing")

    if commit == intake.get("head_sha") and env.get("LAIATH_SYNC_TREE") != "base":
        tree = str(intake.get("worktree") or "")
        if not tree:
            return _fail("intake-missing (no worktree)")
    else:
        rc, out, err = runner([sys.executable, str(SCRIPTS / "baseline_worktree.py"), str(task_dir),
                               "--base", commit], None)
        tree = ""
        for line in out.splitlines():
            if line.startswith("BASELINE_WORKTREE="):
                tree = line.split("=", 1)[1].strip()
        if rc != 0 or not tree:
            return _fail(f"baseline-worktree-failed rc={rc} {(err or out).strip()[:200]}")

    rc, head, err = runner(["git", "-C", tree, "rev-parse", "HEAD"], None)
    if rc != 0 or head.strip() != commit:
        return _fail(f"head-mismatch tree={tree} head={head.strip()} want={commit}")
    rc, st, err = runner(["git", "-C", tree, "status", "--porcelain", "--untracked-files=no"], None)
    if rc != 0:
        return _fail(f"status-failed {err.strip()[:200]}")
    if st.strip():
        return _fail(f"tree-dirty {tree}: {st.strip().splitlines()[0]}")

    posix = Path(tree).as_posix()
    if "'" in posix:
        return _fail("quote-in-path")
    print(f"SYNCED {commit}")
    print(f"EXEC cd '{posix}' && {case_cmd}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
