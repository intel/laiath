#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`pr_run_env`: recorded run environment and the shared run-confirm rule (pr-review tasks).

`pr-run-env.json` (schema `laiath.pr-run-env/v1`, written by pr_preflight.py):
`{"schema", "env": {NAME: value}, "path_prepend": [dir, ...]}`. `apply` fills gaps only, never overwrites.
`run_confirmed` is the one rule validation_status.py and repo_ult.py import for the run-confirm refusal.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import task_types  # noqa: E402

FILE = "pr-run-env.json"
CONFIRM_FILE = "pr-run-confirm.json"
SCHEMA = "laiath.pr-run-env/v1"
CONFIRM_SCHEMA = "laiath.pr-run-confirm/v1"


def _read(p: Path):
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def is_pr_review(task_dir) -> bool:
    return task_types.pipeline(task_types.task_type(task_dir)) == "pr-review"


def load(task_dir) -> dict | None:
    d = _read(Path(task_dir) / FILE)
    if d is None or d.get("schema") != SCHEMA:
        return None
    return d


def _norm(name: str) -> str:
    return name.upper() if os.name == "nt" else name


def apply(task_dir, environ) -> list[str]:
    """Fill absent env keys and prepend missing PATH dirs; returns the keys set. Never removes or overwrites."""
    if not is_pr_review(task_dir):
        return []
    rec = load(task_dir)
    if rec is None:
        return []
    have = {_norm(k) for k in environ}
    set_keys: list[str] = []
    env = rec.get("env")
    if isinstance(env, dict):
        for k, v in env.items():
            if not isinstance(k, str) or not k or _norm(k) in have:
                continue
            environ[k] = str(v)
            have.add(_norm(k))
            set_keys.append(k)
    added = 0
    pp = rec.get("path_prepend")
    if isinstance(pp, list):
        pkey = next((k for k in environ if _norm(k) == _norm("PATH")), "PATH")
        cur = [p for p in str(environ.get(pkey, "")).split(os.pathsep) if p]
        seen = {os.path.normcase(p) for p in cur}
        new = []
        for d in pp:
            if isinstance(d, str) and d and os.path.normcase(d) not in seen:
                new.append(d)
                seen.add(os.path.normcase(d))
        if new:
            environ[pkey] = os.pathsep.join(new + cur)
            added = len(new)
    print(f"PR-RUN-ENV applied={','.join(set_keys) or 'none'} path+={added}", file=sys.stderr)
    return set_keys


def run_confirmed(task_dir) -> tuple[bool, str]:
    """(True, "") iff pr-run-confirm.json answers `confirm` for the intake head_sha."""
    import pr_review

    c = _read(Path(task_dir) / CONFIRM_FILE)
    if c is None or c.get("schema") != CONFIRM_SCHEMA:
        return False, f"no {CONFIRM_FILE}"
    if c.get("answer") == "decline":
        return False, "declined"
    intake = pr_review.load_intake(Path(task_dir)) or {}
    head = str(intake.get("head_sha") or "")
    if c.get("answer") == "confirm" and head and c.get("head_sha") == head:
        return True, ""
    return False, f"confirm is for head {str(c.get('head_sha') or '')[:12]}"
