#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Task types and light routing (C-10).

Types: model-enable, feature-enable (heavy: the fixed enable pipeline, full scope);
pr-review (heavy, its own fixed review pipeline: `pipeline()` / `orchestration()` return "pr-review");
feature-lite, debug, doc, experiment, general (light: no scope; feature-lite is a small engine
feature on the lite flow (`.laiath/workflow.md` Lite Tasks)). `general` is the default for any other work
(harness changes, tooling, investigation): main picks the agents the work needs, no fixed pipeline.
An untyped task (no `meta.task_type`) is heavy. The orchestration mode is derived, never stored.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

TYPES = ("model-enable", "feature-enable", "feature-lite", "pr-review", "debug", "doc", "experiment", "general")
LIGHT = ("feature-lite", "debug", "doc", "experiment", "general")
PIPELINE = {"pr-review": "pr-review"}
_AGENTS = {
    "feature-lite": ["plan-lite", "implement", "kernel-design-impl", "check", "runner", "executor", "debug"],
    "debug": ["debug", "plan-lite", "implement", "check", "runner", "executor", "kernel-design-impl"],
    "doc": ["implement", "check"],
    "experiment": ["runner", "executor", "debug"],
}
LITE_TOKENS = {"FL": "feature-lite", "DL": "debug"}


def lite_kind(types):
    """`FL` / `DL` only when `types` is a list or tuple equal to `[tok]` for a key of LITE_TOKENS; a non-list (a bare string included), empty or mixed list -> None."""
    if isinstance(types, (list, tuple)) and len(types) == 1 and types[0] in LITE_TOKENS:
        return types[0]
    return None


def _load(p: Path):
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def task_type(task_dir) -> str | None:
    d = _load(Path(task_dir) / "task.json")
    meta = d.get("meta") if isinstance(d, dict) else None
    t = meta.get("task_type") if isinstance(meta, dict) else None
    return t if isinstance(t, str) and t else None


def is_light(t) -> bool:
    return t in LIGHT


def pipeline(t) -> str:
    """`pr-review` for the fixed review pipeline, `enable` for every other value (None included)."""
    return PIPELINE.get(t, "enable")


def agents(t) -> list[str]:
    return list(_AGENTS.get(t, []))


def orchestration(task_dir) -> str:
    """light -> direct; pr-review -> pr-review; heavy with any child carrying meta.stage_id -> epic; else scope."""
    task_dir = Path(task_dir)
    if is_light(task_type(task_dir)):
        return "direct"
    if pipeline(task_type(task_dir)) == "pr-review":
        return "pr-review"
    d = _load(task_dir / "task.json")
    children = d.get("children") if isinstance(d, dict) else None
    for name in children or []:
        cd = _load(task_dir.parent / str(name) / "task.json")
        meta = cd.get("meta") if isinstance(cd, dict) else None
        if isinstance(meta, dict) and meta.get("stage_id"):
            return "epic"
    return "scope"


def headless() -> bool:
    """True in a headless run (`LAIATH_HEADLESS_GOAL=1`); the same test as `epic.py` perf-followup and headless-main-gate.py."""
    return os.environ.get("LAIATH_HEADLESS_GOAL") == "1"


def default_mode(scope_json) -> str:
    """scope when any roadmap stage carries `path`; else epic when the roadmap has >= 2 stages, or 1 stage whose perf session is required; else scope. Accepts a dict or a scope.json path."""
    if not isinstance(scope_json, dict):
        scope_json = _load(Path(scope_json))
    if not isinstance(scope_json, dict):
        return "scope"
    rm = scope_json.get("roadmap")
    if not isinstance(rm, list):
        return "scope"
    if any(isinstance(x, dict) and "path" in x for x in rm):
        return "scope"
    if len(rm) >= 2:
        return "epic"
    if len(rm) == 1 and isinstance(rm[0], dict):
        import capabilities
        if capabilities.stage_perf_session(rm[0], scope_json.get("capabilities") or [])[0] == "required":
            return "epic"
    return "scope"


_FINISHED = ("completed", "done", "skipped")
_BRIEF_RES = (re.compile(r"^WP-(S\d+)([qp])\d+[a-z]?\.md$"), re.compile(r"^WP-BUILD-ULT-(S\d+)([qp])(?:-[\w.-]*)?\.md$"),
              re.compile(r"^WP-V(S\d+)([qp])\d+[a-z]?\.md$"))


def chosen_mode(task_dir) -> str:
    """epic when handoff.json has non-empty `stages`; scope when path-handoff.json exists; else a stored
    `roadmap_confirmed.mode`; else `default_mode(scope.json)`."""
    task_dir = Path(task_dir)
    h = _load(task_dir / "handoff.json")
    if isinstance(h, dict) and h.get("stages"):
        return "epic"
    if (task_dir / "path-handoff.json").exists():
        return "scope"
    rc = h.get("roadmap_confirmed") if isinstance(h, dict) else None
    mode = rc.get("mode") if isinstance(rc, dict) else None
    if mode in ("epic", "scope"):
        return mode
    return default_mode(task_dir / "scope" / "scope.json")


def path_cursor(task_dir):
    """(stage, session) of the first path-handoff.json entry that is not finished and has no `skip` block; None when none."""
    h = _load(Path(task_dir) / "path-handoff.json")
    for e in (h.get("stages") if isinstance(h, dict) else None) or []:
        if isinstance(e, dict) and e.get("status") not in _FINISHED and not e.get("skip"):
            return e.get("stage"), e.get("session")
    return None


def session_of(task_dir):
    """`meta.session` when set; else in path mode the cursor session, or `done` with no cursor; else None."""
    task_dir = Path(task_dir)
    d = _load(task_dir / "task.json")
    meta = d.get("meta") if isinstance(d, dict) else None
    s = meta.get("session") if isinstance(meta, dict) else None
    if isinstance(s, str) and s:
        return s
    if (task_dir / "path-handoff.json").exists():
        cur = path_cursor(task_dir)
        return cur[1] if cur else "done"
    return None


def brief_session(name):
    """(sid, "quality"|"perf") for a path-session brief file name, else None."""
    for rx in _BRIEF_RES:
        m = rx.match(str(name))
        if m:
            return m.group(1), "quality" if m.group(2) == "q" else "perf"
    return None


def case_session(case):
    """Sorted list of the sessions of the case's `wp:` ids (via brief_session on `<id>.md`)."""
    wp = case.get("wp") if isinstance(case, dict) else None
    if isinstance(wp, str):
        wp = [wp]
    out = {brief_session("%s.md" % w) for w in wp or []}
    out.discard(None)
    return sorted(out)
