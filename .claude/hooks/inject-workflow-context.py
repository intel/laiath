#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
SessionStart Hook — Inject bounded workflow context, enable-flow stage hint,
and active skill-routing pointers under WORKFLOW_CONTEXT_MAX_CHARS (8500).

Registered in `.claude/settings.json` on `SessionStart` (`startup`, `clear`,
`compact`) alongside `session-start.py` and `inject-guidelines-context.py`.
Runs under `python -I -S` (stdlib only).

Race-proof current-task rule:
  `session-start.py` is the sole owner of clearing this session's own pointer
  (`.laiath/.sessions/<sid>.task`; the legacy `.laiath/.current-task` only without a sid).
  Because sibling `SessionStart` command hooks execute in parallel,
  this hook NEVER mutates or unlinks a pointer file; instead
  `_is_stale_current_task(source)` treats the session pointer as absent in memory
  when `source in ("startup", "clear")` and `LAIATH_HEADLESS_GOAL != "1"`.
"""

import warnings
warnings.filterwarnings("ignore")

import json
import os
import subprocess
import sys
from pathlib import Path

if sys.platform == "win32":
    import io as _io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    elif hasattr(sys.stdout, "detach"):
        sys.stdout = _io.TextIOWrapper(sys.stdout.detach(), encoding="utf-8", errors="replace")  # type: ignore[union-attr]

HOOK_DIR = Path(__file__).resolve().parent
if str(HOOK_DIR) not in sys.path:
    sys.path.insert(0, str(HOOK_DIR))

WORKFLOW_CONTEXT_MAX_CHARS = 8500
WORKFLOW_CONTEXT_MAX_BYTES = 9500
STARTUP_TYPE = "startup"
ON_DEMAND_NAMES_MAX = 200  # the digest names every principle section; this list is only a hint
_ON_DEMAND_FALLBACK = (
    "Load on demand: `python .laiath/scripts/context_load.py more \"<heading>\"`, for example "
    "\"Rule 3\" (record state before tests), \"Rule 4\" (one laiath-api server), \"Task Development Flow\", "
    "\"Dependencies and access\", \"Session End\", \"Quick Reference\"."
)


def _on_demand(state_dir: Path) -> str:
    """On-demand index generated from the workflow.md headings outside the startup slice
    (`context_load.headings_brief`); the fixed text when that is unavailable."""
    try:
        import re
        from context_load import headings_brief
        try:  # headings the digest already points to need no second mention here
            digest = (state_dir / "workflow-digest.md").read_text(encoding="utf-8")
        except OSError:
            digest = ""
        named = re.findall(r'context_load\.py more "([^"<]+)"', digest)
        names = headings_brief(state_dir, limit=ON_DEMAND_NAMES_MAX, exclude=named).strip()
    except Exception:
        names = ""
    if not names:
        return _ON_DEMAND_FALLBACK
    return ("Load on demand: `python .laiath/scripts/context_load.py more \"<heading>\"`; sections: "
            + names + ".")


SKILL_INDEX_BLOCK = (
    "<skill-index>\n"
    "Active skill routing: read `.harness/INDEX.md` for general, debug, validation, and governance skills; "
    "SYCL-ESIMD kernel skills live in `.harness/INDEX-kernel.md` (`kernel-design-impl` only — do not load in main).\n"
    "</skill-index>\n\n"
)

_DROP_ORDER = ("enable-flow", "workflow")
_DROPPED_MARK = "[inject-workflow-context] section dropped:"
_DROP_POINTER = {
    "enable-flow": "Run `python .laiath/scripts/stage_io.py order --brief`.",
    "workflow": "Read .laiath/workflow.md, or run `python .laiath/scripts/context_load.py more \"<heading>\"`.",
}


def should_skip_injection() -> bool:
    return (
        os.environ.get("CLAUDE_NON_INTERACTIVE") == "1"
        or os.environ.get("OPENCODE_NON_INTERACTIVE") == "1"
    )


def _read_hook_source() -> str:
    try:
        raw = (sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read())
        if not raw.strip():
            return ""
        return str(json.loads(raw).get("source", ""))
    except Exception:
        return ""


def _is_stale_current_task(source: str) -> bool:
    """Pure read-only predicate matching `session-start.py:_clear_stale_current_task`.
    Never unlinks a pointer file (session or legacy) on disk."""
    return source in ("startup", "clear") and os.environ.get("LAIATH_HEADLESS_GOAL") != "1"


def read_file(path: Path, fallback: str = "") -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (FileNotFoundError, PermissionError, OSError):
        return fallback


def _resolve_task_dir(state_dir: Path, ref: str) -> Path:
    if Path(ref).is_absolute():
        return Path(ref)
    norm = ref.replace("\\", "/")
    if norm.startswith(".laiath/"):
        return state_dir.parent / norm
    return state_dir / "tasks" / ref


def _scripts_dir(project_dir: Path) -> Path:
    cand = project_dir / ".laiath" / "scripts"
    if cand.is_dir():
        return cand
    return Path(__file__).resolve().parents[2] / ".laiath" / "scripts"


def _light_workflow(state_dir: Path, ignore_current_task: bool = False) -> str:
    """Workflow slice from `context_load.render`: the task's configured type slice when active
    and typed, else the bounded `startup` slice plus the on-demand index. Returns '' on error or when
    the slice finds none of its headings in `workflow.md`."""
    try:
        scripts_dir = str(_scripts_dir(state_dir.parent))
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from context_load import _data, render
        ref = ""
        if not ignore_current_task:
            try:
                import _task_pointer
                ref = _task_pointer.read_current_task(state_dir.parent) or ""
            except OSError:
                ref = ""
        if ref:
            task_dir = _resolve_task_dir(state_dir, ref)
            from task_types import task_type
            t = task_type(task_dir)
            types = _data(state_dir / "context-types.json" if (state_dir / "context-types.json").is_file() else None).get("types", {})
            if t and t in types:
                out = render(t, state_dir, task_dir=task_dir)
                found = [ln for ln in out.splitlines() if ln.startswith("#")
                         and not ln.startswith("# Workflow context") and ln != "## Load on demand"]
                if out != read_file(state_dir / "workflow.md") and found:
                    return out
        out = render(STARTUP_TYPE, state_dir)
        found = [ln for ln in out.splitlines() if ln.startswith("#")
                 and not ln.startswith("# Workflow context") and ln != "## Load on demand"]
        if out == read_file(state_dir / "workflow.md") or not found:
            return ""
        head = f"# Workflow context ({STARTUP_TYPE} task, light)"
        out = out.replace(head, "# Workflow context (session start: no current task, or untyped task)", 1)
        return out + "\n" + _on_demand(state_dir) + "\n"
    except Exception:
        return ""


def _enable_flow(state_dir: Path, ignore_current_task: bool = False) -> str:
    """Enable-flow hint: no current task -> `stage_io.py order --ids` (ids + titles only: the full `--brief` rows overflow the budget); a heavy (or untyped)
    non-stage task -> `stage_io.py next <task_dir>`; '' for light types, stage children, a
    missing stage-io.json / stage_io.py, nonzero exit, or any error."""
    try:
        scripts = _scripts_dir(state_dir.parent)
        script = scripts / "stage_io.py"
        stage_json = state_dir / "stage-io.json"
        if not stage_json.is_file():
            stage_json = scripts.parent / "stage-io.json"
        if not script.is_file() or not stage_json.is_file():
            return ""
        ref = ""
        if not ignore_current_task:
            import _task_pointer
            ref = _task_pointer.read_current_task(state_dir.parent) or ""
        if not ref:
            args = ["order", "--ids"]
        else:
            task_dir = _resolve_task_dir(state_dir, ref)
            if not task_dir.is_dir():
                args = ["order", "--ids"]
            else:
                try:
                    meta = (json.loads((task_dir / "task.json").read_text(encoding="utf-8")) or {}).get("meta") or {}
                except (OSError, json.JSONDecodeError):
                    meta = {}
                if isinstance(meta, dict) and meta.get("stage_id"):
                    return ""
                if str(scripts) not in sys.path:
                    sys.path.insert(0, str(scripts))
                from task_types import is_light, task_type
                if is_light(task_type(task_dir)):
                    return ""
                args = ["next", str(task_dir)]
        r = subprocess.run([sys.executable, str(script), *args],
                           capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15)
        return r.stdout.strip() if r.returncode == 0 else ""
    except Exception:
        return ""


def _size_gate(sections: list) -> list:
    def total() -> str:
        return "".join(t for _, t in sections)

    def over_budget() -> bool:
        joined = total()
        return len(joined) > WORKFLOW_CONTEXT_MAX_CHARS or len(joined.encode("utf-8")) > WORKFLOW_CONTEXT_MAX_BYTES

    joined_n = len(total())

    for tag in _DROP_ORDER:
        if not over_budget():
            break
        for i, (tg, text) in enumerate(sections):
            if tg == tag:
                n = len(text)
                sections[i] = (
                    tg,
                    f"<{tg}>\n{_DROPPED_MARK} {n} chars, the joined context was {joined_n} chars, over "
                    f"WORKFLOW_CONTEXT_MAX_CHARS ({WORKFLOW_CONTEXT_MAX_CHARS}). "
                    f"{_DROP_POINTER[tg]}\n</{tg}>\n\n",
                )
    return sections


def main() -> None:
    if should_skip_injection():
        sys.exit(0)

    try:
        from _sidechain import is_sidechain, read_hook_payload
        payload = read_hook_payload()
        sidechain = is_sidechain(payload)
    except ImportError:
        try:
            raw = (sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read())
            payload = json.loads(raw) if raw.strip() else {}
            if not isinstance(payload, dict):
                payload = {}
        except Exception:
            payload = {}
        tp = str(payload.get("agent_transcript_path") or payload.get("transcript_path") or "").replace("\\", "/")
        sidechain = bool(payload.get("agent_id") or "agent_type" in payload or "/subagents/agent-" in tp)
    if sidechain:
        sys.exit(0)
    try:
        import _task_pointer as _tpp
        _tpp.set_payload(payload)
    except Exception:
        pass
    source = str(payload.get("source", ""))
    ignore_current_task = _is_stale_current_task(source)

    project_dir = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
    state_dir = project_dir / ".laiath"

    light = _light_workflow(state_dir, ignore_current_task=ignore_current_task)
    workflow_content = light or read_file(state_dir / "workflow.md", "No workflow.md found")

    sections = [("workflow", f"<workflow>\n{workflow_content}\n</workflow>\n\n")]

    enable_flow = _enable_flow(state_dir, ignore_current_task=ignore_current_task)
    if enable_flow:
        sections.append(("enable-flow", f"<enable-flow>\n{enable_flow}\n</enable-flow>\n\n"))

    sections.append(("skill-index", SKILL_INDEX_BLOCK))
    sections = _size_gate(sections)

    result = {
        "hookSpecificOutput": {
            "hookEventName": "SessionStart",
            "additionalContext": "".join(t for _, t in sections),
        }
    }
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
