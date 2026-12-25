#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Context by task type (C-11).

`render <type>` -> the workflow context for a task type, sliced from `.laiath/workflow.md`
by heading according to `.laiath/context-types.json` (data only; a new type is a JSON edit).
An untyped task or unknown type falls back to the bounded `startup` slice (or raw `workflow.md`
only when no configured heading matches).
`more <topic>` -> the text of one workflow.md heading (or a `topics` file), on demand;
an unknown topic exits 2 and prints the topic list.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

_STATE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
_HEAD = re.compile(r"^(#{1,6}) (.*)$")


def _data(types_path=None) -> dict:
    p = Path(types_path or os.environ.get("LAIATH_CONTEXT_TYPES") or _STATE_DIR / "context-types.json")
    return json.loads(p.read_text(encoding="utf-8"))


def _workflow(state_dir) -> str:
    return (Path(state_dir) / "workflow.md").read_text(encoding="utf-8")


def _headings(lines):
    """[(index, level, title)] for markdown headings outside code fences."""
    out, fence = [], False
    for i, l in enumerate(lines):
        if l.lstrip().startswith("```"):
            fence = not fence
            continue
        m = None if fence else _HEAD.match(l)
        if m:
            out.append((i, len(m.group(1)), m.group(2).strip()))
    return out


def _slice(text: str, match) -> str | None:
    """Section whose heading line satisfies match(level, title), up to the next heading of
    the same or a higher level; None when absent."""
    lines = text.split("\n")
    hs = _headings(lines)
    for k, (i, lvl, title) in enumerate(hs):
        if match(lvl, title):
            j = next((b for b, bl, _ in hs[k + 1:] if bl <= lvl), len(lines))
            return "\n".join(lines[i:j]).rstrip("\n")
    return None


def _key_match(key: str):
    lvl = len(key) - len(key.lstrip("#"))
    want = key.lstrip("#").strip()
    return lambda l, t: l == lvl and t.startswith(want)


ON_DEMAND_MAX = 8


def _current_task_dir(state_dir: Path) -> str | None:
    """Task dir of the session pointer, only when a hook process already loaded `_task_pointer`; else None."""
    mod = sys.modules.get("_task_pointer")
    if mod is None:
        return None
    try:
        ref = mod.read_current_task(state_dir.parent) or ""
        for cand in (state_dir.parent / ref, state_dir / "tasks" / ref):
            if ref and cand.is_dir():
                return str(cand)
    except Exception:
        return None
    return None


def _on_demand(spec: dict, state_dir: Path, task_dir) -> tuple[list[str], str | None]:
    """(paths, fallback reason): the resolver's list for the main agent, else the `files:` hints."""
    import doc_resolve
    hints = doc_resolve.type_files(spec, "main")
    task_dir = task_dir or _current_task_dir(state_dir)
    if not task_dir:
        return hints, None
    try:
        import doc_resolve
        res = doc_resolve.resolve(task_dir, "main", repo_root=state_dir.parent)
        notes = [n for n in res.get("notes", []) if n.startswith("LOAD-FALLBACK")]
        paths = [r["path"] for r in res.get("rows", [])][:ON_DEMAND_MAX]
        if notes:
            return hints, notes[0][len("LOAD-FALLBACK "):].strip()[:120]
        if not paths:
            return hints, "empty"
        return paths, None
    except Exception as exc:  # fail open, visibly
        return hints, f"resolver-error {type(exc).__name__}"


def render(type_, state_dir=None, types_path=None, task_dir=None) -> str:
    state_dir = Path(state_dir or _STATE_DIR)
    wf = _workflow(state_dir)
    types = _data(types_path).get("types", {})
    spec = types.get(type_) if type_ else None
    label = f"{type_} task, light"
    if not isinstance(spec, dict):
        spec = types.get("startup")
        label = "startup task, light"
    if not isinstance(spec, dict) or spec.get("full"):
        return wf
    secs = []
    for key in spec.get("headings", []):
        sec = _slice(wf, _key_match(key))
        if sec:
            secs.append(sec)
    if not secs:
        return wf
    parts = [f"# Workflow context ({label})",
             "Only the sections this task type needs are loaded. For anything else run "
             "`python .laiath/scripts/context_load.py more <topic>` (a workflow.md heading "
             "or a topic name; an unknown topic lists the available ones).",
             *secs]
    files, fallback = _on_demand(spec, state_dir, task_dir)
    if files:
        head = "## Load on demand"
        if fallback:
            head += f"\nLOAD-FALLBACK {fallback}"
        parts.append(head + "\n" + "\n".join(f"- {f}" for f in files))
    return "\n\n".join(parts) + "\n"


def _topics(wf: str, data: dict) -> list[str]:
    names = [t for _i, _l, t in _headings(wf.split("\n"))]
    return names + sorted(data.get("topics", {}))


_BOOTSTRAP_SECTIONS = ("table of contents", "quick start", "session start process")


def headings_brief(state_dir=None, types_path=None, limit: int = 600, exclude=()) -> str:
    """Heading names of workflow.md sections outside the startup slice, joined, at most `limit` chars.

    Skips the table of contents and the bootstrap sections (Quick Start, Session Start Process) with
    their children, and the children of startup sections: the SessionStart hooks already show or do those. `exclude` names further headings
    (e.g. those a digest already points to) so the budget goes to the rest."""
    state_dir = Path(state_dir or _STATE_DIR)
    wf = _workflow(state_dir)
    startup = {h.lstrip("#").strip().lower() for h in _data(types_path)["types"]["startup"]["headings"]}
    ex = tuple(e.strip().lower() for e in exclude if e.strip())  # `more` also matches a heading prefix
    names, in_bootstrap, in_startup = [], False, False
    for _i, lvl, t in _headings(wf.split("\n")):
        if lvl == 2:
            in_bootstrap = t.lower().startswith(_BOOTSTRAP_SECTIONS)
            in_startup = t.lower() in startup  # its children are part of the startup slice
        if lvl in (2, 3) and not in_bootstrap and not (lvl == 3 and in_startup) and t.lower() not in startup and not (ex and t.lower().startswith(ex)):
            names.append(t)
    out = ""
    for n in names:
        nxt = f"{out}; {n}" if out else n
        if len(nxt) > limit:
            break
        out = nxt
    return out


def more(topic: str, state_dir=None, types_path=None) -> str:
    """Text for `topic`; raises KeyError(topic list text) when unknown."""
    state_dir = Path(state_dir or _STATE_DIR)
    wf = _workflow(state_dir)
    data = _data(types_path)
    want = (topic or "").strip().lstrip("#").strip().lower()
    if want:
        f = data.get("topics", {}).get(want)
        if f:
            return (state_dir.parent / f).read_text(encoding="utf-8")
        sec = _slice(wf, lambda l, t: t.lower() == want) or \
            _slice(wf, lambda l, t: t.lower().startswith(want))
        if sec:
            return sec
    raise KeyError("\n".join(_topics(wf, data)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("render", "more", "headings"))
    ap.add_argument("arg", nargs="?", default="", help="topic or type (not used by headings)")
    ap.add_argument("--brief", action="store_true", help="headings: names outside the startup slice, <= 600 chars")
    ap.add_argument("--types", help="context-types.json to use (default env LAIATH_CONTEXT_TYPES or .laiath/)")
    ap.add_argument("--task", help="task dir whose doc list the resolver serves (render only)")
    ap.add_argument("--state-dir", help=".laiath dir holding workflow.md (default: this repo)")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "headings":
            sys.stdout.buffer.write((headings_brief(a.state_dir, a.types) + "\n").encode("utf-8"))
        elif a.cmd == "render":
            sys.stdout.buffer.write(render(a.arg, a.state_dir, a.types, a.task).encode("utf-8"))
        else:
            sys.stdout.buffer.write(more(a.arg, a.state_dir, a.types).encode("utf-8"))
            sys.stdout.buffer.write(b"\n")
        return 0
    except KeyError as e:
        msg = f"unknown topic {a.arg!r}; topics:\n{e.args[0]}\n"
        sys.stdout.buffer.write(msg.encode("utf-8"))
        return 2


if __name__ == "__main__":
    sys.exit(main())
