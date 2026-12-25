# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Resolve the advisory doc list for one agent dispatch (pure, read-only).

    python3 .laiath/scripts/doc_resolve.py --task <task-dir> --agent <type> [--stage <s>] [--wp <n>]
    python3 .laiath/scripts/doc_resolve.py --lint-index
    python3 .laiath/scripts/doc_resolve.py check <task-dir>    # validate context-plan.yaml, exit 1 on problems

Order of the printed rows (dedup by path): plan pins, normative docs, score-ranked docs, legacy
`<agent>.jsonl` / `spec.jsonl` entries, the type's `files:` from `.laiath/context-types.json`.
Row format: `path | reason | bytes | mode | verified`. At most MAX_PATHS paths are listed; a doc of at most
INLINE_MAX_BYTES is mode `inline`, a larger one `read`. A listed path that does not exist prints
`MISSING <path>`; a cut list prints a `TRUNCATED` line. Design: docs/architecture/jit-doc-loading.md.
The `inputs` hashes of a context plan (scope_sha, plan_sha, plan_lite_sha, wp_sha) are optional and are written by
the plan agent by hand, not by a script; an empty or missing hash means "not pinned" and `stale_inputs` skips it
(a plan-lite task has no plan.md and a task may have no wp briefs yet), so an empty value is not a defect.
No network, no writes. The repo root is the nearest ancestor holding `.git` (file or directory),
never the `.laiath/.current-task` pointer.
"""
from __future__ import annotations

import argparse
import datetime
import fnmatch
import hashlib
import json
import os
import sys
from pathlib import Path

try:
    import yaml
except ImportError:  # reported by main as LOAD-FALLBACK yaml-missing
    yaml = None

ADVISORY_BANNER = (
    "DOCS-ADVISORY: This list is a starting set, not a limit. Search and read any other repo doc you need "
    "(git grep -n, Glob). Docs may be out of date: judge each against the code and what actually runs; "
    "the code and measured truth win. If a doc is stale or two docs conflict, add a line to your report: "
    "HARNESS-GAP: <doc path>:<line> | stale|conflict | <what you saw, evidence file:line>. "
    "Main records it with gap_record.py add. Then print: Loaded: <paths you read>."
)

MAX_PATHS = 12
INLINE_MAX_BYTES = 4000
INDEX_REL = "docs/_doc-index.yaml"
CONTEXT_TYPES_REL = ".laiath/context-types.json"

KNOWN_AGENTS = {
    "implement", "check", "debug", "research", "red-team", "task-done-audit", "scope", "plan",
    "plan-lite", "kernel-design-impl", "kernel-implement", "runner", "executor", "profiling",
    "kernel-perf-optimization", "main",
}
KNOWN_STAGES = {"scope", "design", "implement", "check", "debug", "validate", "research", "review"}
KNOWN_CLASSES = {"normative", "guide", "reference-only", "archive"}
PLAN_SCHEMA = "laiath.context-plan/v1"
MAX_PINS = 5


def find_repo_root(start: str | Path) -> Path | None:
    """Nearest ancestor holding `.git` (file or directory)."""
    current = Path(start).resolve()
    while True:
        if (current / ".git").exists():
            return current
        if current == current.parent:
            return None
        current = current.parent


def _load_yaml(path: Path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_index(root: Path) -> list[dict] | None:
    """Index entries, or None when the sidecar file is absent."""
    path = root / INDEX_REL
    if not path.is_file():
        return None
    data = _load_yaml(path)
    if isinstance(data, dict):
        data = data.get("docs", [])
    return [e for e in (data or []) if isinstance(e, dict) and e.get("path")]


def _as_list(value) -> list:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def type_files(spec, agent: str | None) -> list[str]:
    """Paths of a type's `files:` list for one agent: a string entry is for any agent, an object
    {"path": ..., "agent": [...]} only for the listed agents."""
    out: list[str] = []
    for item in _as_list((spec or {}).get("files")):
        if isinstance(item, dict):
            agents = _as_list(item.get("agent"))
            if item.get("path") and (not agents or agent is None or agent in agents):
                out.append(str(item["path"]))
        elif isinstance(item, str):
            out.append(item)
    return out


def _matches(entry: dict, key: str, value: str | None) -> bool:
    """An absent or empty filter list means any; an absent query value matches everything."""
    allowed = _as_list(entry.get(key))
    return not allowed or value is None or value in allowed


def _glob_hit(pattern: str, path: str) -> bool:
    return fnmatch.fnmatch(path, pattern) or fnmatch.fnmatch(pattern, path)


def _read_json(path: Path) -> dict:
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _task_meta(task_dir: Path) -> tuple[str | None, str | None]:
    meta = _read_json(task_dir / "task.json").get("meta") or {}
    return meta.get("task_type"), meta.get("phase_name")


def _wp_globs(task_dir: Path, wp: str | None) -> list[str]:
    """Path globs from the `## Files` section of the dispatched brief."""
    if not wp:
        return []
    wp_dir = task_dir / "wp"
    for name in (wp, f"WP{wp}"):
        brief = wp_dir / f"{name}.md"
        if brief.is_file():
            break
    else:
        return []
    globs: list[str] = []
    in_files = False
    for line in brief.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            in_files = line.strip() == "## Files"
            continue
        if in_files and line.lstrip().startswith("-"):
            for chunk in line.split("`")[1::2]:
                if "/" in chunk or "*" in chunk:
                    globs.append(chunk)
    return globs


def _pins(plan: dict, agent: str, stage: str | None, wp: str | None) -> list[dict]:
    stages = plan.get("stages") or {}
    out: list[dict] = []
    for block in (stages.get(agent), stages.get("default")):
        if not isinstance(block, dict):
            continue
        out += _as_list(block.get("pins"))
        for key in (wp, f"WP{wp}" if wp else None, stage):
            sub = block.get(key) if key else None
            if isinstance(sub, dict):
                out += _as_list(sub.get("pins"))
    return [p for p in out if isinstance(p, dict) and p.get("path")]


def _legacy_entries(task_dir: Path, agent: str) -> list[dict]:
    out: list[dict] = []
    for name in (f"{agent}.jsonl", "spec.jsonl"):
        path = task_dir / name
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            target = rec.get("file") or rec.get("path") if isinstance(rec, dict) else None
            if target:
                out.append({"path": target, "why": rec.get("reason") or name, "mode": rec.get("mode")})
    return out


def _ranked(index: list[dict], topics: set[str], globs: list[str], agent: str, stage: str | None,
            task_type: str | None) -> list[tuple[int, dict]]:
    scored = []
    for e in index:
        if e.get("class") in ("archive", "reference-only", "normative"):
            continue
        if not (_matches(e, "agent", agent) and _matches(e, "stage", stage) and _matches(e, "task-type", task_type)):
            continue
        score = 2 * len(topics & set(_as_list(e.get("topics"))))
        score += sum(1 for pat in _as_list(e.get("paths")) for g in globs if _glob_hit(pat, g) or _glob_hit(g, pat))
        if score > 0:
            scored.append((score, e))
    scored.sort(key=lambda t: (-t[0], t[1]["path"]))
    return scored


def resolve(task_dir: str | Path, agent: str, stage: str | None = None, wp: str | None = None,
            repo_root: str | Path | None = None) -> dict:
    """Return {"rows": [...], "missing": [...], "notes": [...]} for the dispatch (no writes)."""
    root = Path(repo_root) if repo_root else find_repo_root(Path.cwd())
    notes: list[str] = []
    if root is None:
        return {"rows": [], "missing": [], "notes": ["LOAD-FALLBACK repo-root-missing"]}
    task_path = Path(task_dir)
    if not task_path.is_absolute():
        task_path = root / task_path
    if not task_path.is_dir():
        return {"rows": [], "missing": [], "notes": [f"LOAD-FALLBACK task-dir-missing {task_dir}"]}

    task_type, phase_name = _task_meta(task_path)
    stage = stage or phase_name
    plan_file = task_path / "context-plan.yaml"
    plan = (_load_yaml(plan_file) or {}) if plan_file.is_file() else {}
    if not isinstance(plan, dict):
        plan = {}
    topics = set(_as_list(plan.get("topics")))
    globs = [g for g in _as_list(plan.get("globs"))] + _wp_globs(task_path, wp)
    exclude = {os.path.normpath(p) for p in _as_list(plan.get("exclude"))}
    index = load_index(root)
    if index is None:
        notes.append(f"LOAD-FALLBACK index-missing {INDEX_REL}")
        index = []
    by_path = {e["path"]: e for e in index}

    candidates: list[tuple[str, str, str | None, bool]] = []  # path, reason, mode hint, excludable

    for pin in _pins(plan, agent, stage, wp):
        candidates.append((pin["path"], f"pin: {pin.get('why', '')}".strip(), pin.get("mode"), False))
    for e in sorted(index, key=lambda x: x["path"]):
        if e.get("class") == "normative" and _matches(e, "agent", agent) and _matches(e, "stage", stage) \
                and _matches(e, "task-type", task_type):
            candidates.append((e["path"], "normative", None, True))
    for _, e in _ranked(index, topics, globs, agent, stage, task_type):
        candidates.append((e["path"], "ranked: topic/path match", None, True))
    for rec in _legacy_entries(task_path, agent):
        candidates.append((rec["path"], f"legacy list: {rec['why']}", rec["mode"], True))
    types = _read_json(root / CONTEXT_TYPES_REL).get("types") or {}
    for path in type_files(types.get(task_type), agent):
        candidates.append((path, f"type files: {task_type}", None, True))

    # One hop of `requires` after each indexed candidate, in place.
    expanded: list[tuple[str, str, str | None, bool]] = []
    for cand in candidates:
        expanded.append(cand)
        for req in _as_list((by_path.get(cand[0]) or {}).get("requires")):
            expanded.append((req, f"required by {cand[0]}", None, True))

    rows: list[dict] = []
    missing: list[str] = []
    seen: set[str] = set()
    dropped = 0
    for path, reason, mode, excludable in expanded:
        norm = os.path.normpath(path)
        if norm in seen or (excludable and norm in exclude):
            continue
        seen.add(norm)
        target = root / norm
        if not target.exists():
            missing.append(path)
            continue
        if len(rows) >= MAX_PATHS:
            dropped += 1
            continue
        nbytes = target.stat().st_size if target.is_file() else None
        if target.is_dir():
            row_mode = "read"
        else:
            row_mode = "inline" if nbytes <= INLINE_MAX_BYTES and mode != "read" else "read"
        verified = (by_path.get(norm) or by_path.get(path) or {}).get("verified")
        rows.append({
            "path": path, "reason": reason, "bytes": "directory" if nbytes is None else nbytes,
            "mode": row_mode, "verified": str(verified) if verified else "-",
        })
    stale = stale_inputs(plan, task_path)
    if stale:
        notes.append(f"CONTEXT-PLAN-STALE {', '.join(stale)}; plan must refresh pins")
    if dropped:
        notes.append(f"TRUNCATED {dropped} paths beyond cap {MAX_PATHS}")
    return {"rows": rows, "missing": missing, "notes": notes}


def _sha(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None


def _wp_brief(task_dir: Path, key: str) -> Path:
    for name in (key, f"WP{key}"):
        brief = task_dir / "wp" / f"{name}.md"
        if brief.is_file():
            return brief
    return task_dir / "wp" / f"{key}.md"


def stale_inputs(plan: dict, task_dir: Path) -> list[str]:
    """Names of the `inputs` hashes of a context plan that no longer match the files."""
    inputs = plan.get("inputs")
    if not isinstance(inputs, dict):
        return []
    out: list[str] = []
    for field, rel in (
        ("scope_sha", "scope/scope.json"), ("plan_sha", "plan.md"), ("plan_lite_sha", "plan-lite.md")):
        if inputs.get(field) and _sha(task_dir / rel) != str(inputs[field]):
            out.append(rel)
    wp_sha = inputs.get("wp_sha")
    if isinstance(wp_sha, dict):
        for key, want in wp_sha.items():
            brief = _wp_brief(task_dir, str(key))
            if _sha(brief) != str(want):
                out.append(f"wp/{brief.name}")
    return out


def check_plan(task_dir: Path, root: Path) -> list[str]:
    """Problems of `<task>/context-plan.yaml`: one line each; empty when valid."""
    plan_file = task_dir / "context-plan.yaml"
    if not plan_file.is_file():
        return [f"context-plan.yaml missing in {task_dir}"]
    try:
        plan = _load_yaml(plan_file)
    except Exception as exc:
        return [f"context-plan.yaml unreadable: {exc}"]
    if not isinstance(plan, dict):
        return ["context-plan.yaml is not a mapping"]
    problems: list[str] = []
    if plan.get("schema") != PLAN_SCHEMA:
        problems.append(f"schema must be {PLAN_SCHEMA}, got {plan.get('schema')!r}")
    if plan.get("inputs") is not None and not isinstance(plan.get("inputs"), dict):
        problems.append("inputs must be a mapping (scope_sha, plan_sha, plan_lite_sha, wp_sha) when present")

    def check_pins(label: str, pins) -> None:
        pins = _as_list(pins)
        if len(pins) > MAX_PINS:
            problems.append(f"{label}: {len(pins)} pins, max {MAX_PINS}")
        for pin in pins:
            if not isinstance(pin, dict) or not pin.get("path"):
                problems.append(f"{label}: pin without path")
                continue
            if not (root / os.path.normpath(pin["path"])).exists():
                problems.append(f"{label}: pin path missing {pin['path']}")
            if not str(pin.get("why") or "").strip():
                problems.append(f"{label}: pin has empty why {pin['path']}")

    for agent, block in (plan.get("stages") or {}).items():
        if not isinstance(block, dict):
            problems.append(f"stages.{agent}: not a mapping")
            continue
        check_pins(f"stages.{agent}", block.get("pins"))
        for key, sub in block.items():
            if key != "pins" and isinstance(sub, dict):
                check_pins(f"stages.{agent}.{key}", sub.get("pins"))
    for name in stale_inputs(plan, task_dir):
        problems.append(f"stale input {name}; plan must refresh pins")
    return problems


def format_output(result: dict) -> str:
    lines = [ADVISORY_BANNER]
    for r in result["rows"]:
        lines.append(f"{r['path']} | {r['reason']} | {r['bytes']} | {r['mode']} | {r['verified']}")
    lines += [f"MISSING {p}" for p in result["missing"]]
    lines += result["notes"]
    return "\n".join(lines)


def _walk_files(root: Path) -> list[str]:
    skip = {".git", "target", "node_modules", ".venv", "__pycache__", "tmp"}
    out: list[str] = []
    for base, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if d not in skip]
        rel = os.path.relpath(base, root)
        out += [os.path.normpath(os.path.join(rel, f)) for f in files]
    return out


def lint_index(index: list[dict], root: Path, today: datetime.date | None = None) -> list[str]:
    """Problems of the sidecar index: bad values, dead globs, `requires` cycles, future dates."""
    today = today or datetime.date.today()
    problems: list[str] = []
    paths = {e["path"] for e in index}
    all_files = None
    for e in index:
        p = e["path"]
        for agent in _as_list(e.get("agent")):
            if agent not in KNOWN_AGENTS:
                problems.append(f"{p}: unknown agent {agent}")
        for stage in _as_list(e.get("stage")):
            if stage not in KNOWN_STAGES:
                problems.append(f"{p}: unknown stage {stage}")
        if e.get("class") not in KNOWN_CLASSES:
            problems.append(f"{p}: unknown class {e.get('class')}")
        if not (root / p).exists():
            problems.append(f"{p}: path does not exist")
        for pat in _as_list(e.get("paths")):
            if all_files is None:
                all_files = _walk_files(root)
            if not any(fnmatch.fnmatch(f, pat) for f in all_files):
                problems.append(f"{p}: glob matches no file: {pat}")
        for req in _as_list(e.get("requires")):
            if req not in paths:
                problems.append(f"{p}: requires {req} which is not indexed")
        verified = e.get("verified")
        if verified is not None:
            day = verified if isinstance(verified, datetime.date) else None
            if day is None:
                try:
                    day = datetime.date.fromisoformat(str(verified))
                except ValueError:
                    problems.append(f"{p}: bad verified date {verified}")
            if day is not None and day > today:
                problems.append(f"{p}: verified date in the future {verified}")
    graph = {e["path"]: _as_list(e.get("requires")) for e in index}
    state: dict[str, int] = {}

    def visit(node: str, chain: list[str]) -> None:
        if state.get(node) == 2 or node not in graph:
            return
        if state.get(node) == 1:
            problems.append("requires cycle: " + " -> ".join(chain[chain.index(node):] + [node]))
            return
        state[node] = 1
        for nxt in graph[node]:
            visit(nxt, chain + [node])
        state[node] = 2

    for node in sorted(graph):
        visit(node, [])
    return problems


def main_check(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="doc_resolve.py check", description="Validate <task>/context-plan.yaml.")
    parser.add_argument("task", help="task directory (repo-relative or absolute)")
    args = parser.parse_args(argv)
    if yaml is None:
        print("LOAD-FALLBACK yaml-missing")
        return 0
    root = find_repo_root(Path.cwd())
    if root is None:
        print("LOAD-FALLBACK repo-root-missing")
        return 0
    task_path = Path(args.task)
    if not task_path.is_absolute():
        task_path = root / task_path
    problems = check_plan(task_path, root)
    print("\n".join(problems) if problems else "CONTEXT-PLAN-OK")
    return 1 if problems else 0


def main(argv: list[str] | None = None) -> int:
    args_list = sys.argv[1:] if argv is None else argv
    if args_list and args_list[0] == "check":
        return main_check(args_list[1:])
    parser = argparse.ArgumentParser(description="Print the advisory doc list for one dispatch.")
    parser.add_argument("--task", help="task directory (repo-relative or absolute)")
    parser.add_argument("--agent")
    parser.add_argument("--stage")
    parser.add_argument("--wp")
    parser.add_argument("--lint-index", action="store_true", help="lint docs/_doc-index.yaml and exit")
    args = parser.parse_args(args_list)
    if yaml is None:
        print("LOAD-FALLBACK yaml-missing")
        return 0
    try:
        if args.lint_index:
            root = find_repo_root(Path.cwd())
            index = load_index(root) if root else None
            if index is None:
                print(f"LOAD-FALLBACK index-missing {INDEX_REL}")
                return 0
            problems = lint_index(index, root)
            print("\n".join(problems) if problems else "INDEX-OK")
            return 1 if problems else 0
        if not args.task or not args.agent:
            parser.error("--task and --agent are required")
        print(format_output(resolve(args.task, args.agent, args.stage, args.wp)))
    except Exception as exc:  # fail visible, never a silent empty list
        print(f"LOAD-FALLBACK resolver-error {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
