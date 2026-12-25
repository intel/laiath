#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Self-contained-reference checker: durable text must not cite task-local ids.

Spec: docs/harness/self-contained-references.md.

    ref_lint.py diff --base <ref>        added lines of <ref>...HEAD plus the index (raw hits)
    ref_lint.py log --base <ref>         commit messages of <ref>..HEAD not already on the branch's remote ref
    ref_lint.py text --file <path>       a PR title/body draft
    ref_lint.py baseline --write         count hits per tracked file into ref_lint_baseline.json
    ref_lint.py check [--base <ref>]     diff mode with the baseline ratchet (default base: the resolved base ref, see laiath_resolve.py)

Exit 0 clean, 1 hits, 2 usage.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import subprocess
import sys
from pathlib import Path



def _default_base() -> str:
    """Resolved base ref (`<remote>/<branch>`) of the current checkout."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import laiath_resolve
    remote, branch, _src = laiath_resolve.base_ref(Path.cwd())
    return f"{remote}/{branch}"

BASELINE = Path(__file__).resolve().parent / "ref_lint_baseline.json"
MAX_FILE_BYTES = 2_000_000

FIXES = (
    "Fix each: (1) say it: write the rule or reason in a sentence; "
    "(2) promote it: put the content in a tracked doc under docs/ and cite docs/<path>.md#<heading>; "
    "(3) drop it: a reference that only says 'per the task' carries no information."
)

# One table: (name, regex, guard). A guard keeps a conditional rule quiet unless it holds.
# guard is None, "line:<regex>" (the same line also matches), or "heading" (the file has no heading
# that starts with the same id).
RULES = [
    ("HG", r"\bHG-\d+\b", None),
    ("decision-id", r"(?<![\w-])d-[a-z0-9]+(?:-[a-z0-9]+)+", None),
    ("DA", r"\bDA-\d+\b", None),
    ("RT", r"\bRT-\d+\b", None),
    ("WP", r"\bWP\d+\b", None),
    ("FIX", r"\bFIX\d+\b", None),
    ("entry", r"\bI\d{1,3}\b", "line:(?i:entry|triage)"),
    ("subtask", r"\bt\d{1,3}\b", "line:(?i:subtask)"),
    ("claim", r"\bc\d+\b", "line:(?i:claim)"),
    ("design-decision", r"\bD\d+(?:\.\d+)?\b", "heading"),
]
_COMPILED = [(n, re.compile(rx), g) for n, rx, g in RULES]

EXEMPT_GLOBS = (
    ".laiath/tasks/*",
    "*tests/fixtures/*",
    "docs/harness/self-contained-references.md",
    "docs/harness/pr-creation-playbook.md",
    "*/ref_lint*",
    "*test_ref_lint*",
    "ref_lint*",
)


def is_exempt(path: str) -> bool:
    p = path.replace("\\", "/")
    return any(fnmatch.fnmatch(p, g) for g in EXEMPT_GLOBS)


def _heading_ids(text: str) -> set[str]:
    ids: set[str] = set()
    for m in re.finditer(r"^#+\s*(D\d+(?:\.\d+)?)\b", text, re.M):
        ids.add(m.group(1))
    return ids


def scan_line(line: str, headings: set[str]) -> list[str]:
    """Task-local terms found on one line (the matched text)."""
    found: list[str] = []
    for _name, rx, guard in _COMPILED:
        for m in rx.finditer(line):
            if guard is None:
                found.append(m.group(0))
            elif guard.startswith("line:"):
                if re.search(guard[5:], line):
                    found.append(m.group(0))
            elif guard == "heading" and m.group(0) not in headings:
                found.append(m.group(0))
    return found


def scan_text(path: str, text: str) -> list[tuple[str, int, str]]:
    if is_exempt(path):
        return []
    headings = _heading_ids(text)
    hits = []
    for i, line in enumerate(text.splitlines(), 1):
        for term in scan_line(line, headings):
            hits.append((path, i, term))
    return hits


def _git(args: list[str], cwd: str | None = None, timeout: int = 30) -> str:
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True,
                       encoding="utf-8", errors="replace", timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()[:200]}")
    return r.stdout


def ref_exists(ref: str, cwd: str | None = None) -> bool:
    try:
        _git(["rev-parse", "--verify", "--quiet", ref], cwd)
        return True
    except Exception:
        return False


def parse_added(diff: str) -> dict[str, list[tuple[int, str]]]:
    """Unified diff (-U0) -> {path: [(new line number, text)]} of added lines."""
    out: dict[str, list[tuple[int, str]]] = {}
    path = None
    lineno = 0
    for raw in diff.splitlines():
        if raw.startswith("+++ "):
            path = raw[4:].strip()
            path = path[2:] if path.startswith("b/") else (None if path == "/dev/null" else path)
        elif raw.startswith("@@"):
            m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)", raw)
            lineno = int(m.group(1)) if m else 0
        elif raw.startswith("+") and not raw.startswith("+++") and path:
            out.setdefault(path, []).append((lineno, raw[1:]))
            lineno += 1
    return out


def diff_added(base: str, cwd: str | None = None) -> dict[str, list[tuple[int, str]]]:
    added: dict[str, list[tuple[int, str]]] = {}
    for args in (["diff", "-U0", "--no-color", f"{base}...HEAD"], ["diff", "-U0", "--no-color", "--cached"]):
        for p, lines in parse_added(_git(args, cwd, timeout=60)).items():
            seen = {n for n, _ in added.get(p, [])}
            added.setdefault(p, []).extend(x for x in lines if x[0] not in seen)
    return added


def diff_hits(base: str, cwd: str | None = None) -> list[tuple[str, int, str]]:
    """Raw hits on added lines (no baseline)."""
    hits = []
    for path, lines in diff_added(base, cwd).items():
        if is_exempt(path):
            continue
        headings = _heading_ids(_read_file(path, cwd) or "")
        for n, line in lines:
            hits.extend((path, n, t) for t in scan_line(line, headings))
    return hits


def pushed_ref(cwd: str | None = None) -> str | None:
    """The remote ref the current branch already lives on (its upstream, else origin/<branch>), or None."""
    try:
        branch = _git(["rev-parse", "--abbrev-ref", "HEAD"], cwd).strip()
    except Exception:
        return None
    for ref in (f"{branch}@{{upstream}}", f"origin/{branch}"):
        if branch != "HEAD" and ref_exists(ref, cwd):
            return ref
    return None


def log_hits(base: str, cwd: str | None = None) -> list[tuple[str, int, str]]:
    """Hits in commit messages of base..HEAD that are not already on the branch's remote ref
    (pushed history is never rewritten, so only new commits are judged)."""
    hits = []
    args = ["rev-list", "--reverse", f"{base}..HEAD"]
    pushed = pushed_ref(cwd)
    if pushed:
        args.append(f"^{pushed}")
    shas = _git(args, cwd).split()
    for sha in shas[:200]:
        msg = _git(["log", "-1", "--format=%B", sha], cwd)
        hits.extend(scan_text(f"commit {sha[:10]}", msg))
    return hits


def _read_file(path: str, cwd: str | None = None) -> str | None:
    p = Path(cwd or ".") / path
    try:
        if not p.is_file() or p.stat().st_size > MAX_FILE_BYTES:
            return None
        data = p.read_bytes()
    except OSError:
        return None
    if b"\0" in data:
        return None
    return data.decode("utf-8", errors="replace")


def tracked_counts(cwd: str | None = None) -> dict[str, int]:
    counts: dict[str, int] = {}
    for path in _git(["ls-files"], cwd, timeout=60).splitlines():
        if is_exempt(path):
            continue
        text = _read_file(path, cwd)
        if text is None:
            continue
        n = len(scan_text(path, text))
        if n:
            counts[path] = n
    return counts


def load_baseline(path: Path = BASELINE) -> dict[str, int]:
    try:
        return dict(json.loads(path.read_text(encoding="utf-8")).get("counts", {}))
    except (OSError, ValueError):
        return {}


def check_diff(base: str, cwd: str | None = None, baseline: dict[str, int] | None = None):
    """Hits on added lines of files whose total count exceeds the baseline count."""
    baseline = load_baseline() if baseline is None else baseline
    by_file: dict[str, list[tuple[str, int, str]]] = {}
    for h in diff_hits(base, cwd):
        by_file.setdefault(h[0], []).append(h)
    out = []
    for path, hits in by_file.items():
        text = _read_file(path, cwd)
        now = len(scan_text(path, text)) if text is not None else len(hits)
        if now > baseline.get(path, 0):
            out.extend(hits)
    return out


def report(hits) -> None:
    for path, n, term in hits:
        print(f"{path}:{n}: {term} -> say it, promote it, or drop it")
    print(FIXES)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="ref_lint.py")
    sub = ap.add_subparsers(dest="cmd")
    for name in ("diff", "log", "check"):
        p = sub.add_parser(name)
        p.add_argument("--base", default=None)
    t = sub.add_parser("text")
    t.add_argument("--file", required=True)
    b = sub.add_parser("baseline")
    b.add_argument("--write", action="store_true")
    try:
        a = ap.parse_args(argv)
    except SystemExit:
        return 2
    if not a.cmd:
        ap.print_usage(sys.stderr)
        return 2
    if getattr(a, "base", "") is None:
        a.base = _default_base()
    try:
        if a.cmd == "diff":
            hits = diff_hits(a.base)
        elif a.cmd == "log":
            hits = log_hits(a.base)
        elif a.cmd == "check":
            hits = check_diff(a.base)
        elif a.cmd == "text":
            hits = scan_text(a.file, Path(a.file).read_text(encoding="utf-8", errors="replace"))
            hits = [("text", n, t) for _p, n, t in hits]
        else:
            if not a.write:
                print("baseline needs --write", file=sys.stderr)
                return 2
            counts = tracked_counts()
            BASELINE.write_text(json.dumps({"version": 1, "counts": dict(sorted(counts.items()))},
                                           indent=1) + "\n", encoding="utf-8")
            print(f"baseline: {sum(counts.values())} hits in {len(counts)} files")
            return 0
    except (RuntimeError, OSError, subprocess.TimeoutExpired) as e:
        print(f"ref_lint: {e}", file=sys.stderr)
        return 2
    if hits:
        report(hits)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
