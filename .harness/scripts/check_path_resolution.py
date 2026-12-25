#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
check_path_resolution.py — ADR-AUDIT-01 path-resolution check

Per H-KMA Stage 2c §6 Step 5.2 + PRD §R-AUDIT-1. MVP scope (G-2C-06 A/A/A/A):

  Scope (frontmatter only — body NOT scanned in MVP):
    - citations: (list of scalars; each scalar `<path>(:line(-line)?)?`)
    - source:    (scalar or list; same shape)
    - sources:   (list of paths)
    - task:      (scalar; `.laiath/tasks/<id>` path)

  Line-range strictness (G-2C-06-A): if a ref carries `:N` or `:N-M`, the
  referenced file must exist AND `M <= len(file.read_text().splitlines())`.

  Exemptions (heuristic — don't resolve):
    - URLs (http://, https://)
    - Strings starting with `Issue #` or `PR #`
    - Free-form descriptive strings (no path separators, no file extensions)
    - Anchor refs (#section-id) — OUT OF SCOPE MVP per G-2C-06-A; anchor
      suffix is stripped from path before existence check, NOT validated.

  In-scope resolution targets: anywhere in repo. Citations legitimately
  cross-tree (docs/ may cite laiath/crates/.., workloads/.., .harness/..,
  skills/.., .laiath/.., .claude/..).

  K-NNN body refs: OUT OF SCOPE MVP per G-2C-06-A. The K-NNN ID scheme
  itself is retired (issue #1177); `gen_command_manifests.py` no longer
  resolves K-NNN and carries no resolver for it.

Extension point (ADR-2C-03-A): --root-paths CLI flag defaults to ["docs/"];
Stage 3 will extend to ["docs/", "src/**/.harness_env/"].

Exit codes:
  0 — every ref resolves
  1 — ≥1 unresolved ref; each printed to stderr as
      `<source-file>:<line>: <unresolved-ref> → <reason>`
  2 — malformed frontmatter / parse error
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Iterable

try:
    import yaml
except ImportError:
    sys.stderr.write("[path-resolution] PyYAML required; pip install pyyaml\n")
    sys.exit(2)

REPO_ROOT = Path(__file__).resolve().parents[2]

FRONTMATTER_BOUNDARY = re.compile(r"^---\s*$", re.MULTILINE)

# Captures optional trailing `:N` or `:N-M` line-range suffix.
LINE_RANGE_RE = re.compile(r":(\d+)(?:-(\d+))?$")

# Recognised path extensions for heuristic exemption (strings without any of
# these AND without `/` or `\` are treated as descriptive, not resolvable).
PATH_EXTENSIONS = (
    ".md", ".rs", ".py", ".json", ".yaml", ".yml", ".toml",
    ".csv", ".log", ".txt", ".sh", ".ps1", ".cpp", ".h", ".hpp",
    ".lock", ".cfg", ".ini", ".jsonl",
)

# Fields scanned in frontmatter.
SCALAR_OR_LIST_FIELDS = ("citations", "source", "sources", "task")


def _is_url(s: str) -> bool:
    return s.startswith("http://") or s.startswith("https://")


def _is_issue_or_pr(s: str) -> bool:
    return s.startswith("Issue #") or s.startswith("PR #")


def _looks_path_like(s: str) -> bool:
    """True if string looks like a resolvable path (not descriptive prose).

    Heuristic exemptions (return False = descriptive, don't resolve):
      - Contains whitespace (paths in citations: lists don't have spaces).
      - Em-dash / en-dash / colon-followed-by-prose ("foo — bar", "foo: bar").
      - Very short token without dot AND with a single `/` (e.g. `n/a`).
    Otherwise resolvable if contains separator OR recognised extension.
    """
    if any(c in s for c in (" ", "\t")):
        return False
    if any(c in s for c in ("—", "–")):  # em-dash, en-dash
        return False
    if "/" in s or "\\" in s:
        # Filter `n/a` and similar short non-path tokens.
        if len(s) <= 4 and "." not in s:
            return False
        return True
    return any(s.endswith(ext) or (ext + ":") in s for ext in PATH_EXTENSIONS)


def _strip_anchor(s: str) -> str:
    """Strip trailing `#anchor` suffix (anchor refs out-of-scope MVP)."""
    if "#" in s:
        return s.split("#", 1)[0]
    return s


def _normalize(s: str) -> str:
    return s.replace("\\", "/")


def _parse_line_range(s: str) -> tuple[str, int | None, int | None]:
    """Split path:N or path:N-M into (path, start, end). end == start if `:N` only."""
    m = LINE_RANGE_RE.search(s)
    if not m:
        return (s, None, None)
    start = int(m.group(1))
    end = int(m.group(2)) if m.group(2) else start
    base = s[: m.start()]
    return (base, start, end)


def _resolve_ref(ref: str) -> tuple[bool, str]:
    """Return (ok, reason). reason describes failure when not ok."""
    raw = ref.strip()
    if not raw:
        return (True, "")
    if _is_url(raw) or _is_issue_or_pr(raw):
        return (True, "")
    no_anchor = _strip_anchor(raw)
    if not _looks_path_like(no_anchor):
        # Descriptive string — exempt.
        return (True, "")
    norm = _normalize(no_anchor)
    path_str, start, end = _parse_line_range(norm)
    target = REPO_ROOT / path_str
    if not target.exists():
        return (False, f"file not found: {path_str}")
    if start is not None:
        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except OSError as e:
            # Binary or unreadable — accept on exists.
            return (True, f"binary/unreadable, line-range skipped: {e}")
        line_count = len(text.splitlines())
        if end is not None and end > line_count:
            return (False, f"line {end} out of range (file has {line_count} lines): {path_str}")
        if start > line_count:
            return (False, f"line {start} out of range (file has {line_count} lines): {path_str}")
    return (True, "")


def _iter_scalars(value) -> Iterable[str]:
    """Yield scalar strings from a list or scalar frontmatter value."""
    if value is None:
        return
    if isinstance(value, list):
        for item in value:
            if isinstance(item, str):
                yield item
    elif isinstance(value, str):
        yield value


def _frontmatter_line(text: str, key: str) -> int:
    """Approximate 1-based line number of `key:` in frontmatter, for diagnostics."""
    for i, line in enumerate(text.splitlines(), start=1):
        if line.startswith(f"{key}:"):
            return i
    return 0


def _check_file(md_path: Path) -> list[tuple[Path, int, str, str]]:
    """Return list of (file, line, ref, reason) for unresolved refs."""
    try:
        text = md_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    if not text.startswith("---"):
        return []
    bounds = list(FRONTMATTER_BOUNDARY.finditer(text))
    if len(bounds) < 2:
        return []
    block = text[bounds[0].end():bounds[1].start()]
    try:
        fm = yaml.safe_load(block)
    except yaml.YAMLError as e:
        # Malformed frontmatter — surface as exit 2 upstream.
        raise RuntimeError(f"{md_path}: malformed frontmatter: {e}")
    if not isinstance(fm, dict):
        return []
    unresolved: list[tuple[Path, int, str, str]] = []
    for field in SCALAR_OR_LIST_FIELDS:
        if field not in fm:
            continue
        line = _frontmatter_line(text, field)
        for ref in _iter_scalars(fm[field]):
            ok, reason = _resolve_ref(ref)
            if not ok:
                unresolved.append((md_path, line, ref, reason))
    return unresolved


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument(
        "--root-paths",
        nargs="+",
        default=["docs/"],
        help="Root paths to scan (default: docs/). Stage 3 will extend.",
    )
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Reserved; current implementation always reports unresolved refs.",
    )
    args = ap.parse_args(argv)

    roots = [REPO_ROOT / p for p in args.root_paths]
    for r in roots:
        if not r.is_dir():
            sys.stderr.write(f"[path-resolution] root path missing: {r}\n")
            return 2

    unresolved: list[tuple[Path, int, str, str]] = []
    scanned = 0
    try:
        for root in roots:
            for md in sorted(root.rglob("*.md")):
                scanned += 1
                unresolved.extend(_check_file(md))
    except RuntimeError as e:
        sys.stderr.write(f"[path-resolution] FATAL: {e}\n")
        return 2

    print(f"[path-resolution] scanned {scanned} files across {len(roots)} root(s)")
    if unresolved:
        print(f"[path-resolution] UNRESOLVED REFS: {len(unresolved)}", file=sys.stderr)
        for src, line, ref, reason in unresolved:
            rel = src.relative_to(REPO_ROOT).as_posix()
            print(f"  {rel}:{line}: {ref} -> {reason}", file=sys.stderr)
        return 1
    print("[path-resolution] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
