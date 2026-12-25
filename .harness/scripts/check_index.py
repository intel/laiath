#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
INDEX.md <-> skill YAML consistency check.

Self-contained, stdlib only. Run on demand or from CI.

Exit 0: clean. Exit 1: drift detected.

Checks:
  1. Each INDEX row's yaml column points at an existing file
  2. yaml front-matter id: matches row S-ID
  3. No duplicate yaml ids across the definitions tree
  4. Every yaml is registered by one INDEX row (no orphan)
     (with embargo/ present: embargo/.harness/INDEX*.md and
     embargo/.harness/skills/definitions/ are pooled in, see embargo/README.md)
  5. Header counters (Total:, per-section (N)) match actual row counts
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROW_RE = re.compile(r"^\|\s*(S-\d+)\s*\|")
SECTION_RE = re.compile(r"^##\s+([A-Za-z0-9_\-]+)\s*\((\d+)\)\s*$")
TOTAL_RE = re.compile(r"\*\*Total:\s*(\d+)\s+skills", re.IGNORECASE)
ID_RE = re.compile(r"^id:\s*(S-\d+)", re.MULTILINE)
SOURCE_RE = re.compile(r'^source:\s*"?([^"\n]*)"?\s*$', re.MULTILINE)

# md `source:` paths rooted in these prefixes may not exist on disk
# (submodule not checked out, external skill tree). Skip md-exists check.
SUBMODULE_PREFIXES: tuple[str, ...] = ()


def find_repo_root(start: Path) -> Path:
    p = start.resolve()
    for _ in range(20):
        # `.git` is a directory in a clone and a file in a git worktree.
        if (p / ".git").exists():
            return p
        if p.parent == p:
            break
        p = p.parent
    return start.resolve()


def parse_index(text: str, source: str = "INDEX.md"):
    rows, sections, total = [], {}, None
    section = None
    for i, line in enumerate(text.splitlines(), start=1):
        sm = SECTION_RE.match(line)
        if sm:
            section = sm.group(1)
            sections[section] = int(sm.group(2))
            continue
        tm = TOTAL_RE.search(line)
        if tm and total is None:
            total = int(tm.group(1))
        m = ROW_RE.match(line)
        if not m:
            continue
        cells = [c.strip().strip("`") for c in line.split("|")[1:-1]]
        rows.append({
            "sid": m.group(1),
            "yaml": cells[-1].replace("\\", "/") if cells else "",
            "section": section,
            "line": i,
            "file": source,
        })
    return rows, sections, total


def main() -> int:
    repo = find_repo_root(Path.cwd())
    defs = repo / ".harness/skills/definitions"

    # Index split: the global INDEX.md holds non-kernel skills; kernel skills
    # (kernel-basic/specific/toolchain) live in INDEX-kernel.md, loaded only by
    # the kernel-design-impl agent. Both are authoritative — validate each for
    # its own counters, and pool their rows for the orphan check.
    index_files = [repo / ".harness/INDEX.md", repo / ".harness/INDEX-kernel.md"]
    if not index_files[0].is_file():
        print(f"ERROR INDEX.md missing: {index_files[0]}", file=sys.stderr)
        return 1
    # Both indexes are mandatory once the split exists: if INDEX-kernel.md is
    # absent, every kernel yaml would otherwise be mis-reported as an orphan.
    # Fail with one clear error instead of dozens of misleading ones.
    if not index_files[1].is_file():
        print(f"ERROR INDEX-kernel.md missing: {index_files[1]} "
              "(kernel skills would be wrongly reported as orphans)", file=sys.stderr)
        return 1

    # Closed-source overlay (embargo/README.md): when embargo/ exists, its mirrored
    # indexes and definitions tree join the pool. Absent in the open-source tree.
    defs_dirs = [defs]
    embargo = repo / "embargo"
    if embargo.is_dir():
        index_files += [embargo / ".harness/INDEX.md", embargo / ".harness/INDEX-kernel.md"]
        defs_dirs.append(embargo / ".harness/skills/definitions")

    errors = []
    rows = []                 # pooled across all index files (orphan check)
    per_file = []             # (label, file_rows, file_sections, file_total)
    for idx in index_files:
        if not idx.is_file():
            continue
        label = idx.relative_to(repo).as_posix() if idx.is_relative_to(embargo) else idx.name
        f_rows, f_sections, f_total = parse_index(idx.read_text(encoding="utf-8"), label)
        rows.extend(f_rows)
        per_file.append((label, f_rows, f_sections, f_total))

    # Scan yaml tree
    yaml_ids: dict[str, list[Path]] = {}
    for p in sorted(y for d in defs_dirs if d.is_dir() for y in d.rglob("*.yaml")):
        m = ID_RE.search(p.read_text(encoding="utf-8", errors="replace"))
        if m:
            yaml_ids.setdefault(m.group(1), []).append(p)

    # Check 3: duplicates
    for sid, paths in yaml_ids.items():
        if len(paths) > 1:
            ps = ", ".join(str(x.relative_to(repo)) for x in paths)
            errors.append(f"{sid}: duplicate yaml id in [{ps}]")

    # Check 1 & 2: per-row (across both indexes)
    seen = set()
    for row in rows:
        sid = row["sid"]
        loc = f"{row['file']}:{row['line']}"
        if sid in seen:
            errors.append(f"{sid} @{loc}: duplicate INDEX row (already registered)")
        seen.add(sid)
        if not row["yaml"]:
            errors.append(f"{sid} @{loc}: yaml column empty")
            continue
        ypath = repo / row["yaml"]
        if not ypath.is_file():
            errors.append(f"{sid} @{loc}: yaml path missing: {row['yaml']}")
            continue
        ytext = ypath.read_text(encoding="utf-8", errors="replace")
        m = ID_RE.search(ytext)
        fm_id = m.group(1) if m else ""
        if fm_id != sid:
            errors.append(f"{sid} @{loc}: yaml.id={fm_id!r} != row sid")

        # source: must be non-empty; md file must exist if not in a submodule
        sm = SOURCE_RE.search(ytext)
        src = sm.group(1).strip() if sm else ""
        if not src:
            errors.append(f"{sid}: yaml.source is empty (every skill needs an md pointer)")
        elif not any(src.startswith(p) for p in SUBMODULE_PREFIXES):
            md_abs = repo / src
            if not md_abs.is_file():
                errors.append(f"{sid}: yaml.source points to missing md: {src}")

    # Check 4: orphan yaml (not registered in ANY index)
    for sid in yaml_ids:
        if sid not in seen:
            for p in yaml_ids[sid]:
                errors.append(f"{sid} at {p.relative_to(repo)}: no INDEX row")

    # Check 5: counters — per index file
    for label, f_rows, f_sections, f_total in per_file:
        if f_total is not None and f_total != len(f_rows):
            errors.append(f"{label} Total: header says {f_total}, actual rows {len(f_rows)}")
        actual_by_section: dict[str, int] = {}
        for row in f_rows:
            s = row["section"] or "_unknown_"
            actual_by_section[s] = actual_by_section.get(s, 0) + 1
        for name, declared in f_sections.items():
            actual = actual_by_section.get(name, 0)
            if declared != actual:
                errors.append(f"{label} section '{name}' header says ({declared}), actual {actual}")

    if errors:
        for e in errors:
            print("ERROR " + e, file=sys.stderr)
        return 1
    print(f"[OK] {len(rows)} rows across {len(per_file)} index file(s), "
          f"{sum(len(v) for v in yaml_ids.values())} yaml, 0 drift")
    return 0


if __name__ == "__main__":
    sys.exit(main())
