#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
check_spec_id_uniqueness.py — ADR-AUDIT-01 spec_id / id uniqueness check

Per H-KMA Stage 2c §6 Step 5.3 + PRD §R-AUDIT-2 + ADR-2C-04-A. MVP scope:

  Inputs: docs/**/*.md frontmatter `^spec_id:` and `^id:` (frontmatter
  block only — between first `---` and second `---`; body content NOT
  scanned in MVP).

  Namespace partition (ADR-2C-04-A):
    - `K-...` family    — legacy `K-NNN-<slug>` or `K-<slug>` resolver keys
                          (e.g. `K-test-markers-schema` outlier accepted).
                          Retired per issue #1177 -- recognized here for
                          detection only, never allocated to a new doc.
                          Within-family uniqueness check.
    - `SPEC-...` family — future `SPEC-<MODULE>-<NNN>` form (Stage 3+).
                          Within-family uniqueness check.
    - Other prefixes    — checked for uniqueness within their own prefix.

  Template-literal exemption: values containing `<` and `>` (e.g.
  `SPEC-<DOMAIN>-<NNN>` placeholder in templates) are exempt.

  `id:` field is checked globally for uniqueness (cheap same-pass check;
  Stage 2b naming rule §6.1 requires `id == filename minus .md` so global
  uniqueness is implied by filename uniqueness, but verify regardless).

Extension point (ADR-2C-03-A): --root-paths CLI flag defaults to ["docs/"].

Exit codes:
  0 — unique within each namespace
  1 — duplicates listed with file:line per occurrence
  2 — malformed frontmatter / parse error
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

try:
    import yaml
except ImportError:
    sys.stderr.write("[spec-id-uniqueness] PyYAML required; pip install pyyaml\n")
    sys.exit(2)

REPO_ROOT = Path(__file__).resolve().parents[2]

FRONTMATTER_BOUNDARY = re.compile(r"^---\s*$", re.MULTILINE)


def _frontmatter_block(text: str) -> str | None:
    if not text.startswith("---"):
        return None
    bounds = list(FRONTMATTER_BOUNDARY.finditer(text))
    if len(bounds) < 2:
        return None
    return text[bounds[0].end():bounds[1].start()]


def _line_of(text: str, key: str) -> int:
    for i, line in enumerate(text.splitlines(), start=1):
        if line.startswith(f"{key}:"):
            return i
    return 0


def _is_template_literal(value: str) -> bool:
    return "<" in value and ">" in value


def _namespace_prefix(value: str) -> str:
    """Return namespace bucket for a value.

    Currently: take everything before the first hyphen, uppercase. Examples:
      `K-034-authoritative-architecture` -> `K` (historical example; the
        K-0## scheme was retired in issue #1177, but the prefix-extraction
        logic illustrated here is unaffected)
      `K-test-markers-schema`            -> `K`
      `SPEC-MODULE-001`                  -> `SPEC`
      `something-without-prefix`         -> `OTHER`
    """
    if "-" not in value:
        return value.upper() or "OTHER"
    return value.split("-", 1)[0].upper() or "OTHER"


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
        help="Reserved; current implementation always reports duplicates.",
    )
    args = ap.parse_args(argv)

    roots = [REPO_ROOT / p for p in args.root_paths]
    for r in roots:
        if not r.is_dir():
            sys.stderr.write(f"[spec-id-uniqueness] root path missing: {r}\n")
            return 2

    # field name -> namespace -> value -> list[(file, line)]
    seen: dict[str, dict[str, dict[str, list[tuple[Path, int]]]]] = {
        "spec_id": defaultdict(lambda: defaultdict(list)),
        "id": defaultdict(lambda: defaultdict(list)),
    }
    scanned = 0
    exempt_count = 0

    for root in roots:
        for md in sorted(root.rglob("*.md")):
            scanned += 1
            try:
                text = md.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            block = _frontmatter_block(text)
            if block is None:
                continue
            try:
                fm = yaml.safe_load(block)
            except yaml.YAMLError as e:
                sys.stderr.write(f"[spec-id-uniqueness] malformed frontmatter: {md}: {e}\n")
                return 2
            if not isinstance(fm, dict):
                continue
            for field in ("spec_id", "id"):
                value = fm.get(field)
                if not isinstance(value, str):
                    continue
                value = value.strip()
                if not value:
                    continue
                if _is_template_literal(value):
                    exempt_count += 1
                    continue
                ns = _namespace_prefix(value)
                seen[field][ns][value].append((md, _line_of(text, field)))

    print(f"[spec-id-uniqueness] scanned {scanned} files across {len(roots)} root(s)")
    print(f"[spec-id-uniqueness] template-literal exemptions: {exempt_count}")

    duplicates: list[tuple[str, str, str, list[tuple[Path, int]]]] = []
    for field, by_ns in seen.items():
        for ns, by_value in by_ns.items():
            for value, occurrences in by_value.items():
                if len(occurrences) > 1:
                    duplicates.append((field, ns, value, occurrences))

    if duplicates:
        print(f"[spec-id-uniqueness] DUPLICATES: {len(duplicates)}", file=sys.stderr)
        for field, ns, value, occurrences in duplicates:
            print(f"  {field} '{value}' (namespace {ns}):", file=sys.stderr)
            for src, line in occurrences:
                rel = src.relative_to(REPO_ROOT).as_posix()
                print(f"    - {rel}:{line}", file=sys.stderr)
        return 1
    print("[spec-id-uniqueness] OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
