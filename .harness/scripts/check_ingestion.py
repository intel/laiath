#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
check_ingestion.py — Harness ingestion-policy enforcement loop

Implements H-KMA HLD §5.6 ingestion policy. Reads the policy from
`.harness/state_machine.yaml::ingestion_policy` and validates the docs/
tree against it.

Exit codes:
  0 — every CANONICAL doc passes; no docs-human/** leak
  1 — at least one violation detected; details on stderr
  2 — policy file missing / malformed
"""

import argparse
import importlib.util
import os
import re
import sys
from pathlib import Path
from typing import Optional

try:
    import yaml
except ImportError:
    sys.stderr.write("[ingestion-check] PyYAML required; pip install pyyaml\n")
    sys.exit(2)

REPO_ROOT = Path(__file__).resolve().parents[2]
STATE_MACHINE = REPO_ROOT / ".harness" / "state_machine.yaml"
DOCS_ROOT = REPO_ROOT / "docs"
DOCS_HUMAN_ROOT = REPO_ROOT / "docs-human"
SCRIPTS_DIR = Path(__file__).resolve().parent


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load module: {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_subchecks(strict: bool, root_paths: list[str]) -> int:
    """Run ADR-AUDIT-01 subchecks: path-resolution + spec_id-uniqueness.
    Returns OR-combined exit code (0 only if all pass)."""
    rc = 0
    for name, fname in (
        ("path-resolution", "check_path_resolution.py"),
        ("spec-id-uniqueness", "check_spec_id_uniqueness.py"),
    ):
        path = SCRIPTS_DIR / fname
        if not path.exists():
            sys.stderr.write(f"[ingestion-check] missing subcheck script: {path}\n")
            return 2
        mod = _load_module(name.replace("-", "_"), path)
        argv = ["--root-paths", *root_paths]
        if strict:
            argv.append("--strict")
        sub_rc = mod.main(argv)
        if sub_rc != 0:
            rc = sub_rc if rc == 0 else rc
    return rc

FRONTMATTER_BOUNDARY = re.compile(r"^---\s*$", re.MULTILINE)


def load_policy() -> dict:
    if not STATE_MACHINE.exists():
        sys.stderr.write(f"[ingestion-check] policy file missing: {STATE_MACHINE}\n")
        sys.exit(2)
    text = STATE_MACHINE.read_text(encoding="utf-8")
    # state_machine.yaml uses multi-document YAML (trailing '---' separator).
    # Search every document for the ingestion_policy block.
    try:
        docs = list(yaml.safe_load_all(text))
    except yaml.YAMLError as e:
        sys.stderr.write(f"[ingestion-check] state_machine.yaml malformed: {e}\n")
        sys.exit(2)
    policy = None
    for doc in docs:
        if isinstance(doc, dict) and "ingestion_policy" in doc:
            policy = doc["ingestion_policy"]
            break
    if not policy:
        sys.stderr.write("[ingestion-check] ingestion_policy block missing in state_machine.yaml\n")
        sys.exit(2)
    return policy


def parse_frontmatter(md_path: Path) -> Optional[dict]:
    """Return top YAML frontmatter dict, or None if no frontmatter / unparseable."""
    try:
        text = md_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    if not text.startswith("---"):
        return None
    bounds = list(FRONTMATTER_BOUNDARY.finditer(text))
    if len(bounds) < 2:
        return None
    block = text[bounds[0].end():bounds[1].start()]
    try:
        fm = yaml.safe_load(block)
        return fm if isinstance(fm, dict) else None
    except yaml.YAMLError:
        return None


def check(policy: dict, strict: bool) -> int:
    allowed_lifecycle = set(policy.get("load_only_lifecycle", ["CANONICAL"]))
    hard_violations = []   # always fail
    soft_violations = []   # fail only in --strict
    canonical_files = 0
    skipped_no_frontmatter = 0

    # 1) Every retained docs/**/*.md with lifecycle key must be in allowed set OR
    #    must not be loaded (DRAFT/DEPRECATED/ARCHIVED are tolerated; they
    #    self-exclude per must_not_load policy).
    if DOCS_ROOT.is_dir():
        for md in DOCS_ROOT.rglob("*.md"):
            fm = parse_frontmatter(md)
            if fm is None:
                skipped_no_frontmatter += 1
                continue
            lc = fm.get("lifecycle")
            if lc is None:
                # File has frontmatter but no lifecycle key.
                # In Stage 2 mid-flight this is expected for unprocessed K-docs.
                # In --strict (post-Step-F) mode this is a hard violation.
                soft_violations.append(f"{md.relative_to(REPO_ROOT)} :: missing lifecycle key")
                continue
            if lc in allowed_lifecycle:
                canonical_files += 1
                # Authority policy must always be present for CANONICAL atoms (HLD §5.6)
                if not fm.get("authority_policy"):
                    hard_violations.append(
                        f"{md.relative_to(REPO_ROOT)} :: CANONICAL missing authority_policy"
                    )

    # 2) docs-human/** must NOT carry lifecycle: CANONICAL (any CANONICAL file
    #    that leaks into docs-human/ is a misclassification — always hard).
    if DOCS_HUMAN_ROOT.is_dir():
        for md in DOCS_HUMAN_ROOT.rglob("*.md"):
            fm = parse_frontmatter(md)
            if fm is None:
                continue
            if fm.get("lifecycle") == "CANONICAL":
                hard_violations.append(
                    f"{md.relative_to(REPO_ROOT)} :: CANONICAL lifecycle in docs-human/ (HLD §6 violation)"
                )

    print(f"[ingestion-check] CANONICAL files validated: {canonical_files}")
    print(f"[ingestion-check] skipped (no frontmatter): {skipped_no_frontmatter}")
    if soft_violations:
        kind = "VIOLATIONS" if strict else "TODO (Stage 2 Step B will fix)"
        stream = sys.stderr if strict else sys.stdout
        print(f"[ingestion-check] missing-lifecycle: {len(soft_violations)} ({kind})", file=stream)
        if strict:
            for v in soft_violations:
                print(f"  - {v}", file=stream)
    if hard_violations:
        print(f"[ingestion-check] HARD VIOLATIONS: {len(hard_violations)}", file=sys.stderr)
        for v in hard_violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    if strict and soft_violations:
        return 1
    print("[ingestion-check] OK")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Harness ingestion-policy enforcement loop")
    ap.add_argument(
        "--strict",
        action="store_true",
        help="Treat missing-lifecycle as hard violation (post-Step-F mode).",
    )
    ap.add_argument(
        "--root-paths",
        nargs="+",
        default=["docs/"],
        help="Root paths for ADR-AUDIT-01 subchecks (default: docs/).",
    )
    args = ap.parse_args()
    policy = load_policy()
    rc = check(policy, args.strict)
    sub_rc = run_subchecks(args.strict, args.root_paths)
    return rc if rc != 0 else sub_rc


if __name__ == "__main__":
    sys.exit(main())
