#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Config candidates computed from maintained registries (no hand-picked feature list).

Intersects the files a plan touches with feature-registry `evidence.code_refs` and
platform-properties.json property `code_refs`.

  config_candidates.py <task> [--diff <base>]   CANDIDATE / CANDIDATES / UNMAPPED-FEATURES / TOUCHED [/ TOUCHED-DIFF]
  config_candidates.py --check-registry         REGISTRY ok, or one line per error (exit 1); STALE-REF lines are warnings
"""
from __future__ import annotations

import fnmatch
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

REPO_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_REL = "docs/features/feature-registry.yaml"
PROPERTIES_REL = "docs/features/platform-properties.json"
USAGE = "usage: config_candidates.py <task> [--diff <base>] | --check-registry"


def _root(root) -> Path:
    return Path(root) if root is not None else REPO_ROOT


def _expand_braces(tok: str) -> list[str]:
    m = re.search(r"\{([^{}]*)\}", tok)
    if not m:
        return [tok]
    out: list[str] = []
    for alt in m.group(1).split(","):
        out.extend(_expand_braces(tok[:m.start()] + alt.strip() + tok[m.end():]))
    return out


def _pathlike(tok: str) -> bool:
    return bool(tok) and not re.search(r"\s", tok) and ("/" in tok or "." in tok)


def _norm(tok: str) -> list[str]:
    tok = tok.strip().strip("`").replace("\\", "/")
    return [t for t in _expand_braces(tok) if _pathlike(t)]


def _cell_paths(cell: str) -> list[str]:
    toks = re.findall(r"`([^`]+)`", cell)
    if not toks:
        toks = re.split(r"[,\s]+", cell)
    out: list[str] = []
    for t in toks:
        out.extend(_norm(t))
    return out


def touched_files(task_dir) -> list[str]:
    """Paths from plan.md's ledger Files cell, each wp/*.md `## Files` bullet and `Scope additions:` line."""
    import validation_lint as vl

    task = Path(task_dir)
    found: list[str] = []
    plan = task / "plan.md"
    if plan.is_file():
        for row in vl._ledger_rows(plan.read_text(encoding="utf-8")):
            found.extend(_cell_paths(row["files"]))
    for brief in sorted((task / "wp").glob("*.md")):
        text = brief.read_text(encoding="utf-8")
        for ln in vl._section_lines(text, "Files") or []:
            m = re.match(r"^\s*[-*]\s*`([^`]+)`", ln)
            if m:
                found.extend(_norm(m.group(1)))
        for ln in text.splitlines():
            m = re.match(r"^\s*(?:[-*]\s*)?Scope additions:(.*)$", ln)
            if m:
                found.extend(_cell_paths(m.group(1)))
    seen: set[str] = set()
    return [p for p in found if not (p in seen or seen.add(p))]


def _features(root: Path) -> list[dict]:
    path = root / REGISTRY_REL
    if not path.is_file():
        return []
    import validate_feature_registry as vfr

    data = vfr._load_registry(path) or {}
    return [f for f in data.get("features") or [] if isinstance(f, dict)]


def _feature_refs(f: dict) -> list[str]:
    ev = f.get("evidence") or {}
    return [r for r in (ev.get("code_refs") or []) if isinstance(r, str)]


def _load_properties(root: Path) -> dict:
    path = root / PROPERTIES_REL
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _properties(root: Path) -> list[dict]:
    return [p for p in _load_properties(root).get("properties") or [] if isinstance(p, dict)]


def engine_roots(root=None) -> list[str]:
    return list(_load_properties(_root(root)).get("engine_roots") or [])


def _match(ref: str, touched: str) -> bool:
    a, b = ref.rstrip("/"), touched.rstrip("/")
    if a == b or b.startswith(a + "/") or a.startswith(b + "/"):
        return True
    return fnmatch.fnmatch(b, a)


def candidates(touched: list[str], root=None) -> list[dict]:
    """One {id, source, code_ref, touched} per (id, code_ref) hit; `touched` is the first matching path."""
    root = _root(root)
    out: list[dict] = []
    rows = [(f.get("feature_id"), "feature", _feature_refs(f)) for f in _features(root)]
    rows += [(p.get("id"), "property", list(p.get("code_refs") or [])) for p in _properties(root)]
    for rid, source, refs in rows:
        for ref in refs:
            hit = next((t for t in touched if _match(ref, t)), None)
            if hit is not None:
                out.append({"id": rid, "source": source, "code_ref": ref, "touched": hit})
    return out


def _ref_exists(root: Path, ref: str) -> bool:
    if any(c in ref for c in "*?["):
        return any(root.glob(ref))
    return (root / ref).exists()


def unmapped_features(root=None) -> list[str]:
    """Registry rows with no existing evidence.code_refs path."""
    root = _root(root)
    return [f.get("feature_id") for f in _features(root)
            if not any(_ref_exists(root, r) for r in _feature_refs(f))]


def check_registry(root=None) -> list[str]:
    """Error lines, plus `STALE-REF <feature_id> <path>` warning lines for missing feature code_refs."""
    root = _root(root)
    out: list[str] = []
    feats = _features(root)
    props = _properties(root)
    fids = [f.get("feature_id") for f in feats]
    for i in sorted({x for x in fids if fids.count(x) > 1}, key=str):
        out.append(f"duplicate feature id {i}")
    pids = [p.get("id") for p in props]
    for i in sorted({x for x in pids if pids.count(x) > 1}, key=str):
        out.append(f"duplicate property id {i}")
    for i in sorted(set(pids) & set(fids), key=str):
        out.append(f"property id {i} equals a feature_id")
    for p in props:
        refs = list(p.get("code_refs") or [])
        if not refs:
            out.append(f"property {p.get('id')} has no code_refs")
        for r in refs:
            if not _ref_exists(root, r):
                out.append(f"property {p.get('id')} code_ref missing: {r}")
    for f in feats:
        for r in _feature_refs(f):
            if not _ref_exists(root, r):
                out.append(f"STALE-REF {f.get('feature_id')} {r}")
    return out


def _diff_files(base: str, root: Path) -> list[str]:
    res = subprocess.run(["git", "-C", str(root), "diff", "--name-only", base],
                         capture_output=True, text=True)
    if res.returncode != 0:
        print(f"config_candidates: git diff failed: {res.stderr.strip()}", file=sys.stderr)
        sys.exit(2)
    return [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--check-registry" in args:
        lines = check_registry()
        for ln in lines:
            print(ln)
        if any(not ln.startswith("STALE-REF") for ln in lines):
            return 1
        print("REGISTRY ok")
        return 0
    base = None
    if "--diff" in args:
        i = args.index("--diff")
        if i + 1 >= len(args):
            print(USAGE, file=sys.stderr)
            return 2
        base = args[i + 1]
        del args[i:i + 2]
    if len(args) != 1:
        print(USAGE, file=sys.stderr)
        return 2
    touched = touched_files(args[0])
    diff = _diff_files(base, REPO_ROOT) if base is not None else []
    cands = candidates(touched + [d for d in diff if d not in touched])
    for c in cands:
        print(f"CANDIDATE {c['id']} {c['source']} {c['code_ref']} touched={c['touched']}")
    print(f"CANDIDATES {len(cands)}")
    un = unmapped_features()
    print(f"UNMAPPED-FEATURES {len(un)}: {' '.join(str(u) for u in un)}")
    print(f"TOUCHED {len(touched)}")
    if base is not None:
        print(f"TOUCHED-DIFF {len(diff)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
