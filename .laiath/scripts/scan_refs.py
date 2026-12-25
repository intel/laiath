#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Scan for references that differ between the internal and the open-source checkout.

One scanner for every surface, driven by the parity catalog (oss_catalog.py):

    scan_refs.py --staged                      added lines of the index        (surface precommit)
    scan_refs.py --diff [BASE]                 added lines of BASE...HEAD      (surface prepush)
    scan_refs.py --tree DIR                    every text file under DIR       (surface export)
    scan_refs.py --export-tree DIR             like --tree, and a skipped text file fails the gate
    scan_refs.py add --id ID --class C --kind K --pattern P --positive T --negative T
    scan_refs.py embargo-deps [--root .]       list pointers to the internal-only extension tree

Options: --surface precommit|prepush|export, --rollout warn|block (default: env LAIATH_OSS_SCAN_ROLLOUT,
else warn for precommit, block for prepush and export), --format text|json, --root DIR (repo holding
the catalog, default the git top level), --strict.
Exit: 0 clean or warnings only; 1 a blocking finding; 2 usage or catalog error (a malformed catalog fails
closed); 3 only with --strict: public-only catalog and nothing blocking.
Finding line: `ref: <path>:<line>: <id> [<class>] <action>`; the text of a secret-shape match is never printed.
Playbook: docs/harness/open-source-parity-playbook.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oss_catalog  # noqa: E402
from oss_catalog import CatalogError, Finding  # noqa: E402

TEXT_EXTS = frozenset({".md", ".py", ".rs", ".yaml", ".yml", ".json", ".sh", ".toml", ".txt"})
_PRUNE_DIRS = frozenset({"__pycache__", "node_modules", ".venv"})
_PRUNE_RELS = frozenset({".git", ".laiath/tmp", "laiath/target"})
_DEFAULT_SURFACE = {"staged": "precommit", "diff": "prepush", "tree": "export", "export_tree": "export"}


# ---------------------------------------------------------------- walking and git
MAX_BYTES = 5 * 1024 * 1024  # a larger file is reported as skipped (too-large), never silently dropped


def _is_pruned(rel: str, extra_prune: frozenset[str]) -> bool:
    parts = rel.split("/")
    if any(x in _PRUNE_DIRS for x in parts[:-1]):
        return True
    prune = _PRUNE_RELS | extra_prune
    return any("/".join(parts[:i]) in prune for i in range(1, len(parts)))


def _git_file_list(root: Path) -> list[str] | None:
    """Tracked plus untracked-not-ignored paths when root is a git work tree root, else None."""
    if not (root / ".git").exists():
        return None
    try:
        r = subprocess.run(["git", "-C", str(root), "-c", "core.quotepath=off", "rev-parse", "--show-toplevel"],
                           capture_output=True, check=False)
        if r.returncode != 0 or Path(r.stdout.decode("utf-8", "replace").strip()).resolve() != root.resolve():
            return None
        r = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                           capture_output=True, check=False)
    except OSError as e:
        print(f"note: git file list unavailable ({e}); walking the directory", file=sys.stderr)
        return None
    if r.returncode != 0:
        print("note: git ls-files failed; walking the directory", file=sys.stderr)
        return None
    return sorted({x for x in r.stdout.decode("utf-8", "surrogateescape").split("\0") if x})


def _read_one(root: Path, rel: str, files: list, skipped: list) -> None:
    p = os.path.join(root, rel)
    if os.path.islink(p):
        skipped.append((rel, "symlink"))
        return
    if not os.path.isfile(p):
        skipped.append((rel, "not-a-regular-file"))
        return
    try:
        if os.path.getsize(p) > MAX_BYTES:
            skipped.append((rel, "too-large"))
            return
        with open(p, "rb") as f:
            data = f.read()
    except OSError:
        skipped.append((rel, "unreadable"))
        return
    if b"\0" in data[:8192]:
        skipped.append((rel, "binary"))
        return
    try:
        files.append((rel, data.decode("utf-8")))
    except UnicodeDecodeError:
        skipped.append((rel, "non-utf8"))


def walk_tree(root: Path, extra_prune: frozenset[str] = frozenset()):
    """Return (files, skipped): files = [(rel, text)] of UTF-8 text files; skipped = [(rel, reason)] for
    every symlink, special file, unreadable file, too-large file (over MAX_BYTES), binary file (NUL in the
    first 8 KiB) and non-UTF-8 file. When root is a git work tree root the file list is `git ls-files`
    (tracked plus untracked, ignored files left out), else os.walk; links are never followed, the build and
    scratch directories are pruned, and nothing is skipped silently."""
    files, skipped = [], []
    listed = _git_file_list(Path(root))
    if listed is not None:
        for rel in listed:
            if rel == ".git" or _is_pruned(rel, extra_prune):
                continue
            if not os.path.lexists(os.path.join(root, rel)):
                continue  # deleted in the work tree, still in the index
            _read_one(root, rel, files, skipped)
        return files, skipped
    for base, dirs, names in os.walk(root):
        brel = os.path.relpath(base, root).replace(os.sep, "/")
        brel = "" if brel == "." else brel
        dirs[:] = sorted(d for d in dirs if d not in _PRUNE_DIRS
                         and (brel + "/" + d).lstrip("/") not in (_PRUNE_RELS | extra_prune))
        for n in sorted(names):
            rel = (brel + "/" + n).lstrip("/")
            if rel == ".git":  # the gitdir pointer file of a linked worktree
                continue
            _read_one(root, rel, files, skipped)
    return files, skipped


def _git(root: Path, *args: str) -> bytes:
    r = subprocess.run(["git", "-C", str(root), "-c", "core.quotepath=off", *args],
                       capture_output=True, check=False)
    if r.returncode != 0:
        raise CatalogError(f"git {' '.join(args)}: {r.stderr.decode('utf-8', 'replace').strip()}")
    return r.stdout


_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@")


def parse_diff(diff: str):
    """Added line numbers per new-side path of a `git diff -U0`, and the binary paths."""
    added: dict[str, set[int]] = {}
    binary: list[str] = []
    cur = None
    for ln in diff.splitlines():
        if ln.startswith("diff --git "):
            m = re.match(r'diff --git "?a/.*"? "?b/(.*?)"?$', ln)
            cur = m.group(1) if m else None
        elif ln.startswith("+++ "):
            tgt = ln[4:].strip().strip('"')
            cur = tgt[2:] if tgt.startswith("b/") else None
            if cur is not None:
                added.setdefault(cur, set())
        elif ln.startswith("Binary files ") and cur:
            binary.append(cur)
        elif ln.startswith("@@") and cur:
            m = _HUNK_RE.match(ln)
            if m:
                start, cnt = int(m.group(1)), int(m.group(2) if m.group(2) is not None else 1)
                added[cur].update(range(start, start + cnt))
    return added, binary


def _default_base(root: Path) -> str:
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("laiath_resolve", Path(__file__).resolve().parent / "laiath_resolve.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        remote, branch, _src = mod.base_ref(root)
        return f"{remote}/{branch}"
    except Exception:  # resolver absent or failing: the neutral default
        return "origin/main"


def git_added(root: Path, mode: str, base: str | None):
    """(files, skipped, only_lines) for --staged / --diff: file content at the scanned revision."""
    if mode == "staged":
        diff = _git(root, "diff", "--cached", "-U0", "--no-color", "--no-ext-diff", "--diff-filter=ACMR")
        rev = ":"
    else:
        base = base or _default_base(root)
        try:
            _git(root, "rev-parse", "--verify", "--quiet", base + "^{commit}")
        except CatalogError:
            raise CatalogError(f"base ref {base!r} not found; pass --diff <ref>") from None
        diff = _git(root, "diff", "-U0", "--no-color", "--no-ext-diff", "--diff-filter=ACMR", base + "...HEAD")
        rev = "HEAD:"
    added, binary = parse_diff(diff.decode("utf-8", "replace"))
    files, skipped, only = [], [(b, "binary") for b in binary], {}
    for path, lines in sorted(added.items()):
        if path in binary or not lines:
            continue
        data = _git(root, "show", rev + path)
        try:
            files.append((path, data.decode("utf-8")))
            only[path] = lines
        except UnicodeDecodeError:
            skipped.append((path, "non-utf8"))
    return files, skipped, only


# ---------------------------------------------------------------- scanning
def _rollout(args, surface: str) -> str:
    r = args.rollout or os.environ.get("LAIATH_OSS_SCAN_ROLLOUT") or ("warn" if surface == "precommit" else "block")
    if r not in ("warn", "block"):
        raise CatalogError(f"rollout {r!r} must be warn or block")
    return r


def is_blocking(f: Finding, surface: str, rollout: str) -> bool:
    blocks = f.action == "block" or (surface == "export" and f.action in ("redact", "rewrite-neutral"))
    return blocks if f.enforce else (rollout == "block" and blocks)


def _root(args) -> Path:
    if args.root:
        return Path(args.root).resolve()
    r = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=False)
    return Path(r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else ".").resolve()


def _skip_allowed(cat, tree: Path, rel: str) -> bool:
    """A skipped text file the catalog accepts by path and content hash (a changed file re-enters the gate)."""
    hashes = cat.skip_allow.get(rel)
    if not hashes:
        return False
    try:
        return hashlib.sha256((tree / rel).read_bytes()).hexdigest() in hashes
    except OSError:
        return False


def run_scan(args) -> int:
    root = _root(args)
    mode = next(m for m in _DEFAULT_SURFACE if getattr(args, m) not in (None, False))
    surface = args.surface or _DEFAULT_SURFACE[mode]
    rollout = _rollout(args, surface)
    cat = oss_catalog.load(root, overlay=True, quiet=True)
    only: dict[str, set[int]] | None = None
    if mode in ("staged", "diff"):
        files, skipped, only = git_added(root, mode, None if args.diff in (None, True) else args.diff)
    else:
        tree = Path(args.tree if mode == "tree" else args.export_tree)
        if not tree.is_dir():
            raise CatalogError(f"{tree}: not a directory")
        files, skipped = walk_tree(tree)
    findings: list[Finding] = []
    for rel, text in files:
        findings += cat.scan_text(text, rel, surface, None if only is None else only.get(rel, set()))
    blocking = [f for f in findings if is_blocking(f, surface, rollout)]
    gate_skips = [(p, why) for p, why in skipped
                  if mode == "export_tree" and Path(p).suffix in TEXT_EXTS and not _skip_allowed(cat, tree, p)]
    failed = bool(blocking) or (bool(gate_skips) and rollout == "block")
    code = 1 if failed else (3 if args.strict and cat.notice else 0)
    if args.format == "json":
        print(json.dumps({
            "surface": surface, "rollout": rollout, "notice": cat.notice, "exit": code,
            "findings": [{"path": f.path, "line": f.line, "id": f.id, "class": f.cls, "action": f.action,
                          "matched": f.matched, "blocking": f in blocking} for f in findings],
            "skipped": [{"path": p, "reason": w} for p, w in skipped],
            "skipped_text_files": [p for p, _ in gate_skips]}, indent=2))
        return code
    if cat.notice:
        print(cat.notice)
    for f in findings:
        print(f"ref: {f.path}:{f.line}: {f.id} [{f.cls}] {f.action}")
    if skipped:
        first = ", ".join(f"{p} ({w})" for p, w in skipped[:20])
        print(f"skipped: {len(skipped)} file(s) not scanned: {first}" + (" ..." if len(skipped) > 20 else ""))
    for p, w in gate_skips:
        print(f"ref: {p}:0: skipped-text-file [export-gate] {'block' if rollout == 'block' else 'warn'} ({w})")
    print(f"scan_refs: surface={surface} rollout={rollout} findings={len(findings)} blocking={len(blocking)}"
          f" skipped={len(skipped)} exit={code}")
    return code


# ---------------------------------------------------------------- add
def run_add(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="scan_refs.py add", description="append one catalog entry and run its fixtures")
    ap.add_argument("--id", required=True)
    ap.add_argument("--class", dest="cls", required=True, choices=oss_catalog.CLASSES)
    ap.add_argument("--kind", required=True, choices=oss_catalog.KINDS)
    ap.add_argument("--pattern", required=True)
    ap.add_argument("--positive", action="append", default=[], help="text that must match (repeatable)")
    ap.add_argument("--negative", action="append", default=[], help="text that must not match (repeatable)")
    ap.add_argument("--overlay", choices=("internal", "public"), help="default: internal when embargo/ exists")
    ap.add_argument("--match", choices=("word", "substring"))
    ap.add_argument("--severity", default="medium", choices=oss_catalog.SEVERITIES)
    for s in oss_catalog.SURFACES:
        ap.add_argument(f"--action-{s}", default="warn", choices=oss_catalog.ACTIONS)
    ap.add_argument("--replacement")
    ap.add_argument("--rationale", default="added with scan_refs.py add")
    ap.add_argument("--root")
    a = ap.parse_args(argv)
    raw = {"id": a.id, "class": a.cls, "kind": a.kind, "pattern": a.pattern, "severity": a.severity,
           "action": {s: getattr(a, f"action_{s}") for s in oss_catalog.SURFACES},
           "rationale": a.rationale, "fixtures": {"positive": a.positive, "negative": a.negative}}
    if a.match:
        raw["match"] = a.match
    if a.replacement is not None:
        raw["replacement"] = a.replacement
    try:
        path = oss_catalog.add_entry(_root(a), raw, a.overlay)
    except CatalogError as e:
        print(f"scan_refs add: {e}", file=sys.stderr)
        return 2
    print(f"scan_refs add: {a.id} appended to {path} (fixtures pass)")
    return 0


# ---------------------------------------------------------------- embargo-deps
_BARE_EMB_RE = re.compile(r"(?<![\w<-])embargo/")
_EMB_RE = re.compile(r"(?<![\w<-])embargo/|<embargo>/")
_CODE_EXTS = frozenset({".py", ".rs", ".js", ".sh", ".bat", ".ps1", ".cmd", ".cpp", ".c", ".cc", ".h", ".hpp", ".ts"})
_CONFIG_EXTS = frozenset({".json", ".yaml", ".yml", ".toml", ".cfg", ".ini"})
_GUARD_RE = re.compile(r"exists|is_dir|isdir|is_file|isfile|embargo_path")
_COMMENT_RE = re.compile(r"\s*(?:#|//|\*|/\*|REM\b|::)")
EMBARGO_CLASSES = ("hard", "optional-runtime", "index-pointer", "doc-pointer", "exclude-glob")


def classify_embargo(rel: str, lines: list[str], idx: int) -> str:
    ext = Path(rel).suffix.lower()
    if Path(rel).name == ".gitignore" or ext in _CONFIG_EXTS:
        return "exclude-glob"
    if ext not in _CODE_EXTS:
        return "doc-pointer"  # md, rst, txt and any other prose-like file
    if _COMMENT_RE.match(lines[idx]) or not _BARE_EMB_RE.search(lines[idx]):
        return "doc-pointer"  # a comment, or only the marker form (text convention; code opens the bare path)
    near = lines[max(0, idx - 3): idx + 4]
    if any(_GUARD_RE.search(x) for x in near):
        return "index-pointer" if "index" in rel.lower() or "index" in lines[idx].lower() else "optional-runtime"
    return "hard"


def embargo_deps(root: Path) -> list[dict]:
    files, _skipped = walk_tree(root, frozenset({"embargo"}))
    out = []
    for rel, text in files:
        lines = text.splitlines()
        for i, ln in enumerate(lines):
            if _EMB_RE.search(ln):
                out.append({"path": rel, "line": i + 1, "class": classify_embargo(rel, lines, i),
                            "text": ln.strip()[:120]})
    return out


def run_embargo_deps(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="scan_refs.py embargo-deps")
    ap.add_argument("--root", default=".")
    ap.add_argument("--format", choices=("text", "json"), default="text")
    a = ap.parse_args(argv)
    root = Path(a.root).resolve()
    if not root.is_dir():
        print(f"scan_refs embargo-deps: {root}: not a directory", file=sys.stderr)
        return 2
    items = embargo_deps(root)
    counts = {c: sum(1 for i in items if i["class"] == c) for c in EMBARGO_CLASSES}
    code = 1 if counts["hard"] else 0
    if a.format == "json":
        print(json.dumps({"items": items, "counts": counts, "exit": code}, indent=2))
        return code
    for i in items:
        print(f"embargo-dep: {i['path']}:{i['line']}: {i['class']}")
    print("embargo-deps: " + " ".join(f"{c}={n}" for c, n in counts.items()) + f" total={len(items)}")
    return code


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    try:
        if argv and argv[0] == "add":
            return run_add(argv[1:])
        if argv and argv[0] == "embargo-deps":
            return run_embargo_deps(argv[1:])
        ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                     epilog="subcommands: add, embargo-deps (each has --help)")
        g = ap.add_mutually_exclusive_group(required=True)
        g.add_argument("--staged", action="store_true")
        g.add_argument("--diff", nargs="?", const=True, metavar="BASE")
        g.add_argument("--tree", metavar="DIR")
        g.add_argument("--export-tree", metavar="DIR")
        ap.add_argument("--surface", choices=oss_catalog.SURFACES)
        ap.add_argument("--rollout", choices=("warn", "block"))
        ap.add_argument("--format", choices=("text", "json"), default="text")
        ap.add_argument("--root")
        ap.add_argument("--strict", action="store_true")
        return run_scan(ap.parse_args(argv))
    except CatalogError as e:
        print(f"scan_refs: error: {e}", file=sys.stderr)
        return 2
    except SystemExit as e:  # argparse: usage error is exit 2, --help is 0
        return e.code if isinstance(e.code, int) else 2


if __name__ == "__main__":
    sys.exit(main())
