#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""PR review pipeline R0/R1: intake, intake-check, scope-check (stdlib only).

Usage:
  pr_review.py intake <task> [--pr N|url] [--repo owner/name] [--remote origin]
                             [--offline --head <sha> --base <ref>]
  (--offline with --pr: the PR metadata comes from `gh pr view`, the head/base stay the given ones)
  pr_review.py intake-check <task>
  pr_review.py scope-check <task>

Report only (plan D7): every subprocess of the review scripts goes through `run_allowed`, which
refuses any argv outside `ALLOWED_ARGV` (no `gh` write, no `gh api`, no `git push`).
Exit 0 ok / 1 findings / 2 error.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
TRUSTED_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SCRIPTS_DIR))

import capabilities  # noqa: E402
import task_base  # noqa: E402

INTAKE_SCHEMA = "laiath.pr-intake/v1"
SCOPE_SCHEMA = "laiath.pr-scope/v1"
INTAKE_FILE = "pr-intake.json"
SCOPE_FILE = Path("scope") / "pr-scope.json"
PARTS = tuple(p for v in capabilities.PATH_PARTS.values() for p in v)
KINDS = ("new", "fix", "perf", "change")
CLASSES = ("FE", "ME", "BF", "PO", "MAINT")
_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

# D8 (2): a PR that adds/modifies any of these (or an existing file the trusted drivers load)
# changes the grader and is never scored to a verdict.
GRADER_PATHS = (".laiath/", ".claude/", ".harness/", "skills/", ".github/")
# Existing files `perf_vs_base._load_tree` / the regression drivers load from the PR tree
# (perf_vs_base.py:170-192: server_echo + resolve_ci_profile helpers and the ci profiles).
GRADER_INPUTS = (
    "workloads/perf-sweep/prompts.json",
    "workloads/tests_e2e/server_echo.py",
    "workloads/ci-profiles/resolve_ci_profile.py",
)
GRADER_INPUT_DIRS = ("workloads/ci-profiles/",)
# Harness runtime files a `validation_status.py run` from the review worktree writes there (machine liveness and
# its `.target.json`, validation_status.py:6231, :6253); never case inputs (validation_status.py:494-496), so the
# worktree clean checks skip them.
HARNESS_RUNTIME = ".laiath/.machine-liveness.json"
STATUS_PATHSPEC = ("--", ".", ":(exclude,glob)" + HARNESS_RUNTIME + "*")
KERNEL_DIR = "laiath/crates/laiath-kernels/"
KERNEL_SRC_SUFFIX = (".sycl", ".cpp", ".cc", ".c", ".h", ".hpp", ".cl")

# --------------------------------------------------------------------------------------------
# run_allowed: the only subprocess path (RT-10)
# --------------------------------------------------------------------------------------------

ALLOWED_ARGV = {
    "gh": {("pr", "view")},
    "git": {("fetch",), ("ls-remote",), ("merge-base",), ("worktree", "add"), ("worktree", "list"),
            ("rev-parse",), ("diff",), ("status",), ("show",), ("log",)},
    "cargo": {("metadata",)},
    "rg": {()},
}


class DisallowedArgv(ValueError):
    """The argv is outside ALLOWED_ARGV."""


def _git_rest(argv: list[str]) -> list[str]:
    """argv after `git`, with leading `-C <p>` / `-c k=v` removed."""
    i = 1
    while i < len(argv):
        if argv[i] in ("-C", "-c") and i + 1 < len(argv):
            i += 2
        else:
            break
    return argv[i:]


def check_argv(argv: list[str]) -> None:
    """Raise DisallowedArgv unless `argv` is allowed (pure; run_allowed calls it first)."""
    if not argv or not all(isinstance(a, str) for a in argv):
        raise DisallowedArgv(f"bad argv: {argv!r}")
    exe = Path(argv[0]).stem.lower()
    if exe == "git":
        rest = _git_rest(argv)
        if not any(tuple(rest[:len(a)]) == a for a in ALLOWED_ARGV["git"]):
            raise DisallowedArgv(f"git subcommand not allowed: {rest[:2]}")
        return
    if exe in ("gh", "cargo", "rg"):
        rest = argv[1:]
        if not any(tuple(rest[:len(a)]) == a for a in ALLOWED_ARGV[exe]):
            raise DisallowedArgv(f"{exe} subcommand not allowed: {rest[:2]}")
        return
    if exe.startswith("python") or exe == Path(sys.executable).stem.lower():
        rest = [a for a in argv[1:] if not a.startswith("-")][:1]
        if not rest:
            raise DisallowedArgv("python without a script")
        scripts = (TRUSTED_ROOT / ".laiath" / "scripts").resolve()
        try:
            Path(rest[0]).resolve().relative_to(scripts)
        except ValueError:
            raise DisallowedArgv(f"python script outside {scripts}: {rest[0]}") from None
        return
    raise DisallowedArgv(f"executable not allowed: {argv[0]}")


def run_allowed(argv: list[str], cwd: str | Path | None = None,
                timeout: float | None = 600, raw: bool = False) -> subprocess.CompletedProcess:
    """Run an allowed argv (text, utf-8, captured; `raw=True` captures bytes, no newline translation);
    raises DisallowedArgv otherwise."""
    check_argv(argv)
    if raw:
        return subprocess.run(argv, cwd=str(cwd) if cwd else None, capture_output=True, timeout=timeout)
    return subprocess.run(argv, cwd=str(cwd) if cwd else None, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------

def _git(repo: Path, *args: str) -> tuple[int, str]:
    p = run_allowed(["git", "-C", str(repo), *args])
    return p.returncode, p.stdout.strip() if p.returncode == 0 else (p.stdout + p.stderr).strip()


def _read_json(path: Path) -> dict | None:
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return d if isinstance(d, dict) else None


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _fail(msg: str) -> int:
    print(f"ERROR: {msg}", file=sys.stderr)
    return 2


def _repo_root(task_dir: Path) -> Path | None:
    root = task_base.checkout_root(Path(task_dir))
    return root.resolve() if root else None


def classify_files(name_status: str) -> tuple[list[str], list[str], bool]:
    """(files, grader_files, kernel_touched) from `git diff --name-status` output."""
    files: list[str] = []
    grader: list[str] = []
    kernel = False
    for line in name_status.split("\n"):  # "\n" only: FF/VT/FS/NEL/U+2028/CR inside a path stay in the path
        if line.endswith("\r"):
            line = line[:-1]
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < 2:
            continue
        status, paths = parts[0][:1], parts[1:]
        for i, path in enumerate(paths):
            quoted = path.startswith('"')  # git still quotes `"`, `\` and control chars: fail closed
            path = path.replace("\\", "/")
            if path not in files:
                files.append(path)
            existed = status in ("M", "D", "T") or (status in ("R", "C") and i == 0)
            hit = quoted or path.startswith(GRADER_PATHS) or (
                existed and (path in GRADER_INPUTS or path.startswith(GRADER_INPUT_DIRS)))
            if hit and path not in grader:
                grader.append(path)
            if path.startswith("laiath/crates/laiath-kernels/sycl/") or (
                    path.startswith(KERNEL_DIR) and path.lower().endswith(KERNEL_SRC_SUFFIX)):
                kernel = True
    return files, sorted(grader), kernel


# --------------------------------------------------------------------------------------------
# intake
# --------------------------------------------------------------------------------------------

def _parse_pr_number(ref: str) -> int | None:
    m = re.search(r"/pull/(\d+)", ref) or re.fullmatch(r"#?(\d+)", ref.strip())
    return int(m.group(1)) if m else None


_FORK_FIELDS = ("headRefName", "headRepository", "headRepositoryOwner", "isCrossRepository", "maintainerCanModify")


def _gh_view(repo_root: Path, ref: str, repo: str | None) -> dict | None:
    base = ["gh", "pr", "view", ref]
    if repo:
        base += ["--repo", repo]
    old = "number,url,title,author,body,headRefOid,baseRefOid,baseRefName,files"
    fields = old + "," + ",".join(_FORK_FIELDS)
    # full list, then without the fork fields (keys come back absent -> null), then also without baseRefOid
    for f in (fields, old, old.replace("baseRefOid,", "")):
        p = run_allowed([*base, "--json", f], cwd=repo_root, timeout=120)
        if p.returncode == 0:
            try:
                return json.loads(p.stdout)
            except ValueError:
                return None
        if not any(n in p.stderr for n in ("baseRefOid", *_FORK_FIELDS)):
            print(p.stderr.strip(), file=sys.stderr)
            return None
    return None


def _repo_from_url(url: str) -> str | None:
    m = re.match(r"https?://([^/]+)/([^/]+)/([^/]+)/pull/\d+", url or "")
    if not m:
        return None
    path = f"{m.group(2)}/{m.group(3)}"
    return path if m.group(1).lower() == "github.com" else f"{m.group(1)}/{path}"


def _fork_keys(info: dict | None, url: str) -> dict:
    """The five fork/publish intake keys from a gh view dict (every key null when gh gave nothing)."""
    info = info or {}
    owner, repo = info.get("headRepositoryOwner"), info.get("headRepository")
    login = owner.get("login") if isinstance(owner, dict) else None
    name = repo.get("name") if isinstance(repo, dict) else None
    cross, mcm = info.get("isCrossRepository"), info.get("maintainerCanModify")
    return {
        "head_ref": info.get("headRefName") if isinstance(info.get("headRefName"), str) else None,
        "head_repo": f"{login}/{name}" if login and name else None,
        "base_repo": _repo_from_url(url),
        "cross_repository": cross if isinstance(cross, bool) else None,
        "maintainer_can_modify": mcm if isinstance(mcm, bool) else None,
    }


def publish_mode(c1: dict | None) -> str | None:
    """'push' (same repo) | 'new-pr' (fork) | None (unknown); maintainer_can_modify never changes it."""
    cross = (c1 or {}).get("cross_repository")
    if cross is False:
        return "push"
    if cross is True:
        return "new-pr"
    return None


GRADER_PIN_FILES = tuple(f".laiath/scripts/{n}.py" for n in (
    "review_score", "pr_review", "pr_review_checks", "pr_impact", "pr_judge", "pr_preflight", "pr_run_env",
    "pr_fix", "check_verdict", "validation_status", "binary_guard")) + (
    ".laiath/pr-review-policy.json", ".claude/hooks/_option_pipeline.py")


def _import_names(tree) -> set:
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module)
            names.update(f"{node.module}.{a.name}" for a in node.names if a.name != "*")
    return names


_SCRIPT_NAME = re.compile(r"^[A-Za-z0-9_]+\.py$")


def _subprocess_targets(tree) -> set:
    """Script basenames a grader runs by path: the right operand of `X / "name.py"` or the first argument of
    `.with_name("name.py")`. The graders run these as subprocesses, so no import shows them."""
    out = set()
    for node in ast.walk(tree):
        c = None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            c = node.right
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "with_name" and node.args):
            c = node.args[0]
        if isinstance(c, ast.Constant) and isinstance(c.value, str) and _SCRIPT_NAME.match(c.value):
            out.add(c.value)
    return out


def grader_pin_files(root) -> tuple:
    """Sorted repo-relative pin list: GRADER_PIN_FILES plus the static import closure of its .py seeds under
    .laiath/scripts/. Derived, because the fixed list missed 7 imported graders (plan.md 10.3)."""
    base = Path(root)
    scripts = ".laiath/scripts"
    pinned = set(GRADER_PIN_FILES)
    todo = [p for p in GRADER_PIN_FILES if p.endswith(".py")]
    walked = set()
    while todo:
        rel = todo.pop()
        if rel in walked:
            continue
        walked.add(rel)
        try:
            tree = ast.parse((base / rel).read_bytes())
        except (OSError, SyntaxError, ValueError):
            continue
        for nm in _subprocess_targets(tree):
            cand = f"{scripts}/{nm}"
            if (base / cand).is_file() and cand not in pinned:
                pinned.add(cand)
                todo.append(cand)
        for name in _import_names(tree):
            parts = name.split(".")
            found = None
            for cand in (f"{scripts}/{'/'.join(parts)}.py", f"{scripts}/{'/'.join(parts)}/__init__.py"):
                if (base / cand).is_file():
                    found = cand
                    break
            if found is None:
                continue
            for i in range(1, len(parts)):
                pkg = f"{scripts}/{'/'.join(parts[:i])}/__init__.py"
                if (base / pkg).is_file():
                    pinned.add(pkg)
                    todo.append(pkg)
            pinned.add(found)
            todo.append(found)
    return tuple(sorted(pinned))


def grader_digest(root) -> dict:
    """{path: sha256 hex} of every grader_pin_files(root) file under root; 'missing' for an absent file."""
    out = {}
    for rel in grader_pin_files(root):
        try:
            out[rel] = hashlib.sha256((Path(root) / rel).read_bytes()).hexdigest()
        except OSError:
            out[rel] = "missing"
    return out


def cmd_intake(args: argparse.Namespace) -> int:
    task_dir = Path(args.task).resolve()
    if not task_dir.is_dir():
        return _fail(f"task dir not found: {task_dir}")
    repo_root = _repo_root(task_dir)
    if repo_root is None:
        return _fail("task dir is not in a git repo")
    task_json = task_dir / "task.json"
    tj = _read_json(task_json)
    if tj is None:
        return _fail(f"cannot read {task_json}")

    number, url, title, author, body = 0, "", "", "", ""
    fetched_ref = ""
    info = None
    if args.offline:
        if not args.head or not args.base:
            return _fail("--offline needs --head <sha> and --base <ref>")
        rc, head = _git(repo_root, "rev-parse", "--verify", args.head + "^{commit}")
        if rc != 0:
            return _fail(f"bad --head {args.head}: {head}")
        rc, base_tip = _git(repo_root, "rev-parse", "--verify", args.base + "^{commit}")
        if rc != 0:
            return _fail(f"bad --base {args.base}: {base_tip}")
        base_ref = args.base
        if args.pr:  # metadata only (read-only gh view); head/base stay the given ones
            number = _parse_pr_number(str(args.pr)) or 0
            if not number:
                return _fail(f"cannot read a PR number from {args.pr!r}")
            info = _gh_view(repo_root, str(args.pr), args.repo)
            if not info:
                return _fail("gh pr view failed (--offline --pr needs the PR metadata; drop --pr to skip it)")
            number = int(info.get("number") or number)
            url, title = info.get("url") or "", info.get("title") or ""
            author = (info.get("author") or {}).get("login", "") if isinstance(info.get("author"), dict) \
                else str(info.get("author") or "")
            body = info.get("body") or ""
    else:
        ref = args.pr or ((tj.get("meta") or {}).get("pr") or {}).get("ref")
        if not ref:
            return _fail("no PR: pass --pr N|url (or create the task with --pr)")
        number = _parse_pr_number(str(ref)) or 0
        if not number:
            return _fail(f"cannot read a PR number from {ref!r}")
        info = _gh_view(repo_root, str(ref), args.repo)
        if not info:
            return _fail("gh pr view failed")
        number = int(info.get("number") or number)
        url, title = info.get("url") or "", info.get("title") or ""
        author = (info.get("author") or {}).get("login", "") if isinstance(info.get("author"), dict) \
            else str(info.get("author") or "")
        body = info.get("body") or ""
        head = info.get("headRefOid") or ""
        base_ref = info.get("baseRefName") or ""
        base_tip = info.get("baseRefOid") or ""
        remote = args.remote
        pr_ref = f"pull/{number}/head"
        p = run_allowed(["git", "-C", str(repo_root), "ls-remote", remote, f"refs/{pr_ref}"])
        if p.returncode != 0 or not p.stdout.strip():
            return _fail(f"git ls-remote {remote} refs/{pr_ref}: {(p.stderr or 'no such ref').strip()}")
        if not base_tip:  # older gh without baseRefOid: take the base branch tip from the remote
            p = run_allowed(["git", "-C", str(repo_root), "fetch", remote, f"refs/heads/{base_ref}"])
            rc, base_tip = _git(repo_root, "rev-parse", "--verify", "FETCH_HEAD^{commit}")
            if p.returncode != 0 or rc != 0:
                return _fail(f"cannot resolve base tip of {base_ref}: {p.stderr.strip()}")
        fetched_ref = f"refs/laiath-review/pr-{number}"
        p = run_allowed(["git", "-C", str(repo_root), "fetch", remote, f"+{pr_ref}:{fetched_ref}"])
        if p.returncode != 0:
            return _fail(f"git fetch failed: {p.stderr.strip()}")
        rc, got = _git(repo_root, "rev-parse", "--verify", fetched_ref + "^{commit}")
        if rc != 0 or (head and got != head):
            return _fail(f"fetched {fetched_ref} is {got}, PR head is {head} (PR moved; re-run intake)")
        head = got

    rc, merge_base = _git(repo_root, "merge-base", base_tip, head)
    if rc != 0 or not merge_base:
        return _fail(f"no merge-base of {base_tip} and {head}: {merge_base}")
    ns = run_allowed(["git", "-C", str(repo_root), "-c", "core.quotePath=false", "diff", "--name-status",
                      f"{merge_base}..{head}"], raw=True)
    if ns.returncode != 0:
        return _fail(f"git diff failed: {(ns.stdout + ns.stderr).decode('utf-8', 'replace').strip()}")
    files, grader_files, kernel_touched = classify_files(ns.stdout.decode("utf-8", "replace"))
    p = run_allowed(["git", "-C", str(repo_root), "-c", "core.quotePath=false",
                     "-c", "attr.tree=4b825dc642cb6eb9a060e54bf8d69288fbee4904",
                     "diff", "--text", "--no-ext-diff", "--no-textconv", f"{merge_base}..{head}"], raw=True)
    if p.returncode != 0:
        return _fail(f"git diff failed: {p.stderr.decode('utf-8', 'replace').strip()}")
    diff_bytes = p.stdout

    # review worktree at head (fail-safe order, RT-12: nothing is written before it exists)
    bw = SCRIPTS_DIR / "baseline_worktree.py"
    p = run_allowed([sys.executable, str(bw), str(task_dir), "--base", head], timeout=900)
    if p.returncode != 0:
        return _fail(f"baseline_worktree failed: {(p.stderr or p.stdout).strip()}")
    kv = dict(l.split("=", 1) for l in p.stdout.splitlines() if "=" in l)
    worktree = kv.get("BASELINE_WORKTREE", "")
    if not worktree or kv.get("BASELINE_SHA") != head:
        return _fail(f"unexpected baseline_worktree output: {p.stdout.strip()}")
    # task_base.capture's record shape, built through run_allowed (its `git branch` call is outside ALLOWED_ARGV, D7)
    rc, sha = _git(Path(worktree), "rev-parse", "--verify", f"{merge_base}^{{commit}}")
    if rc != 0 or not _SHA_RE.match(sha):
        return _fail(f"cannot resolve revision {merge_base!r} to a commit")
    rc, br = _git(Path(worktree), "rev-parse", "--abbrev-ref", "HEAD")
    rec = {"sha": sha, "how": "pr-intake", "branch": br if rc == 0 and br and br != "HEAD" else None}

    _rc, trusted_head = _git(TRUSTED_ROOT, "rev-parse", "HEAD")
    c1 = {
        "schema": INTAKE_SCHEMA, "number": number, "url": url, "title": title, "author": author,
        "body_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
        "base_ref": base_ref, "base_tip_sha": base_tip, "head_sha": head, "merge_base": merge_base,
        "fetched_ref": fetched_ref, "worktree": worktree, "files": files,
        "harness_touched": bool(grader_files), "grader_files": grader_files,
        "kernel_touched": kernel_touched, "trusted_root": str(TRUSTED_ROOT),
        "trusted_head_sha": trusted_head if _rc == 0 else "",
        **_fork_keys(info, url),
        "remote": args.remote, "created_ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (task_dir / "pr-body.md").write_text(body, encoding="utf-8")
    (task_dir / "pr.diff").write_bytes(diff_bytes)
    tj[task_base.FIELD] = rec
    _write_json(task_json, tj)
    _write_json(task_dir / INTAKE_FILE, c1)
    print(f"intake ok: head={head} merge_base={merge_base} worktree={worktree} "
          f"harness_touched={str(c1['harness_touched']).lower()}")
    return 0


# --------------------------------------------------------------------------------------------
# intake-check
# --------------------------------------------------------------------------------------------

_C1_KEYS = ("number", "head_sha", "base_tip_sha", "merge_base", "worktree", "files", "harness_touched",
            "grader_files", "kernel_touched", "trusted_root", "remote")


def load_intake(task_dir: Path) -> dict | None:
    return _read_json(Path(task_dir) / INTAKE_FILE)


def intake_findings(task_dir: Path) -> list[tuple[str, str]]:
    task_dir = Path(task_dir).resolve()
    c1 = load_intake(task_dir)
    if c1 is None:
        return [("intake-missing", f"{INTAKE_FILE} missing or not a JSON object")]
    bad = [k for k in _C1_KEYS if k not in c1]
    if c1.get("schema") != INTAKE_SCHEMA or bad or not _SHA_RE.match(str(c1.get("head_sha", ""))):
        return [("intake-malformed", f"schema/keys/head_sha invalid (missing {bad})")]
    wt = Path(c1["worktree"])
    if not wt.is_dir():
        return [("worktree-missing", f"review worktree {wt} not found")]
    out: list[tuple[str, str]] = []
    if Path(str(c1["trusted_root"])).resolve() != TRUSTED_ROOT.resolve():
        out.append(("trusted-root-mismatch",
                    f"C1 trusted_root {c1['trusted_root']} != this checkout {TRUSTED_ROOT}"))
    rc, head = _git(wt, "rev-parse", "HEAD")
    if rc != 0 or head != c1["head_sha"]:
        out.append(("worktree-head-mismatch", f"worktree HEAD {head} != head_sha {c1['head_sha']}"))
    rc, st = _git(wt, "-c", "attr.tree=4b825dc642cb6eb9a060e54bf8d69288fbee4904", "-c", "core.autocrlf=false",
                  "status", "--porcelain", *STATUS_PATHSPEC)
    if rc != 0 or st:
        out.append(("worktree-dirty", f"git status --porcelain not empty: {st.splitlines()[:3]}"))
    rc, ig = _git(wt, "status", "--porcelain", "--ignored", "-uall", "--", ".laiath")
    link = f".laiath/tasks/{task_dir.name}"
    extra = []
    for line in ig.splitlines():
        p = line[3:].strip().strip('"').replace("\\", "/").rstrip("/")
        runtime = p.startswith(HARNESS_RUNTIME) and "/" not in p[len(".laiath/"):]
        if p != link and not p.startswith(link + "/") and not runtime:
            extra.append(p)
    if rc != 0 or extra:
        out.append(("worktree-laiath-dirty", f"entries under .laiath other than the task link: {extra[:3]}"))
    return out


def cmd_intake_check(args: argparse.Namespace) -> int:
    fs = intake_findings(Path(args.task))
    for code, msg in fs:
        print(f"INTAKE-FINDING {code} {msg}")
    if not fs:
        print("intake-check ok")
    return 1 if fs else 0


# --------------------------------------------------------------------------------------------
# scope-check (C2)
# --------------------------------------------------------------------------------------------

def _claim_keys(claim: dict) -> list[tuple[str, str]]:
    """(key, part) per claimed key: `<model>:<part>` and `feature:<id>` (part '')."""
    models = claim.get("models") or ["*"]  # '*' = a part claim naming no model
    keys = [(f"{m}:{p}", p) for m in models for p in claim.get("paths") or []]
    keys += [(f"feature:{f}", "") for f in claim.get("features") or []]
    return keys


def scope_findings(task_dir) -> list[tuple[str, str]]:
    """C2 findings of `<task>/scope/pr-scope.json` (plan.md C2); [] means valid."""
    task_dir = Path(task_dir)
    d = _read_json(task_dir / SCOPE_FILE)
    if d is None:
        return [("scope-missing", f"{SCOPE_FILE} missing or not a JSON object")]
    out: list[tuple[str, str]] = []
    if d.get("schema") != SCOPE_SCHEMA:
        out.append(("schema-invalid", f"schema must be {SCOPE_SCHEMA}"))
    claims = d.get("claims")
    paths = d.get("paths")
    req = d.get("required_paths")
    if not isinstance(claims, list) or not isinstance(paths, dict) or not isinstance(req, list):
        out.append(("schema-invalid", "claims (list), paths (object), required_paths (list) required"))
        return out
    for c in d.get("classes") or []:
        if c not in CLASSES:
            out.append(("schema-invalid", f"class {c!r} not in {CLASSES}"))

    # pin
    c1 = load_intake(task_dir)
    pr = d.get("pr") if isinstance(d.get("pr"), dict) else {}
    if c1 is None:
        out.append(("pr-pin-mismatch", f"{INTAKE_FILE} missing; cannot compare the pin"))
    else:
        for k in ("head_sha", "merge_base"):
            if pr.get(k) != c1.get(k):
                out.append(("pr-pin-mismatch", f"pr.{k} {pr.get(k)!r} != intake {c1.get(k)!r}"))
        if pr.get("number") != c1.get("number"):
            out.append(("pr-pin-mismatch", f"pr.number {pr.get('number')!r} != intake {c1.get('number')!r}"))

    # parts vocabulary
    for p in PARTS:
        if p not in paths:
            out.append(("part-unknown", f"paths has no entry for part {p}"))
    for p in paths:
        if p not in PARTS:
            out.append(("part-unknown", f"paths.{p} is not one of {PARTS}"))
    for p in req:
        if p not in PARTS:
            out.append(("part-unknown", f"required_paths part {p!r} is not one of {PARTS}"))

    # claims
    body_p = task_dir / "pr-body.md"
    body = body_p.read_text(encoding="utf-8") if body_p.is_file() else ""
    claimed_parts: set[str] = {p for p, v in paths.items() if isinstance(v, dict) and v.get("claimed")}
    for cl in claims:
        cid = cl.get("id", "?") if isinstance(cl, dict) else "?"
        if not isinstance(cl, dict):
            out.append(("schema-invalid", "claim is not an object"))
            continue
        if not cl.get("quote") or cl["quote"] not in body:
            out.append(("claim-quote-missing", f"{cid}: quote is not a substring of pr-body.md"))
        if cl.get("kind") not in KINDS:
            out.append(("schema-invalid", f"{cid}: kind {cl.get('kind')!r} not in {KINDS}"))
        for p in cl.get("paths") or []:
            if p not in PARTS:
                out.append(("part-unknown", f"{cid}: claim path {p!r} is not one of {PARTS}"))
            claimed_parts.add(p)
    if sorted(p for p in req if p in PARTS) != sorted(p for p in claimed_parts if p in PARTS) \
            or len(set(req)) != len(req):
        out.append(("required-paths-mismatch",
                    f"required_paths {sorted(req)} != claimed parts {sorted(claimed_parts)}"))

    # evidence
    ev_re = re.compile(r".+:\d+")
    for p, v in paths.items():
        if isinstance(v, dict) and v.get("diff_reached"):
            ev = v.get("evidence") or []
            if not ev or not all(isinstance(e, str) and ev_re.fullmatch(e) for e in ev):
                out.append(("evidence-missing", f"paths.{p}: diff_reached without file:line evidence"))

    # claim-unreached: a claimed key no C3 item reaches (impact.json), else the part's diff_reached
    impact = _read_json(task_dir / "impact.json")
    reached = {i.get("key") for i in (impact or {}).get("items", []) if isinstance(i, dict)}
    for cl in claims:
        if not isinstance(cl, dict):
            continue
        for key, part in _claim_keys(cl):
            if impact is not None:
                ok = key in reached or (key.startswith("*:") and any(
                    isinstance(r, str) and r.endswith(":" + part) for r in reached))
            else:
                v = paths.get(part) if part else None
                ok = bool(isinstance(v, dict) and v.get("diff_reached")) if part else True
            if not ok:
                out.append(("claim-unreached", f"{cl.get('id', '?')}: claimed key {key} is not reached by the diff"))
    return out


def cmd_scope_check(args: argparse.Namespace) -> int:
    task_dir = Path(args.task).resolve()
    fs = intake_findings(task_dir)
    if fs:
        for code, msg in fs:
            print(f"INTAKE-FINDING {code} {msg}")
        return 1
    fs = scope_findings(task_dir)
    for code, msg in fs:
        print(f"SCOPE-FINDING {code} {msg}")
    if not fs:
        print("scope-check ok")
    return 1 if fs else 0


def _checks_cmd(name: str):
    def run(args: argparse.Namespace) -> int:
        import pr_review_checks  # lazy: pr_review_checks imports this module
        return getattr(pr_review_checks, "cmd_" + name.replace("-", "_"))(args)
    return run


COMMANDS = {
    "intake-check": cmd_intake_check,
    "scope-check": cmd_scope_check,
    "testset-check": _checks_cmd("testset-check"),
    "runs-check": _checks_cmd("runs-check"),
    "rv-check": _checks_cmd("rv-check"),
    "redteam-check": _checks_cmd("redteam-check"),
}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("intake")
    pi.add_argument("task")
    pi.add_argument("--pr", default=None)
    pi.add_argument("--repo", default=None)
    pi.add_argument("--remote", default="origin")
    pi.add_argument("--offline", action="store_true")
    pi.add_argument("--head", default=None)
    pi.add_argument("--base", default=None)
    for name in COMMANDS:
        sub.add_parser(name).add_argument("task")
    args = ap.parse_args(argv)
    if args.cmd == "intake":
        return cmd_intake(args)
    return COMMANDS[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
