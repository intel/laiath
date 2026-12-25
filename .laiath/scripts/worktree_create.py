#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Create a feature worktree `<primary>/.laiath/tmp/worktrees/<slug>` on branch `feat/<slug>`.

The branch starts at a remote-tracking base ref (default: resolved by `laiath_resolve.base_ref`). `main` is never checked out
or modified. Gitignored per-developer files are copied from the primary checkout and `.laiath/tasks` becomes a
symlink to the primary's `.laiath/tasks`, so task artifacts survive `git worktree remove`.

With `--wp <n>` it creates a SUB-worktree of the parent worktree `<slug>`: dir
`<primary>/.laiath/tmp/worktrees/<slug>--wp<n>`, branch `wp/<slug>/<n>` from the parent branch `feat/<slug>` HEAD,
same provisioning (tasks symlink included). Depth is capped at 3 levels: a sub-worktree has no children.

Usage: worktree_create.py <slug> [--wp N] [--base REF] [--primary PATH] [--fetch] [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

WP_PREFIX = "wp"
COPY_PATHS = (
    ".laiath/.developer",
    ".laiath/.claim-audit-mode",
    ".claude/settings.local.json",
    ".laiath/reference-repos.json",
    ".laiath/platforms",
)
# Extra symlinks to the primary checkout (skipped when the primary has none; a real dir is never replaced).
SYMLINK_PATHS = (".venv",)


def git(cwd: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=str(cwd), capture_output=True, text=True, check=check)


def default_primary() -> Path:
    here = Path.cwd()
    common = git(here, "rev-parse", "--path-format=absolute", "--git-common-dir").stdout.strip()
    return Path(common).parent


def _task_json(primary: Path, task: str | None) -> Path | None:
    """task.json of `task` (name, or repo-relative path) else of the session pointer; None when unresolvable."""
    if not task:
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from common.paths import get_current_task
            task = get_current_task(primary)
        except Exception:
            task = None
    if not task:
        return None
    p = primary / ".laiath" / "tasks" / task.replace("\\", "/").rstrip("/").split("/")[-1] / "task.json"
    return p if p.is_file() else None


def record_worktree(primary: Path, task: str | None, wt: Path, branch: str, slug: str, base: str) -> str | None:
    """Write meta.worktree {path, branch, slug, base} into the primary task.json; quiet no-op without a task."""
    tj = _task_json(primary, task)
    if tj is None:
        return None
    try:
        data = json.loads(tj.read_text(encoding="utf-8"))
        meta = data.setdefault("meta", {})
        if not isinstance(meta, dict):
            return None
        meta["worktree"] = {"path": str(wt), "branch": branch, "slug": slug, "base": base}
        tmp = tj.with_name(tj.name + f".{os.getpid()}.tmp")       # temp file + os.replace: a reader never sees a half-written task.json
        try:
            tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, tj)
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
    except (OSError, ValueError):
        return None
    return str(tj)


def _epic_branch_refusal(primary: Path, task: str | None, branch: str) -> str | None:
    """Epic child of task: bind child -> branch in the epic state; refusal text when a sibling child holds the branch."""
    tj = _task_json(primary, task)
    if tj is None:
        return None
    try:
        td = json.loads(tj.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not (isinstance(td, dict) and td.get("parent") and (td.get("meta") or {}).get("stage_id")):
        return None
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import epic
        return epic.bind_child_branch(tj.parent.parent / str(td["parent"]), tj.parent.name, branch)
    except (ImportError, OSError, ValueError):
        return None


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("slug")
    ap.add_argument("--wp", type=int, default=None, help="create sub-worktree wp/<slug>/<N> of parent worktree <slug>")
    ap.add_argument("--base", default=None, help="remote-tracking base ref (default: laiath_resolve.base_ref)")
    ap.add_argument("--primary", default=None)
    ap.add_argument("--fetch", action="store_true", help="git fetch the base's remote first")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--task", default=None, help="task dir/name to record meta.worktree in (default: the session pointer)")
    a = ap.parse_args(argv)

    primary = Path(a.primary).resolve() if a.primary else default_primary()
    base_source = "--base"
    if a.base is None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import laiath_resolve
        _r, _b, base_source = laiath_resolve.base_ref(primary)
        a.base = f"{_r}/{_b}"
        base_source = f"resolved from {base_source}"
    wt = primary / ".laiath" / "tmp" / "worktrees" / a.slug
    branch = f"feat/{a.slug}"
    dry = a.dry_run
    if a.wp is not None:
        if "--wp" in a.slug or a.slug.startswith(WP_PREFIX + "/") or "/" in a.slug:
            print(f"ERROR: {a.slug!r} looks like a sub-worktree; depth is capped at 3 levels (no sub of a sub)", file=sys.stderr)
            return 2
        parent_wt = wt
        parent_branch = branch
        if not (parent_wt / ".git").exists() or git(primary, "rev-parse", "--verify", "-q", f"refs/heads/{parent_branch}", check=False).returncode != 0:
            print(f"ERROR: parent worktree {parent_wt} / branch {parent_branch} is absent; run worktree_create.py {a.slug} first", file=sys.stderr)
            return 2
        wt = primary / ".laiath" / "tmp" / "worktrees" / f"{a.slug}--wp{a.wp}"
        branch = f"{WP_PREFIX}/{a.slug}/{a.wp}"
        a.base = parent_branch

    def act(msg: str) -> None:
        print(("DRY-RUN " if dry else "") + msg)

    if a.wp is not None:
        pass  # base is the local parent branch; no remote check or fetch
    elif "/" not in a.base or git(primary, "rev-parse", "--verify", "-q", f"refs/remotes/{a.base}", check=False).returncode != 0:
        if a.fetch and "/" in a.base:
            pass  # fetch below may create the ref
        else:
            print(f"ERROR: base {a.base!r} is not a remote-tracking ref (refs/remotes/{a.base}); use --fetch or fix --base ({base_source})", file=sys.stderr)
            return 2
    if a.fetch and a.wp is None:
        remote = a.base.split("/", 1)[0]
        act(f"git fetch {remote}")
        if not dry:
            r = git(primary, "fetch", remote, check=False)
            if r.returncode != 0:
                print(f"ERROR: git fetch {remote} failed: {r.stderr.strip()}", file=sys.stderr)
                return 2
        if not dry and git(primary, "rev-parse", "--verify", "-q", f"refs/remotes/{a.base}", check=False).returncode != 0:
            print(f"ERROR: base {a.base!r} is still not a remote-tracking ref after fetch", file=sys.stderr)
            return 2

    if a.wp is None and not dry:
        refusal = _epic_branch_refusal(primary, a.task, branch)
        if refusal:
            print(f"ERROR: {refusal}", file=sys.stderr)
            return 2

    if wt.exists() and (wt / ".git").exists():
        act(f"worktree exists: {wt} (idempotent, re-provisioning only)")
    else:
        act(f"git worktree add --no-track -b {branch} {wt} {a.base}")
        if not dry:
            wt.parent.mkdir(parents=True, exist_ok=True)
            have_branch = git(primary, "rev-parse", "--verify", "-q", f"refs/heads/{branch}", check=False).returncode == 0
            cmd = ["worktree", "add", "--no-track"] + ([str(wt), branch] if have_branch else ["-b", branch, str(wt), a.base])
            r = git(primary, *cmd, check=False)
            if r.returncode != 0:
                print(f"ERROR: git worktree add failed: {r.stderr.strip()}", file=sys.stderr)
                return 2

    for rel in COPY_PATHS:
        src, dst = primary / rel, wt / rel
        if not src.exists():
            continue
        act(f"copy {rel}")
        if dry:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)

    tasks_src, tasks_dst = primary / ".laiath" / "tasks", wt / ".laiath" / "tasks"
    act(f"symlink .laiath/tasks -> {tasks_src}")
    if not dry:
        tasks_src.mkdir(parents=True, exist_ok=True)
        if tasks_dst.is_symlink():
            if Path(os.readlink(tasks_dst)).resolve() != tasks_src.resolve():
                tasks_dst.unlink()
        if not tasks_dst.is_symlink():
            if tasks_dst.is_dir():
                if any(tasks_dst.iterdir()):
                    print(f"ERROR: {tasks_dst} is a non-empty directory; refusing to replace it", file=sys.stderr)
                    return 2
                tasks_dst.rmdir()
            elif tasks_dst.exists():
                print(f"ERROR: {tasks_dst} exists and is not a directory", file=sys.stderr)
                return 2
            tasks_dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(tasks_src, tasks_dst)

    for rel in SYMLINK_PATHS:
        src, dst = primary / rel, wt / rel
        if not src.exists():
            continue
        act(f"symlink {rel} -> {src}")
        if dry:
            continue
        if dst.is_symlink():
            if Path(os.readlink(dst)).resolve() == src.resolve():
                continue
            dst.unlink()
        elif dst.exists():
            print(f"WARNING: {dst} is a real path; leaving it (not replaced by a symlink)", file=sys.stderr)
            continue
        os.symlink(src, dst)

    if not dry and a.wp is None:
        rec = record_worktree(primary, a.task, wt, branch, a.slug, a.base)
        if rec:
            print(f"recorded meta.worktree in {rec}")
            try:
                sha = git(wt, "rev-parse", "HEAD").stdout.strip()
                r = subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "task.py"),
                                    "set-base-commit", str(Path(rec).parent), sha],
                                   cwd=primary, capture_output=True, text=True)
                if r.returncode != 0:
                    print(f"warning: set-base-commit failed (exit {r.returncode}): {(r.stderr or r.stdout).strip()[:200]}")
                else:
                    print(f"recorded base_commit {sha[:8]}")
            except Exception as e:  # noqa: BLE001
                print(f"warning: set-base-commit failed: {e}")
    if a.wp is None and not os.environ.get("CARGO_TARGET_DIR"):
        # Shared build cache: a worktree-local hint (gitignored), never a change of user env or .cargo/config.toml.
        # A per-worktree target dir stays possible by exporting CARGO_TARGET_DIR before building.
        target = primary / ".laiath" / "tmp" / "cargo-target"
        export = f"export CARGO_TARGET_DIR={target}"
        if not dry:
            hint = wt / ".laiath" / ".cargo-target"
            hint.parent.mkdir(parents=True, exist_ok=True)
            hint.write_text(str(target) + "\n", encoding="utf-8")
        act(f"write .laiath/.cargo-target -> {target}")
        print(export)
    print(f"worktree: {wt}")
    print(f"branch:   {branch} (base {a.base})")
    print(f"cd {wt}")
    if a.wp is not None:
        print(f"scratch:  .laiath/tasks/<task>/scratch/wp{a.wp}/ (shared task dir via the tasks symlink)")
        print(f"merge:    python3 .laiath/scripts/worktree_merge.py {a.slug} {a.wp} --check, then without --check after committing in the sub-worktree")
        print(f"Worktree: {wt}  (put this line in the WP brief)")
    print(f"Launch hint: start claude with the worktree as the project dir (cd there, then run claude).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
