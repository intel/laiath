#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Create/reuse a detached baseline worktree, initialise the submodules the main checkout has
initialised (offline, from its module stores), and LINK (not copy) the task dir into it.

Usage: baseline_worktree.py <task-dir> [--base <sha>]

Prints BASELINE_WORKTREE=<path> and BASELINE_SHA=<sha>. Exit 0 ok / 2 error.
"""

from __future__ import annotations

import argparse
import atexit
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import laiath_tmp  # noqa: E402
import task_base  # noqa: E402
import validation_status  # noqa: E402


EMPTY_TREE = "4b825dc642cb6eb9a060e54bf8d69288fbee4904"


def _git(args: list[str], cwd: Path, env: dict | None = None) -> tuple[int, str]:
    p = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, env=env)
    return p.returncode, (p.stdout + p.stderr).strip()


def _gitb(args: list[str], cwd: Path, env: dict | None, inp: bytes | None = None) -> tuple[int, bytes]:
    p = subprocess.run(["git", *args], cwd=cwd, capture_output=True, input=inp, env=env)
    return p.returncode, p.stdout


def _pr_env(base_env: dict, nohooks: str | Path) -> dict:
    """pr-review git env: no checkout attributes / LFS smudge / hooks / prompts; config entries are APPENDED
    after any GIT_CONFIG_COUNT already in `base_env` (plan.md D8 (2b)). `nohooks` is a fresh, empty directory
    made per run (never a persistent path a PR process could plant a hook in)."""
    env = dict(base_env)
    env.update(GIT_LFS_SKIP_SMUDGE="1", GIT_ALLOW_PROTOCOL="file", GIT_TERMINAL_PROMPT="0")
    try:
        n = int(env.get("GIT_CONFIG_COUNT", "0") or 0)
    except ValueError:
        n = 0
    cfg = [("attr.tree", EMPTY_TREE), ("core.autocrlf", "false"), ("core.eol", "lf"),
           ("filter.lfs.smudge", ""), ("filter.lfs.process", ""), ("filter.lfs.required", "false"),
           ("core.hooksPath", str(nohooks))]
    for i, (k, v) in enumerate(cfg):
        env[f"GIT_CONFIG_KEY_{n + i}"] = k
        env[f"GIT_CONFIG_VALUE_{n + i}"] = v
    env["GIT_CONFIG_COUNT"] = str(n + len(cfg))
    return env


def _hash_blob(data: bytes, wt: Path, env: dict) -> str:
    rc, out = _gitb(["hash-object", "--no-filters", "--stdin"], wt, env, data)
    return out.decode().strip() if rc == 0 else ""


def _verify(wt: Path, sha: str, env: dict, fresh: bool, task_name: str = "",
            excl: bool = True) -> list[str]:
    """Paths whose checked-out bytes differ from the blobs of commit `sha` (read from the commit, never from the
    worktree's own index). Submodules: an initialised one is compared at its gitlink and recursed into, an
    uninitialised one must be an empty folder."""
    bad: list[str] = []
    rc, out = _gitb(["ls-tree", "-r", "-z", sha], wt, env)
    if rc != 0:
        return ["<ls-tree failed>"]
    want: dict[str, tuple[str, str]] = {}
    for ent in out.split(b"\0"):
        if not ent:
            continue
        meta, _, path = ent.partition(b"\t")
        mode, _typ, oid = meta.decode().split()
        want[os.fsdecode(path)] = (mode, oid)
    rc, out = _gitb(["ls-files", "-z"], wt, env)
    indexed = {os.fsdecode(e) for e in out.split(b"\0") if e}
    bad += sorted(indexed - set(want))
    bad += sorted(set(want) - indexed)
    blobs: list[str] = []
    for path, (mode, oid) in sorted(want.items()):
        full = wt / path
        if mode in ("100644", "100755"):
            if full.is_symlink() or not full.is_file():
                bad.append(path)
            elif "\n" in path or "\r" in path or path.startswith('"'):
                rc, o = _gitb(["hash-object", "--no-filters", "--", path], wt, env)
                if rc != 0 or o.decode().strip() != oid:
                    bad.append(path)
            else:
                blobs.append(path)
        elif mode == "120000":
            try:
                data = os.fsencode(os.readlink(full)) if full.is_symlink() else full.read_bytes()
            except OSError:
                bad.append(path)
                continue
            if _hash_blob(data, wt, env) != oid:
                bad.append(path)
        elif mode == "160000":
            if not full.is_dir():
                bad.append(path)
            elif not any(full.iterdir()):
                continue  # not held locally: stays an empty folder
            else:
                rc, top = _git(["rev-parse", "--show-toplevel"], full, env)
                if rc != 0 or os.path.normcase(os.path.realpath(top)) != os.path.normcase(os.path.realpath(full)):
                    bad.append(path)  # a non-empty folder that is not its own repository
                    continue
                rc, head = _git(["rev-parse", "HEAD"], full, env)
                if rc != 0 or head != oid:
                    bad.append(path)
                else:
                    bad += [f"{path}/{b}" for b in _verify(full, oid, env, fresh, excl=False)]
        else:
            bad.append(path)
    if blobs:
        rc, out = _gitb(["hash-object", "--no-filters", "--stdin-paths"], wt, env,
                        ("\n".join(blobs) + "\n").encode())
        got = out.decode().split()
        if rc != 0 or len(got) != len(blobs):
            bad += blobs
        else:
            bad += [p for p, h in zip(blobs, got) if h != want[p][1]]
    # files outside the commit: a fresh worktree must have none at all (ignored ones included); on reuse the
    # harness's own link / runtime file and ignored build output (`target/`) from an earlier R4 are allowed
    rc, out = _gitb(["ls-files", "--others", "-z"], wt, env)
    for e in out.split(b"\0"):
        if not e:
            continue
        p = os.fsdecode(e)
        if not fresh and excl and (p == f".laiath/tasks/{task_name}" or p.startswith(f".laiath/tasks/{task_name}/")
                          or (p.startswith(".laiath/.machine-liveness.json") and "/" not in p[len(".laiath/"):])
                          or p.startswith("laiath/target/") or p.startswith("ci-reports/")):
            continue
        bad.append(p)
    return bad


def _post_add_hook(wt: Path) -> None:  # test seam: runs between worktree add and verify
    return None


def _init_submodules(d: Path, mods: Path, env: dict | None = None) -> tuple[int, str]:
    """Init (offline) the submodules of `d` that `mods` (a git modules dir) already holds."""
    if not (d / ".gitmodules").is_file():
        return 0, ""
    rc, out = _git(["config", "-f", ".gitmodules", "--get-regexp", r"\.path$"], d, env)
    if rc != 0:
        return 0, ""
    kept = []
    for line in out.splitlines():
        key, _, path = line.partition(" ")
        name = key[len("submodule."):-len(".path")]
        if (mods / name / "HEAD").is_file() and (mods / name / "objects").is_dir():
            kept.append((name, path.strip()))
    if not kept:
        return 0, ""
    cfg: list[str] = ["-c", "protocol.file.allow=always"]
    for name, _ in kept:
        _, url = _git(["--git-dir", str(mods / name), "config", "remote.origin.url"], d, env)
        if url:
            cfg += ["-c", f"url.{(mods / name).as_posix()}.insteadOf={url}"]
    rc, out = _git([*cfg, "submodule", "update", "--init", "--", *[p for _, p in kept]], d, env)
    if rc != 0:
        return rc, (out.splitlines() or [""])[-1]
    for name, path in kept:
        rc, msg = _init_submodules(d / path, mods / name / "modules", env)
        if rc != 0:
            return rc, msg
    return 0, ""


def _is_link(p: Path) -> bool:
    if p.is_symlink():
        return True
    try:  # Windows junction
        return bool(os.path.isjunction(p))
    except AttributeError:
        return False


def _make_link(target: Path, link: Path) -> None:
    try:
        os.symlink(target, link, target_is_directory=True)
    except OSError:
        if sys.platform != "win32":
            raise
        import _winapi  # type: ignore

        _winapi.CreateJunction(str(target), str(link))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("task_dir")
    ap.add_argument("--base", default=None)
    args = ap.parse_args()

    task_dir = Path(args.task_dir).resolve()
    if not task_dir.is_dir():
        print(f"ERROR: task dir not found: {task_dir}", file=sys.stderr)
        return 2
    root = task_base.checkout_root(task_dir)
    if root is None:
        print(f"ERROR: not in a git repo: {task_dir}", file=sys.stderr)
        return 2
    repo_root = root.resolve()

    base = validation_status._resolve_required_base(args, repo_root, task_dir)
    if not base:
        print("ERROR: cannot resolve base commit (use --base)", file=sys.stderr)
        return 2
    rc, sha = _git(["rev-parse", "--verify", base + "^{commit}"], repo_root)
    if rc != 0:
        print(f"ERROR: bad base {base}: {sha}", file=sys.stderr)
        return 2

    import task_types  # noqa: E402

    pr = task_types.pipeline(task_types.task_type(task_dir)) == "pr-review"
    env = None
    if pr:
        hooks = laiath_tmp.mkdtemp(prefix="laiath-prreview-nohooks-")
        atexit.register(shutil.rmtree, hooks, True)
        env = _pr_env(dict(os.environ), hooks)
    # reused per sha, so it lives outside the swept `run/`: removed only by this script's cleanup or `git worktree remove`
    tseg = re.sub(r"[^A-Za-z0-9_.-]", "_", task_dir.name)[:40]
    wt = laiath_tmp.scratch_dir("worktrees") / f"laiath-{'prreview' if pr else 'baseline'}-{tseg}-{sha[:8]}"
    fresh = not wt.exists()
    if not fresh:
        rc, head = _git(["rev-parse", "HEAD"], wt, env)
        if rc != 0 or head != sha:
            print(f"ERROR: {wt} exists at {head}, not {sha}; "
                  f"run `git worktree remove --force {wt}` first", file=sys.stderr)
            return 2
    else:
        rc, out = _git(["worktree", "add", "--detach", str(wt), sha], repo_root, env)
        if rc != 0:
            print(f"ERROR: git worktree add failed: {out}", file=sys.stderr)
            return 2
        _post_add_hook(wt)

    rc, common = _git(["rev-parse", "--path-format=absolute", "--git-common-dir"], repo_root, env)
    if rc != 0:
        print(f"ERROR: git common dir: {common}", file=sys.stderr)
        return 2
    rc, msg = _init_submodules(wt, Path(common) / "modules", env)
    if rc != 0:
        print(f"ERROR: submodule init failed in {wt}: {msg}", file=sys.stderr)
        return 2
    if pr:
        bad = _verify(wt, sha, env, fresh, task_dir.name)
        if bad:
            if fresh:  # never leave an unverified worktree for a later run to reuse
                _git(["worktree", "remove", "--force", str(wt)], repo_root, env)
            print(f"ERROR: worktree-bytes-mismatch {len(bad)} paths, first {bad[0]}", file=sys.stderr)
            return 2

    link = wt / ".laiath" / "tasks" / task_dir.name
    if link.exists() or _is_link(link):
        if _is_link(link):
            if link.resolve() != task_dir:
                print(f"ERROR: {link} points elsewhere ({link.resolve()})", file=sys.stderr)
                return 2
        else:
            print(f"ERROR: {link} is a real directory; remove the copied task dir first",
                  file=sys.stderr)
            return 2
    else:
        link.parent.mkdir(parents=True, exist_ok=True)
        _make_link(task_dir, link)

    print(f"BASELINE_WORKTREE={wt}")
    print(f"BASELINE_SHA={sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
