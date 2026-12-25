#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Merge sub-worktree branches `wp/<slug>/<n>` into the parent worktree branch `feat/<slug>`.

--check          per sub-branch: changed files, pairwise overlaps, and a `git merge-tree --write-tree`
                 prediction (exit 0 clean, 1 conflict predicted); changes nothing.
default          requires the sub worktree and the parent worktree clean and the sub branch ahead of the parent;
                 predicts with merge-tree; if clean runs `git merge --no-ff` in the parent; on a conflict it
                 aborts (unless --keep-conflicts), prints the conflicting files and exits 4.
--update         first merges the parent branch into the sub branch (inside the sub worktree).
--all            every `wp/<slug>/*` branch in numeric order, stopping at the first conflict.

Exit codes: 0 ok, 2 error, 3 refused (dirty / nothing to merge), 4 conflict.

Usage: worktree_merge.py <slug> <n>|--all [--check] [--update] [--keep-conflicts] [--primary PATH]
"""
from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path

from worktree_create import default_primary, git


def conflict_files(parent_wt: Path, parent_branch: str, sub_branch: str) -> tuple[bool, list[str]]:
    r = git(parent_wt, "merge-tree", "--write-tree", "--name-only", parent_branch, sub_branch, check=False)
    if r.returncode == 0:
        return True, []
    if r.returncode != 1:
        raise RuntimeError(f"git merge-tree failed: {r.stderr.strip()}")
    lines = r.stdout.splitlines()[1:]
    files: list[str] = []
    for ln in lines:
        if not ln.strip():
            break
        files.append(ln)
    return False, files


def changed_files(wt: Path, parent_branch: str, sub_branch: str) -> set[str]:
    base = git(wt, "merge-base", parent_branch, sub_branch).stdout.strip()
    return set(git(wt, "diff", "--name-only", base, sub_branch).stdout.split())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("slug")
    ap.add_argument("n", nargs="?", default=None, help="WP number, or omit with --all")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--update", action="store_true")
    ap.add_argument("--keep-conflicts", action="store_true")
    ap.add_argument("--primary", default=None)
    a = ap.parse_args(argv)
    if a.all == (a.n is not None):
        print("ERROR: give exactly one of <n> or --all", file=sys.stderr)
        return 2

    primary = Path(a.primary).resolve() if a.primary else default_primary()
    root = primary / ".laiath" / "tmp" / "worktrees"
    parent_wt = root / a.slug
    parent_branch = f"feat/{a.slug}"
    if not (parent_wt / ".git").exists():
        print(f"ERROR: no parent worktree at {parent_wt}", file=sys.stderr)
        return 2

    head = git(parent_wt, "rev-parse", "--abbrev-ref", "HEAD", check=False).stdout.strip()
    if head != parent_branch:
        print(f"REFUSED: parent worktree {parent_wt} HEAD is {head or '(unknown)'}, expected {parent_branch}", file=sys.stderr)
        return 3

    if a.all:
        refs = git(primary, "for-each-ref", "--format=%(refname:short)", f"refs/heads/wp/{a.slug}/").stdout.split()
        nums = sorted(int(r.rsplit("/", 1)[1]) for r in refs if r.rsplit("/", 1)[1].isdigit())
    else:
        if not a.n.isdigit():
            print(f"ERROR: bad WP number {a.n!r}", file=sys.stderr)
            return 2
        nums = [int(a.n)]
    if not nums:
        print(f"ERROR: no wp/{a.slug}/* branches", file=sys.stderr)
        return 2
    for n in nums:
        if git(primary, "rev-parse", "--verify", "-q", f"refs/heads/wp/{a.slug}/{n}", check=False).returncode != 0:
            print(f"ERROR: branch wp/{a.slug}/{n} does not exist", file=sys.stderr)
            return 2

    if a.check:
        changed = {n: changed_files(parent_wt, parent_branch, f"wp/{a.slug}/{n}") for n in nums}
        rc = 0
        for n in nums:
            print(f"wp {n}: {len(changed[n])} changed file(s): {' '.join(sorted(changed[n])) or '-'}")
        for x, y in itertools.combinations(nums, 2):
            ov = sorted(changed[x] & changed[y])
            if ov:
                print(f"OVERLAP wp {x} / wp {y}: {' '.join(ov)}")
        for n in nums:
            ok, files = conflict_files(parent_wt, parent_branch, f"wp/{a.slug}/{n}")
            if ok:
                print(f"wp {n}: merge predicted clean")
            else:
                rc = 1
                print(f"wp {n}: CONFLICT predicted: {' '.join(files)}")
        return rc

    for n in nums:
        sub_branch = f"wp/{a.slug}/{n}"
        sub_wt = root / f"{a.slug}--wp{n}"
        if not (sub_wt / ".git").exists():
            print(f"ERROR: no sub worktree at {sub_wt}", file=sys.stderr)
            return 2
        if git(sub_wt, "status", "--porcelain").stdout.strip():
            print(f"REFUSED: sub worktree {sub_wt} is dirty; commit there first", file=sys.stderr)
            return 3
        if git(parent_wt, "status", "--porcelain").stdout.strip():
            print(f"REFUSED: parent worktree {parent_wt} is dirty", file=sys.stderr)
            return 3
        if a.update:
            r = git(sub_wt, "merge", "--no-edit", parent_branch, check=False)
            if r.returncode != 0:
                files = git(sub_wt, "diff", "--name-only", "--diff-filter=U").stdout.split()
                if not a.keep_conflicts:
                    git(sub_wt, "merge", "--abort", check=False)
                print(f"CONFLICT updating {sub_branch} from {parent_branch}: {' '.join(files)}")
                return 4
        if not git(parent_wt, "log", "--oneline", f"{parent_branch}..{sub_branch}").stdout.strip():
            print(f"REFUSED: {sub_branch} has no commits ahead of {parent_branch}", file=sys.stderr)
            return 3
        ok, files = conflict_files(parent_wt, parent_branch, sub_branch)
        if not ok and not a.keep_conflicts:
            print(f"CONFLICT predicted for {sub_branch}: {' '.join(files)}")
            return 4
        r = git(parent_wt, "merge", "--no-ff", "-m", f"merge {sub_branch}", sub_branch, check=False)
        if r.returncode != 0:
            files = git(parent_wt, "diff", "--name-only", "--diff-filter=U").stdout.split()
            if not a.keep_conflicts:
                git(parent_wt, "merge", "--abort", check=False)
            print(f"CONFLICT merging {sub_branch}: {' '.join(files)}" + (" (left in conflict state)" if a.keep_conflicts else " (aborted)"))
            return 4
        print(f"merged {sub_branch} into {parent_branch}")
    print("next: re-run the ULT/Build stage on the parent worktree")
    return 0


if __name__ == "__main__":
    sys.exit(main())
