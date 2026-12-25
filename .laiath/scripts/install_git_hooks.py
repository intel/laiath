#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Install, check or remove the repository git hooks (tools/githooks) for this checkout.

    install_git_hooks.py [install]   set core.hooksPath=tools/githooks (idempotent)
    install_git_hooks.py --check     exit 0 when installed, 1 when not
    install_git_hooks.py --uninstall unset core.hooksPath when it points at tools/githooks

Run by the user once per clone; no session-start hook, script or agent runs it. It changes only the local git
config of this checkout, needs no sudo and installs nothing else. `--root DIR` selects another checkout.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

HOOKS_DIR = "tools/githooks"


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=False)


def current(root: Path) -> str:
    r = _git(root, "config", "--local", "--get", "core.hooksPath")
    return r.stdout.strip() if r.returncode == 0 else ""


def is_installed(root: Path) -> bool:
    return current(root).rstrip("/") == HOOKS_DIR


def install(root: Path) -> int:
    hooks = root / HOOKS_DIR
    if not (hooks / "pre-commit").is_file():
        print(f"install_git_hooks: {hooks / 'pre-commit'} not found", file=sys.stderr)
        return 2
    cur = current(root)
    if cur and cur.rstrip("/") != HOOKS_DIR:
        print(f"install_git_hooks: core.hooksPath is already {cur!r}; not overwritten. "
              f"Unset it or call this hook from there.", file=sys.stderr)
        return 1
    (hooks / "pre-commit").chmod((hooks / "pre-commit").stat().st_mode | 0o111)
    if cur:
        print(f"install_git_hooks: already installed (core.hooksPath={HOOKS_DIR})")
        return 0
    r = _git(root, "config", "--local", "core.hooksPath", HOOKS_DIR)
    if r.returncode != 0:
        print(f"install_git_hooks: git config failed: {r.stderr.strip()}", file=sys.stderr)
        return 2
    print(f"install_git_hooks: installed (core.hooksPath={HOOKS_DIR}); undo with --uninstall")
    return 0


def uninstall(root: Path) -> int:
    cur = current(root)
    if not cur:
        print("install_git_hooks: not installed")
        return 0
    if cur.rstrip("/") != HOOKS_DIR:
        print(f"install_git_hooks: core.hooksPath is {cur!r}, not ours; left unchanged", file=sys.stderr)
        return 1
    r = _git(root, "config", "--local", "--unset", "core.hooksPath")
    if r.returncode != 0:
        print(f"install_git_hooks: git config failed: {r.stderr.strip()}", file=sys.stderr)
        return 2
    print("install_git_hooks: uninstalled")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("action", nargs="?", choices=("install",))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--uninstall", action="store_true")
    ap.add_argument("--root", default=None)
    a = ap.parse_args(argv)
    if sum([bool(a.action), a.check, a.uninstall]) > 1:
        ap.error("give one of: install, --check, --uninstall")
    if a.root:
        root = Path(a.root).resolve()
    else:
        r = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, text=True, check=False)
        root = Path(r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else ".").resolve()
    if a.check:
        ok = is_installed(root)
        print(f"install_git_hooks: {'installed' if ok else 'not installed'} (core.hooksPath={current(root) or '-'})")
        return 0 if ok else 1
    return uninstall(root) if a.uninstall else install(root)


if __name__ == "__main__":
    sys.exit(main())
