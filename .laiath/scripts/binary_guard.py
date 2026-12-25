#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""In-repo binary guard: an executable outside embargo/ must not reach the open-source tree.

find_violations(repo_root, files) -> repo-relative paths (`/` separators, input order) of existing
files outside embargo/ whose first bytes are an executable magic or whose suffix is a binary suffix.
main(["--tree", DIR]) walks DIR, prints one `BINARY <path>` line per violation, exit 1 if any else 0.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

MAGICS = (b"MZ", b"\x7fELF", b"\xfe\xed\xfa\xce", b"\xfe\xed\xfa\xcf",
          b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe")
SUFFIXES = (".exe", ".dll", ".so", ".dylib", ".sys", ".pyd")


def _is_binary(path: Path) -> bool:
    if path.suffix.lower() in SUFFIXES:
        return True
    try:
        with open(path, "rb") as f:
            head = f.read(4)
    except OSError:
        return False
    return head.startswith(MAGICS)


def find_violations(repo_root: Path, files: list[str]) -> list[str]:
    out = []
    root = Path(repo_root)
    for rel in files:
        norm = rel.replace("\\", "/")
        if norm == "embargo" or norm.startswith("embargo/"):
            continue
        p = root / norm
        if p.is_file() and _is_binary(p):
            out.append(norm)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tree", required=True)
    a = ap.parse_args(argv)
    root = Path(a.tree)
    rels = []
    for dp, _dn, fn in os.walk(root):
        for n in sorted(fn):
            rels.append(Path(dp, n).relative_to(root).as_posix())
    bad = find_violations(root, sorted(rels))
    for b in bad:
        print(f"BINARY {b}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
