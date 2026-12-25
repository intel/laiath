#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Check the <embargo>/ and <ko>/ path pointers of kernel_optimizer.

usage: python3 tools/check_embargo_refs.py [--ko-root DIR]

kernel_optimizer keeps internal-only files in a repository-root embargo/
mirror (README § Embargo). Text refers to them as `<embargo>/<path>`, and
embargoed files refer back to the public tree as `<ko>/<path>`. The mirror sits
at a different relative place in the two repositories that carry
kernel_optimizer:

  standalone repo:  the embargo/ directory inside the kernel_optimizer root
  LAIATH:           kernel_optimizer root = <repo>/skills/optimization/kernel_optimizer,
                    mirror = <repo>/embargo/skills/optimization/kernel_optimizer

The script works out the layout it runs in from the kernel_optimizer root
(default: the parent of this tools/ directory) and checks:

1. every `<embargo>/...` and `<ko>/...` pointer resolves. In a tree without
   embargo/ (an open-source export), `<embargo>/` pointers are listed as absent
   by design and do not fail the check;
2. every file that uses either form carries the standard path legend, except
   the files that define the convention;
3. no relative markdown link crosses the embargo/ boundary in either direction,
   because its `../` depth would be wrong in the other repository.

Exit 0 = clean, 1 = problems found, 2 = usage error.
"""
import argparse
import os
import re
import subprocess
import sys

LAIATH_SUFFIX = os.path.join("skills", "optimization", "kernel_optimizer")
LEGEND_MARK = "Path legend: `<embargo>/...`"
# Files that define the convention rather than use it.
DEFINERS = {"README.md", "embargo/README.md", "workflow/kernel_optimizer.workflow.js",
            "tools/check_embargo_refs.py"}
TEXT_EXT = {".md", ".py", ".sh", ".ps1", ".bat", ".js", ".json", ".yaml", ".yml", ".txt", ".template"}
POINTER = re.compile(r"<(embargo|ko)>/([A-Za-z0-9_.\-/]*)")
MD_LINK = re.compile(r"\]\(([^)#\s]+)(?:#[^)]*)?\)")


def embargo_dir_for(ko_root):
    ko_root = os.path.normpath(ko_root)
    if ko_root.endswith(os.sep + LAIATH_SUFFIX):
        repo = ko_root[: -len(LAIATH_SUFFIX) - 1]
        return os.path.join(repo, "embargo", LAIATH_SUFFIX), "LAIATH"
    return os.path.join(ko_root, "embargo"), "standalone"


def text_files(root, skip_dirs=()):
    """Tracked text files under root (git ls-files), or all of them without git."""
    try:
        out = subprocess.run(["git", "-C", root, "ls-files", "-z", "."], capture_output=True, check=True).stdout
        rels = [r for r in out.decode("utf-8").split("\0") if r]
    except (OSError, subprocess.CalledProcessError):
        rels = []
        for d, _, fs in os.walk(root):
            rels += [os.path.relpath(os.path.join(d, f), root) for f in fs]
    for rel in rels:
        rel = rel.replace(os.sep, "/")
        if any(rel == s or rel.startswith(s + "/") for s in skip_dirs):
            continue
        if os.path.splitext(rel)[1].lower() in TEXT_EXT and os.path.isfile(os.path.join(root, rel)):
            yield rel


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ko-root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    a = ap.parse_args(argv)
    ko = os.path.normpath(os.path.abspath(a.ko_root))
    if not os.path.isfile(os.path.join(ko, "workflow", "kernel_optimizer.workflow.js")):
        print(f"check_embargo_refs: {ko} is not a kernel_optimizer root", file=sys.stderr)
        return 2
    emb, layout = embargo_dir_for(ko)
    has_emb = os.path.isdir(emb)
    print(f"layout: {layout}; <ko> = {ko}; <embargo> = {emb} ({'present' if has_emb else 'absent'})")

    # (label, absolute path, path relative to its own tree, is-embargo-side)
    files = [(f"<ko>/{r}", os.path.join(ko, r), r, False) for r in text_files(ko, skip_dirs=("embargo",))]
    if has_emb:
        files += [(f"<embargo>/{r}", os.path.join(emb, r), r, True) for r in text_files(emb)]

    errors, absent, checked = [], 0, 0
    for label, path, rel, in_emb in files:
        try:
            text = open(path, encoding="utf-8").read()
        except (UnicodeDecodeError, OSError):
            continue
        uses = False
        for n, line in enumerate(text.split("\n"), 1):
            for kind, target in POINTER.findall(line):
                target = target.rstrip(".,;:")
                if target in ("", ".", "...") or re.fullmatch(r"[A-Z_]+", target):  # placeholder like <ko>/X
                    continue
                uses = True
                base = emb if kind == "embargo" else ko
                if kind == "embargo" and not has_emb:
                    absent += 1
                    continue
                checked += 1
                if not os.path.exists(os.path.join(base, target)):
                    errors.append(f"{label}:{n}: <{kind}>/{target} does not exist")
            if path.endswith(".md"):
                for link in MD_LINK.findall(line):
                    if re.match(r"^[a-z]+:", link) or link.startswith("/"):
                        continue
                    dest = os.path.normpath(os.path.join(os.path.dirname(path), link))
                    inside = dest == emb or dest.startswith(emb + os.sep)
                    if in_emb and not inside:
                        errors.append(f"{label}:{n}: link ({link}) leaves embargo/; write <ko>/<path> instead")
                    elif not in_emb and inside:
                        errors.append(f"{label}:{n}: link ({link}) enters embargo/; write <embargo>/<path> instead")
        if uses and (rel if not in_emb else "embargo/" + rel) not in DEFINERS and LEGEND_MARK not in text:
            errors.append(f"{label}: uses <embargo>/ or <ko>/ but has no path legend")

    print(f"pointers resolved: {checked}; <embargo>/ pointers absent by design: {absent}")
    for e in errors:
        print("ERROR", e)
    print("check_embargo_refs:", "FAIL" if errors else "OK")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
