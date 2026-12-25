#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Copy one run's files to a folder you name, so the run can be read after the live files are cleaned or overwritten.

What it copies (always a copy: no source file or folder is moved, changed or deleted):

  <root>/.laiath/tasks/<task>/      the task folder
  <root>/.laiath/.option-pipeline/  option pipeline events, ledger, gate state, records
  <root>/.laiath/.claim-ledger/     claim ledger
  <root>/.laiath/telemetry/         telemetry files (events.ndjson and other telemetry files)

into the same relative paths under DEST, the layout `option_pipeline_audit.py --run DEST` reads
(`DEST/.laiath/.option-pipeline`). Claude Code transcripts are not copied: put them in `DEST/transcripts/` yourself.
The byte size of every source is printed first, before anything is copied. A source that does not exist is
reported and skipped. DEST must not exist or must be an empty folder, and must not lie inside a source.

Usage (stdlib only):
    python3 .laiath/scripts/archive_run.py --task TASK_NAME --dest DEST [--root REPO_ROOT] [--scan]
    python3 .laiath/scripts/archive_run.py --dest FOLDER --scan

TASK_NAME is the folder name under `.laiath/tasks/` (no path separators). REPO_ROOT defaults to the current directory.

--scan checks every file under DEST (after the copy, or an existing FOLDER when --task is not given, for example
an archive a collector outside this repo built, transcripts included) for credential-looking literals with the
patterns of `.claude/hooks/secret-literal-gate.py`. It prints `secret-scan: <path>:<line>: <kind>` per finding,
never the value, and exits 6 when any is found. A scan is a pattern check, not a proof: transcripts and
`history.jsonl` hold the user's own prompts, so review them before sharing whatever the scan says.

Exit codes:
  0  the archive was written (sources that were missing are listed as skipped); with --scan, no finding
  2  usage error (bad or missing option, task name with a path separator, --scan folder missing)
  3  destination refused (it exists and is not empty, or lies inside a source); nothing was copied
  4  nothing to copy (every source is missing); nothing was written
  5  a copy failed part way (the destination holds the part that was copied; the sources are unchanged)
  6  --scan found a credential-looking literal (the archive, if any, is written; review and redact it before sharing)
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys

EPILOG = __doc__.split("Exit codes:", 1)[1]


def _sources(task: str) -> list[str]:
    return [f".laiath/tasks/{task}", ".laiath/.option-pipeline", ".laiath/.claim-ledger", ".laiath/telemetry"]


def _size(path: str) -> int:
    """Bytes of a file or of every file under a folder (links are counted as links, never followed)."""
    if os.path.isfile(path) or os.path.islink(path):
        return os.lstat(path).st_size
    total = 0
    for base, _dirs, names in os.walk(path):
        for n in names:
            try:
                total += os.lstat(os.path.join(base, n)).st_size
            except OSError:
                pass
    return total


def _inside(child: str, parent: str) -> bool:
    child, parent = os.path.realpath(child), os.path.realpath(parent)
    return child == parent or child.startswith(parent + os.sep)


GATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".claude", "hooks",
                    "secret-literal-gate.py")


def _scanner():
    """`findings(text)` of the secret-literal gate (the single owner of the patterns)."""
    spec = importlib.util.spec_from_file_location("secret_literal_gate", GATE)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except SystemExit:  # the gate exits on a helper import failure; a scan must not pass silently
        raise RuntimeError(f"cannot load the secret patterns from {GATE}") from None
    return mod.findings


def text_files(folder: str):
    """Yield `(rel, path, data)` for every regular file under `folder` in sorted order; links are not
    followed, unreadable files and binary files (a NUL byte in the first 8 KiB) are skipped. Also used by
    the export redaction (<embargo>/tools/open_source_export/internal_refs.py, internal only)."""
    for base, dirs, names in os.walk(folder):
        dirs.sort()
        for n in sorted(names):
            p = os.path.join(base, n)
            if os.path.islink(p) or not os.path.isfile(p):
                continue
            try:
                with open(p, "rb") as f:
                    data = f.read()
            except OSError:
                continue
            if b"\0" in data[:8192]:
                continue
            yield os.path.relpath(p, folder).replace(os.sep, "/"), p, data


def scan(folder: str, skip=frozenset()) -> int:
    """Print one `secret-scan:` line per finding under `folder` (links are not followed, binary files are
    skipped) and a count line; return the number of findings. Never prints a matched value. `skip` holds
    repo-relative paths whose findings are known test fixtures (the open-source export passes them)."""
    findings = _scanner()
    total = 0
    for rel, _p, data in text_files(folder):
        if rel in skip:
            continue
        for line, kind in findings(data.decode("utf-8", errors="replace")):
            print(f"secret-scan: {rel}:{line}: {kind}")
            total += 1
    print(f"secret-scan: {total} finding(s)")
    return total


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="archive_run.py",
        description="Copy a run's task folder, option-pipeline state, claim ledger and telemetry to DEST. Never moves or deletes a source.",
        epilog="Exit codes:" + EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--task", help="folder name under .laiath/tasks/ (required unless --scan checks an existing folder)")
    ap.add_argument("--dest", required=True, help="folder to write the copy to (must not exist or be empty)")
    ap.add_argument("--root", default=".", help="repository root that holds .laiath/ (default: current directory)")
    ap.add_argument("--scan", action="store_true",
                    help="scan DEST for credential-looking literals (paths and lines only); exit 6 on a finding")
    args = ap.parse_args(argv)

    if args.task is None:
        if not args.scan:
            print("archive_run: --task is required (or give --scan to check an existing folder)", file=sys.stderr)
            return 2
        if not os.path.isdir(args.dest):
            print(f"archive_run: --scan folder {args.dest} does not exist", file=sys.stderr)
            return 2
        return _scan_rc(args.dest)

    rc = _archive(args)
    if rc == 0 and args.scan:
        return _scan_rc(os.path.abspath(args.dest))
    return rc


def _scan_rc(folder: str) -> int:
    if scan(folder):
        print("archive_run: --scan found credential-looking text (paths and lines above); review and redact it "
              "before sharing", file=sys.stderr)
        return 6
    return 0


def _archive(args) -> int:
    task = args.task
    if not task or task in (".", "..") or "/" in task or "\\" in task or os.sep in task:
        print("archive_run: --task must be a folder name under .laiath/tasks/, without a path separator", file=sys.stderr)
        return 2

    root = os.path.abspath(args.root)
    dest = os.path.abspath(args.dest)
    rels = _sources(task)
    present = [r for r in rels if os.path.exists(os.path.join(root, r))]

    for r in rels:
        p = os.path.join(root, r)
        if r in present:
            print(f"source {r}: {_size(p)} bytes")
        else:
            print(f"source {r}: missing (skipped)")

    if not present:
        print("archive_run: nothing to copy; every source is missing", file=sys.stderr)
        return 4

    if os.path.exists(dest) and (not os.path.isdir(dest) or os.listdir(dest)):
        print(f"archive_run: destination {args.dest} exists and is not empty; nothing was copied", file=sys.stderr)
        return 3
    for r in present:
        if _inside(dest, os.path.join(root, r)):
            print(f"archive_run: destination {args.dest} lies inside the source {r}; nothing was copied", file=sys.stderr)
            return 3

    try:
        for r in present:
            src, dst = os.path.join(root, r), os.path.join(dest, r)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.islink(src):
                os.symlink(os.readlink(src), dst)  # a source that is itself a link is copied as a link, never followed
            elif os.path.isdir(src):
                shutil.copytree(src, dst, symlinks=True, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst, follow_symlinks=False)
            print(f"copied {r} to {os.path.join(args.dest, r)}")
    except OSError as e:
        print(f"archive_run: copy failed: {e}", file=sys.stderr)
        return 5
    return 0


if __name__ == "__main__":
    sys.exit(main())
