#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0
"""Index of commit SHAs cited by task evidence, and the old-to-new SHA map (D9).

  sha_index.py cited <task>
  sha_index.py branches <task>
  sha_index.py --is-cited <branch> [--task T]     exit 1 when the branch carries a cited SHA; fail-open 0
  sha_index.py map add <old> <new> [--task T] | map show [--task T] | map resolve <sha> [--task T]
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

HEX = re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{7,40}(?![0-9a-fA-F])")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def _git(*a, cwd=None):
    return subprocess.run(["git", *a], cwd=cwd or ROOT, capture_output=True, text=True, timeout=30)


def task_dir(task):
    if os.path.isdir(task):
        return task
    return os.path.join(ROOT, ".laiath", "tasks", task)


def _sources(task):
    td = task_dir(task)
    name = os.path.basename(os.path.normpath(td))
    files = [os.path.join(td, n) for n in ("check-verdicts.jsonl", "repo-ult-runs.jsonl", "subtasks.json", "sha-map.jsonl")]
    files += glob.glob(os.path.join(td, "validation*.jsonl")) + glob.glob(os.path.join(td, "validation*.json"))
    for f in glob.glob(os.path.join(ROOT, ".laiath", ".option-pipeline", "**", "*"), recursive=True):
        if os.path.isfile(f) and f not in files:
            files.append(f)
    out = []
    for f in files:
        if not os.path.isfile(f):
            continue
        try:
            text = open(f, encoding="utf-8", errors="replace").read()
        except OSError:
            continue
        if ".option-pipeline" in f and name not in text:
            continue
        out.append((f, text))
    return out


def cited(task, notes=None):
    found = {}
    for f, text in _sources(task):
        for tok in set(HEX.findall(text)):
            r = _git("rev-parse", "--verify", "--quiet", tok + "^{commit}")
            full = r.stdout.strip()
            if r.returncode == 0 and full:
                found.setdefault(full, os.path.relpath(f, ROOT))
            elif notes is not None:
                notes.append(f"unresolvable {tok} in {os.path.relpath(f, ROOT)}")
    return found


def _branches():
    r = _git("for-each-ref", "--format=%(refname:short)", "refs/heads", "refs/remotes")
    return [b for b in r.stdout.split() if not b.endswith("/HEAD")]


def _carries(branch, shas):
    for s in shas:
        if _git("merge-base", "--is-ancestor", s, branch).returncode == 0:
            return s
    return None


def map_path(task):
    return os.path.join(task_dir(task), "sha-map.jsonl")


def map_rows(task):
    p = map_path(task)
    rows = []
    if os.path.isfile(p):
        for line in open(p, encoding="utf-8"):
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
    return rows


def resolve(task, sha, rows=None):
    rows = map_rows(task) if rows is None else rows
    seen = set()
    while sha not in seen:
        seen.add(sha)
        nxt = next((r["new"] for r in reversed(rows) if r.get("old") and (sha.startswith(r["old"]) or r["old"].startswith(sha))), None)
        if not nxt:
            break
        sha = nxt
    return sha


def _current_task():
    try:
        p = os.path.join(ROOT, ".laiath", ".current-task")
        return open(p, encoding="utf-8").read().strip().rstrip("/").split("/")[-1]
    except OSError:
        return ""


def main(argv=None):
    ap = argparse.ArgumentParser(prog="sha_index.py")
    ap.add_argument("--is-cited", metavar="BRANCH")
    ap.add_argument("--task")
    ap.add_argument("cmd", nargs="?")
    ap.add_argument("args", nargs="*")
    a = ap.parse_args(argv)
    if a.is_cited:
        try:
            task = a.task or _current_task()
            if not task:
                return 0
            return 1 if _carries(a.is_cited, list(cited(task))) else 0
        except Exception:
            return 0
    if a.cmd == "cited" and a.args:
        notes = []
        for full, src in sorted(cited(a.args[0], notes).items()):
            print(f"{full} {src}")
        for n in notes:
            print("note: " + n, file=sys.stderr)
        return 0
    if a.cmd == "branches" and a.args:
        shas = list(cited(a.args[0]))
        for b in _branches():
            hit = _carries(b, shas)
            print(f"{b} {'cited ' + hit if hit else 'free'}")
        return 0
    if a.cmd == "map" and a.args:
        sub, rest = a.args[0], a.args[1:]
        task = a.task or _current_task()
        if sub == "add" and len(rest) == 2:
            with open(map_path(task), "a", encoding="utf-8") as f:
                f.write(json.dumps({"old": rest[0], "new": rest[1], "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
            return 0
        if sub == "show":
            for r in map_rows(task):
                print(f"{r.get('old')} -> {r.get('new')} {r.get('ts', '')}")
            return 0
        if sub == "resolve" and len(rest) == 1:
            print(resolve(task, rest[0]))
            return 0
    ap.print_usage(sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
