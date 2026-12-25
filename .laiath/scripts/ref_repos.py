#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Reference-repo registry sync (plan.md D4): immutable shallow per-sha snapshots.

Layout: <cache>/<id>/<sha>/ (depth-1 clone, never mutated) and <cache>/<id>/CURRENT
(text file holding the sha, replaced atomically). `sync` never blocks the caller on a
repo failure: it records stale/missing in the lock JSON and exits 0.

  ref_repos.py sync   [--registry R] [--cache D] [--lock L] [--pin P] [--timeout S] [--keep-hours H]
  ref_repos.py status [--registry R] [--cache D] [--lock L] [--pin P] --json
  ref_repos.py init   [--registry R] [--links-file F] [LINK ...]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_REGISTRY = ".laiath/reference-repos.json"
LOCK_SCHEMA = "laiath.reference-repos-lock/v1"
REGISTRY_SCHEMA = "laiath.reference-repos/v1"
ID_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")
MISSING_REGISTRY_HINT = (
    "ref_repos: no reference-repos registry found. Name the repos you want referenced, "
    "following .laiath/reference-repos.example.json, and generate it with:\n"
    "  python .laiath/scripts/ref_repos.py init <link> [<link> ...]\n"
    "A link is <repo-url> (default branch) or <repo-url>/tree/<branch>. "
    "With no links, init writes an empty registry.")


def default_cache():
    env = os.environ.get("LAIATH_REF_REPOS_DIR")
    if env:
        return env
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        import laiath_tmp
    finally:
        sys.path.pop(0)
    legacy = Path(os.path.expanduser("~")) / ".cache" / "laiath" / "refs"
    return str(laiath_tmp.cache_dir("refs", legacy=legacy))


def git(args, cwd=None, timeout=300):
    return subprocess.run(["git", "-c", "safe.directory=*"] + list(args), cwd=cwd,
                          capture_output=True, text=True, timeout=timeout)


def _rm_ro(func, path, _exc):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def rmtree(path):
    shutil.rmtree(path, onerror=_rm_ro)


def load_registry(path):
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    ids = [r["id"] for r in data["repos"]]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate repo ids in registry")
    return [r for r in data["repos"] if r.get("enabled", True)]


class FileLock:
    """Exclusive cross-process lock on a file (fcntl / msvcrt)."""

    def __init__(self, path):
        self.path = path
        self.fh = None

    def __enter__(self):
        self.fh = open(self.path, "a+b")
        if os.name == "nt":
            import msvcrt
            self.fh.seek(0)
            while True:
                try:
                    msvcrt.locking(self.fh.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.1)
        else:
            import fcntl
            fcntl.flock(self.fh.fileno(), fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        if os.name == "nt":
            import msvcrt
            try:
                self.fh.seek(0)
                msvcrt.locking(self.fh.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
        self.fh.close()


def head_sha(d):
    try:
        p = git(["rev-parse", "HEAD"], cwd=d, timeout=60)
    except (OSError, subprocess.SubprocessError):
        return None
    return p.stdout.strip() if p.returncode == 0 else None


def read_current(rdir):
    try:
        with open(os.path.join(rdir, "CURRENT"), encoding="utf-8") as f:
            sha = f.read().strip()
    except OSError:
        return None
    return sha if sha and os.path.isdir(os.path.join(rdir, sha)) else None


def write_current(rdir, sha):
    tmp = os.path.join(rdir, "CURRENT.tmp.%d" % os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(sha + "\n")
    os.replace(tmp, os.path.join(rdir, "CURRENT"))


def atomic_json(path, data):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    tmp = "%s.tmp.%d" % (path, os.getpid())
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def is_sha(name):
    return len(name) == 40 and all(c in "0123456789abcdef" for c in name)


def recover(rdir):
    """Step 1: drop leftover .incoming-* dirs and snapshots whose HEAD != their name."""
    for name in os.listdir(rdir):
        p = os.path.join(rdir, name)
        if not os.path.isdir(p):
            continue
        if name.startswith(".incoming-"):
            rmtree(p)
        elif is_sha(name) and head_sha(p) != name:
            rmtree(p)


def origin_ok(rdir, url, branch):
    """C-ORIGIN: the cache holds this entry's snapshots (ORIGIN.json absent = legacy cache)."""
    try:
        with open(os.path.join(rdir, "ORIGIN.json"), encoding="utf-8") as f:
            o = json.load(f)
    except OSError:
        return True, None
    except ValueError:
        o = {}
    if o.get("url") == url and o.get("branch") == branch:
        return True, None
    return False, "cache holds another origin: %s (branch %s)" % (o.get("url"), o.get("branch"))


def sync_repo(repo, cache, timeout, keep_hours):
    rid, url, branch = repo["id"], repo["url"], repo.get("branch")
    rdir = os.path.join(cache, rid)
    os.makedirs(rdir, exist_ok=True)
    t0 = time.time()
    err = None
    sha = None
    try:
        recover(rdir)
        p = git(["ls-remote", url, "refs/heads/" + branch if branch else "HEAD"], timeout=timeout)
        if p.returncode != 0 or not p.stdout.strip():
            raise RuntimeError("ls-remote failed: " + (p.stderr.strip() or "no such branch"))
        sha = p.stdout.split()[0]
        if not os.path.isdir(os.path.join(rdir, sha)):
            inc = os.path.join(rdir, ".incoming-%d" % os.getpid())
            if os.path.isdir(inc):
                rmtree(inc)
            try:
                p = git(["clone", "--depth", "1", "--single-branch"]
                        + (["--branch", branch] if branch else []) + [url, inc],
                        timeout=timeout)
                if p.returncode != 0:
                    raise RuntimeError("clone failed: " + p.stderr.strip())
                got = head_sha(inc)
                if got is None:
                    raise RuntimeError("clone has no HEAD")
                # remote may have moved between ls-remote and clone: name by what we got
                sha = got
                dest = os.path.join(rdir, sha)
                if not os.path.isdir(dest):
                    os.rename(inc, dest)
            finally:
                if os.path.isdir(inc):
                    rmtree(inc)
        write_current(rdir, sha)
        atomic_json(os.path.join(rdir, "ORIGIN.json"), {"url": url, "branch": branch})
        # Step 5: prune snapshots that are not CURRENT and older than keep_hours.
        cutoff = time.time() - keep_hours * 3600
        for name in os.listdir(rdir):
            p = os.path.join(rdir, name)
            if is_sha(name) and name != sha and os.path.isdir(p) and os.path.getmtime(p) < cutoff:
                rmtree(p)
        status = "fresh"
    except Exception as e:  # never block the caller
        err = str(e)[:500]
        ok, why = origin_ok(rdir, url, branch)
        if ok:
            sha = read_current(rdir)
        else:
            sha, err = None, "%s; %s" % (err, why)
        status = "stale" if sha else "missing"
    return {"id": rid, "url": url, "branch": branch, "sha": sha,
            "path": "%s/%s" % (rid, sha) if sha else None,
            "status": status, "error": err, "duration_s": round(time.time() - t0, 2)}


def parse_link(text):
    """Return (id, url, branch-or-None) or raise ValueError(reason)."""
    if "://" not in text:
        raise ValueError("link needs a scheme (://)")
    url, branch = text, None
    if "/tree/" in text:
        url, branch = text.split("/tree/", 1)
        branch = branch.rstrip("/")
        if not branch:
            raise ValueError("empty branch after /tree/")
    url = url.rstrip("/")
    rid = url.rsplit("/", 1)[-1]
    if rid.endswith(".git"):
        rid = rid[:-4]
    if not ID_RE.match(rid):
        raise ValueError("bad repo id %r" % rid)
    return rid, url, branch


def cmd_init(a):
    lines = []
    if a.links_file:
        with open(a.links_file, encoding="utf-8") as f:
            lines.extend(f.read().split("\n"))
    lines.extend(a.links)
    repos, seen = [], set()
    for n, raw in enumerate(lines, 1):
        text = raw.replace("\r", "").strip()
        if not text or text.startswith("#"):
            continue
        try:
            rid, url, branch = parse_link(text)
            if rid in seen:
                raise ValueError("duplicate id")
        except ValueError as e:
            print("ref_repos init: line %d: %s: %s" % (n, e, text), file=sys.stderr)
            return 2
        seen.add(rid)
        ent = {"id": rid, "url": url, "focus": [], "enabled": True}
        if branch:
            ent["branch"] = branch
        repos.append(ent)
    atomic_json(a.registry, {"schema": REGISTRY_SCHEMA, "repos": repos})
    return 0


def missing_registry(a, with_lock):
    print(MISSING_REGISTRY_HINT, file=sys.stderr)
    out = {"schema": LOCK_SCHEMA, "repos": [], "registry": "missing"}
    if with_lock:
        out["synced_at"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        if a.lock:
            atomic_json(a.lock, out)
    print(json.dumps(out))
    return 0


def write_pin(a):
    """C-PIN writer: copy the registry's repos list (unfiltered) to --pin."""
    if not a.pin:
        return
    with open(a.registry, encoding="utf-8") as f:
        raw = json.load(f)
    atomic_json(a.pin, {"schema": REGISTRY_SCHEMA, "repos": raw["repos"]})


def cmd_sync(a):
    if not os.path.isfile(a.registry):
        return missing_registry(a, True)
    repos = load_registry(a.registry)
    write_pin(a)
    os.makedirs(a.cache, exist_ok=True)
    out = []
    with FileLock(os.path.join(a.cache, ".lock")):
        for r in repos:
            out.append(sync_repo(r, a.cache, a.timeout, a.keep_hours))
    lock = {"schema": LOCK_SCHEMA,
            "synced_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "repos": out}
    if a.lock:
        atomic_json(a.lock, lock)
    print(json.dumps(lock))
    return 0


def cmd_status(a):
    if not os.path.isfile(a.registry):
        return missing_registry(a, False)
    repos = load_registry(a.registry)
    write_pin(a)
    prior = {}
    if a.lock and os.path.isfile(a.lock):
        try:
            with open(a.lock, encoding="utf-8") as f:
                prior = {r["id"]: r for r in json.load(f).get("repos", [])}
        except (OSError, ValueError, KeyError):
            prior = {}
    out = []
    for r in repos:
        rdir = os.path.join(a.cache, r["id"])
        sha = read_current(rdir) if origin_ok(rdir, r["url"], r.get("branch"))[0] else None
        status = "missing"
        if sha:
            status = "stale" if prior.get(r["id"], {}).get("status") == "stale" else "fresh"
        out.append({"id": r["id"], "url": r["url"], "branch": r.get("branch"), "sha": sha,
                    "path": "%s/%s" % (r["id"], sha) if sha else None,
                    # absolute snapshot directory: `path` is relative to the cache root, which is not printed
                    "abs_path": os.path.realpath(os.path.join(a.cache, r["id"], sha)) if sha else None,
                    "status": status})
    print(json.dumps({"schema": LOCK_SCHEMA, "repos": out}))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sync", "status"):
        s = sub.add_parser(name)
        s.add_argument("--registry", default=DEFAULT_REGISTRY)
        s.add_argument("--cache", default=default_cache())
        s.add_argument("--lock", default=os.environ.get("LAIATH_REF_REPOS_LOCK"))
        s.add_argument("--pin", help="copy the registry's repos to this task-local file")
        if name == "sync":
            s.add_argument("--timeout", type=int, default=300)
            s.add_argument("--keep-hours", type=float, default=48)
        else:
            s.add_argument("--json", action="store_true")
    s = sub.add_parser("init")
    s.add_argument("--registry", default=DEFAULT_REGISTRY)
    s.add_argument("--links-file")
    s.add_argument("links", nargs="*")
    a = ap.parse_args(argv)
    return {"sync": cmd_sync, "status": cmd_status, "init": cmd_init}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
