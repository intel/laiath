#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for ref_repos.py using local file:// upstream repos. Prints `ref_repos <row> ok`."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).parent
SCRIPT = (HERE / ".." / "ref_repos.py").resolve()
EXAMPLE = (HERE / ".." / ".." / "reference-repos.example.json").resolve()
PY = os.environ.get("PYTHON", sys.executable)
SHA = "0123456789abcdef" * 2 + "01234567"


def expect(cond, msg):
    if not cond:
        print("FAIL: %s" % msg, file=sys.stderr)
        sys.exit(1)


def git(*a, cwd):
    p = subprocess.run(["git", "-c", "safe.directory=*", *a], cwd=str(cwd),
                       capture_output=True, text=True)
    expect(p.returncode == 0, "git %s: %s" % (a, p.stderr))
    return p.stdout.strip()


def make_upstream(root, name, branch="main"):
    d = root / ("up-" + name)
    d.mkdir()
    git("init", "-q", "-b", branch, cwd=d)
    git("config", "user.email", "t@t", cwd=d)
    git("config", "user.name", "t", cwd=d)
    return d


def commit(d, n):
    (d / "f.txt").write_text("v%d\n" % n)
    git("add", "-A", cwd=d)
    git("commit", "-q", "-m", "c%d" % n, cwd=d)
    return git("rev-parse", "HEAD", cwd=d)


def registry(root, name, repos):
    p = root / name
    p.write_text(json.dumps({"schema": "laiath.reference-repos/v1", "repos": [
        {"id": i, "url": u, "branch": "main", "focus": [], "enabled": True} for i, u in repos]}))
    return p


def sync(reg, cache, lock, *extra, wait=True):
    cmd = [PY, str(SCRIPT), "sync", "--registry", str(reg), "--cache", str(cache),
           "--lock", str(lock), *extra]
    if not wait:
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return subprocess.run(cmd, capture_output=True, text=True)


def jl(p):
    return json.loads(Path(p).read_text())


def count(d):
    return int(git("rev-list", "--count", "HEAD", cwd=d))


def rm_ro(func, path, _e):
    os.chmod(path, stat.S_IWRITE)
    func(path)


def row(name):
    print("ref_repos %s ok" % name, flush=True)


def main():
    root = Path(tempfile.mkdtemp(prefix="refrepos-")).resolve()
    try:
        up = make_upstream(root, "a")
        sha1 = commit(up, 1)
        commit(up, 2)
        sha2 = git("rev-parse", "HEAD", cwd=up)
        # make history > 1 commit so depth-1 is meaningful
        expect(int(git("rev-list", "--count", "HEAD", cwd=up)) == 2, "upstream history")
        url = up.as_uri()
        reg = registry(root, "reg.json", [("alpha", url)])
        cache, lock1 = root / "cache", root / "lock1.json"

        r = sync(reg, cache, lock1)
        expect(r.returncode == 0, "sync1 rc: %s" % r.stderr)
        e = jl(lock1)["repos"][0]
        expect(e["status"] == "fresh" and e["sha"] == sha2, "sync1 lock %s" % e)
        snap = cache / "alpha" / sha2
        expect(snap.is_dir() and count(snap) == 1, "snapshot depth 1")
        expect((cache / "alpha" / "CURRENT").read_text().strip() == sha2, "CURRENT")
        row("clone-depth1")

        # reader-consistent setup: remember lock1 path content
        p1 = cache / e["path"]
        before = (p1 / "f.txt").read_text()

        sha3 = commit(up, 3)
        lock2 = root / "lock2.json"
        r = sync(reg, cache, lock2, "--keep-hours", "48")
        expect(r.returncode == 0, "sync2 rc")
        e2 = jl(lock2)["repos"][0]
        expect(e2["sha"] == sha3 and e2["status"] == "fresh", "sync2 sha %s" % e2)
        expect(count(cache / "alpha" / sha3) == 1, "new snapshot depth 1")
        expect((cache / "alpha" / "CURRENT").read_text().strip() == sha3, "CURRENT moved")
        row("sync-latest")

        expect(p1.is_dir() and (p1 / "f.txt").read_text() == before
               and git("rev-parse", "HEAD", cwd=p1) == e["sha"], "old snapshot changed")
        row("reader-consistent")

        lock = jl(lock2)
        expect(lock["schema"] == "laiath.reference-repos-lock/v1" and lock["synced_at"], "schema")
        for k in ("id", "url", "branch", "sha", "path", "status", "error", "duration_s"):
            expect(k in e2, "lock key " + k)
        expect(e2["path"] == "alpha/" + sha3, "lock path")
        row("lock-schema")

        # failure -> stale
        gone = root / "up-a-gone"
        up.rename(gone)
        lock3 = root / "lock3.json"
        r = sync(reg, cache, lock3)
        gone.rename(up)
        expect(r.returncode == 0, "fail rc must be 0")
        e3 = jl(lock3)["repos"][0]
        expect(e3["status"] == "stale" and e3["sha"] == sha3 and e3["path"] == "alpha/" + sha3
               and e3["error"], "stale entry %s" % e3)
        expect((cache / "alpha" / "CURRENT").read_text().strip() == sha3, "CURRENT unchanged")
        row("sync-fail-stale")

        bad = registry(root, "bad.json", [("alpha", (root / "nope").as_uri())])
        cache2, lock4 = root / "cache2", root / "lock4.json"
        r = sync(bad, cache2, lock4)
        expect(r.returncode == 0, "missing rc")
        e4 = jl(lock4)["repos"][0]
        expect(e4["status"] == "missing" and e4["sha"] is None, "missing entry %s" % e4)
        row("missing")

        # half-clone recovery
        inc = cache / "alpha" / ".incoming-99999"
        inc.mkdir()
        (inc / "junk").write_text("x")
        broken = cache / "alpha" / SHA
        broken.mkdir()
        (broken / "junk").write_text("x")
        r = sync(reg, cache, root / "lock5.json")
        expect(r.returncode == 0, "recovery rc")
        expect(not inc.exists() and not broken.exists(), "leftovers removed")
        e5 = jl(root / "lock5.json")["repos"][0]
        expect(e5["status"] == "fresh" and git("rev-parse", "HEAD", cwd=cache / e5["path"]) == sha3,
               "fresh after recovery")
        # a snapshot corrupted under the CURRENT name is re-cloned
        shutil.rmtree(str(cache / "alpha" / sha3 / ".git"), onerror=rm_ro)
        r = sync(reg, cache, root / "lock6.json")
        e6 = jl(root / "lock6.json")["repos"][0]
        expect(e6["status"] == "fresh" and count(cache / e6["path"]) == 1, "reclone corrupted")
        row("half-clone-recovery")

        # concurrent sync
        sha4 = commit(up, 4)
        pa = sync(reg, cache, root / "lockA.json", wait=False)
        pb = sync(reg, cache, root / "lockB.json", wait=False)
        for pr in (pa, pb):
            pr.communicate(timeout=120)
            expect(pr.returncode == 0, "concurrent rc")
        for n in ("lockA.json", "lockB.json"):
            ee = jl(root / n)["repos"][0]
            expect(ee["status"] == "fresh" and ee["sha"] == sha4, "concurrent lock " + n)
        snaps = [x for x in os.listdir(str(cache / "alpha")) if len(x) == 40]
        expect(snaps.count(sha4) == 1 and not [x for x in os.listdir(str(cache / "alpha"))
                                              if x.startswith(".incoming-")], "one snapshot per sha")
        row("concurrent-sync")

        # prune
        old = cache / "alpha" / sha1
        if not old.exists():
            old = cache / "alpha" / sha2
        expect(old.exists(), "old snapshot present for prune test")
        recent = cache / "alpha" / sha3
        expect(recent.exists(), "recent snapshot present")
        long_ago = time.time() - 10 * 3600
        os.utime(str(old), (long_ago, long_ago))
        r = sync(reg, cache, root / "lock7.json", "--keep-hours", "1")
        expect(r.returncode == 0, "prune rc")
        expect(not old.exists(), "old pruned")
        expect(recent.exists(), "recent kept")
        expect((cache / "alpha" / sha4).exists(), "CURRENT kept")
        row("prune-keeps-recent")

        # third repo by data only
        up2 = make_upstream(root, "b")
        shb = commit(up2, 1)
        up3 = make_upstream(root, "c")
        shc = commit(up3, 1)
        reg3 = registry(root, "reg3.json", [("alpha", url), ("beta", up2.as_uri()),
                                            ("gamma", up3.as_uri())])
        lock8 = root / "lock8.json"
        r = sync(reg3, root / "cache3", lock8)
        expect(r.returncode == 0, "third rc")
        got = {x["id"]: x for x in jl(lock8)["repos"]}
        expect(set(got) == {"alpha", "beta", "gamma"} and got["gamma"]["sha"] == shc
               and got["beta"]["sha"] == shb and got["gamma"]["status"] == "fresh", "three repos")
        rs = subprocess.run([PY, str(SCRIPT), "status", "--registry", str(reg3), "--cache",
                             str(root / "cache3"), "--lock", str(lock8), "--json"],
                            capture_output=True, text=True)
        expect(rs.returncode == 0 and len(json.loads(rs.stdout)["repos"]) == 3, "status json")
        row("third-repo-data-only")

        def init(reg_path, *args):
            return subprocess.run([PY, str(SCRIPT), "init", "--registry", str(reg_path), *args],
                                  capture_output=True, text=True)

        links = root / "links.txt"
        links.write_bytes(b"# comment\r\n\r\nfile:///srv/git/alpha\r\n"
                          b"  https://example.com/o/beta.git/tree/feat/x/y  \r\n"
                          b"https://example.com/o/gamma.v2\r\n")
        ireg = root / "init1.json"
        r = init(ireg, "--links-file", str(links), "https://example.org/o/delta/tree/dev/")
        expect(r.returncode == 0, "init rc: %s" % r.stderr)
        d = jl(ireg)
        expect(d["schema"] == "laiath.reference-repos/v1"
               and [x["id"] for x in d["repos"]] == ["alpha", "beta", "gamma.v2", "delta"], "init ids %s" % d)
        expect("branch" not in d["repos"][0] and d["repos"][1]["branch"] == "feat/x/y"
               and d["repos"][1]["url"] == "https://example.com/o/beta.git"
               and d["repos"][3]["branch"] == "dev", "init branches %s" % d)
        expect(all(x["focus"] == [] and x["enabled"] is True for x in d["repos"]), "init focus/enabled")
        row("init-links")

        empty_f, comment_f = root / "empty.txt", root / "comment.txt"
        empty_f.write_text("")
        comment_f.write_text("# nothing\n\n")
        for i, args in enumerate([(), ("--links-file", str(empty_f)), ("--links-file", str(comment_f))]):
            ep = root / ("e%d.json" % i)
            r = init(ep, *args)
            expect(r.returncode == 0 and jl(ep) == {"schema": "laiath.reference-repos/v1", "repos": []},
                   "init empty %s %s" % (args, r.stderr))
        row("init-empty")

        pre = root / "pre.json"
        pre.write_bytes(b'{"keep": 1}')
        for bad_args in (["nourl"], ["https://example.com/o/a", "https://example.org/x/a"],
                         ["https://example.com/o/a", "https://example.com/o/a/tree/dev"],
                         ["https://example.com/o/."], ["https://example.com/o/.."],
                         ["https://example.com/o/-"], ["https://example.com/o/a b"],
                         ["https://example.com/o/a$"], ["https://example.com/o/a/tree/"]):
            r = init(pre, *bad_args)
            expect(r.returncode == 2 and r.stderr.startswith("ref_repos init: line "),
                   "init reject %s rc=%s %s" % (bad_args, r.returncode, r.stderr))
            expect(pre.read_bytes() == b'{"keep": 1}', "registry untouched %s" % bad_args)
        row("init-reject")

        miss = root / "nope.json"
        mlock = root / "mlock.json"
        r = sync(miss, root / "cache4", mlock)
        expect(r.returncode == 0, "missing sync rc: %s" % r.stderr)
        o = json.loads(r.stdout)
        expect(o["repos"] == [] and o["registry"] == "missing", "missing sync json %s" % o)
        expect("ref_repos.py init" in r.stderr and "reference-repos.example.json" in r.stderr, "hint")
        expect(mlock.is_file() and jl(mlock)["repos"] == [], "missing sync lock")
        rs = subprocess.run([PY, str(SCRIPT), "status", "--registry", str(miss), "--cache",
                             str(root / "cache4"), "--json"], capture_output=True, text=True)
        o = json.loads(rs.stdout)
        expect(rs.returncode == 0 and o["repos"] == [] and o["registry"] == "missing"
               and "ref_repos.py init" in rs.stderr and "reference-repos.example.json" in rs.stderr,
               "missing status")
        r = sync(root / "e0.json", root / "cache4", root / "plock.json")
        expect(r.returncode == 0 and json.loads(r.stdout)["repos"] == []
               and "registry" not in json.loads(r.stdout), "present empty registry")
        row("registry-missing")

        # C-BRANCHLESS: bare link syncs the remote default branch; /tree/ link its branch
        ut = make_upstream(root, "t", "trunk")
        commit(ut, 1)
        trunk_sha = commit(ut, 2)
        git("checkout", "-q", "-b", "main", cwd=ut)
        commit(ut, 3)
        git("checkout", "-q", "trunk", cwd=ut)
        ud = make_upstream(root, "d", "dev")
        dev_sha = commit(ud, 1)
        git("checkout", "-q", "-b", "other", cwd=ud)
        commit(ud, 2)
        git("checkout", "-q", "dev", cwd=ud)
        breg, bcache, block = root / "b.json", root / "bcache", root / "block.json"
        r = init(breg, ut.as_uri(), ud.as_uri() + "/tree/dev")
        expect(r.returncode == 0, "init b: %s" % r.stderr)
        r = sync(breg, bcache, block)
        expect(r.returncode == 0, "branchless sync rc: %s" % r.stderr)
        got = {x["id"]: x for x in jl(block)["repos"]}
        expect(got["up-t"]["sha"] == trunk_sha and got["up-t"]["status"] == "fresh"
               and got["up-t"]["branch"] is None, "bare entry %s" % got["up-t"])
        expect(got["up-d"]["sha"] == dev_sha and got["up-d"]["status"] == "fresh"
               and got["up-d"]["branch"] == "dev", "tree entry %s" % got["up-d"])
        expect(count(bcache / "up-t" / trunk_sha) == 1, "branchless depth 1")
        row("sync-default-branch")

        rs = subprocess.run([PY, str(SCRIPT), "status", "--registry", str(breg), "--cache",
                             str(bcache), "--json"], capture_output=True, text=True)
        o = {x["id"]: x for x in json.loads(rs.stdout)["repos"]}
        expect(rs.returncode == 0 and o["up-t"]["branch"] is None and o["up-t"]["sha"] == trunk_sha
               and o["up-d"]["branch"] == "dev" and o["up-d"]["sha"] == dev_sha, "status branchless %s" % o)
        row("status-branchless")

        # C-ORIGIN: same id, another (unreachable) url must not reuse the cached snapshot
        other = registry(root, "other.json", [("alpha", (root / "elsewhere").as_uri())])
        olock = root / "olock.json"
        r = sync(other, cache, olock)
        expect(r.returncode == 0, "origin sync rc")
        eo = jl(olock)["repos"][0]
        expect(eo["status"] == "missing" and eo["sha"] is None and eo["path"] is None
               and "another origin" in eo["error"], "origin mismatch %s" % eo)
        oi = root / "oinit.json"
        r = init(oi, (root / "elsewhere" / "alpha").as_uri())
        expect(r.returncode == 0, "init other")
        rs = subprocess.run([PY, str(SCRIPT), "status", "--registry", str(oi), "--cache",
                             str(cache), "--json"], capture_output=True, text=True)
        o = json.loads(rs.stdout)["repos"][0]
        expect(rs.returncode == 0 and o["status"] == "missing" and o["sha"] is None,
               "status other origin %s" % o)
        row("origin-mismatch")

        # C-PIN writer
        pin1, pin2, pin3 = root / "pin1.json", root / "pin2.json", root / "pin3.json"
        raw = {"schema": "laiath.reference-repos/v1", "repos": [
            {"id": "off", "url": "https://example.com/o/off", "focus": ["a"], "enabled": False}]}
        pr = root / "pinreg.json"
        pr.write_text(json.dumps(raw))
        r = sync(pr, root / "cache5", root / "plock2.json", "--pin", str(pin1))
        rs = subprocess.run([PY, str(SCRIPT), "status", "--registry", str(pr), "--cache",
                             str(root / "cache5"), "--pin", str(pin2), "--json"],
                            capture_output=True, text=True)
        expect(r.returncode == 0 and rs.returncode == 0, "pin rc")
        expect(jl(pin1) == raw and jl(pin2) == raw, "pin content")
        r = sync(root / "nope2.json", root / "cache5", root / "plock3.json", "--pin", str(pin3))
        expect(r.returncode == 0 and not pin3.exists(), "no pin on missing registry")
        row("pin-written")

        sys.path.insert(0, str(SCRIPT.parent))
        import ref_repos
        ex = json.loads(EXAMPLE.read_text(encoding="utf-8"))
        loaded = ref_repos.load_registry(str(EXAMPLE))
        hosts = {x["url"].split("://", 1)[1].split("/", 1)[0] for x in ex["repos"]}
        expect(ex["schema"] == "laiath.reference-repos/v1" and len(loaded) >= 1
               and hosts <= {"example.com", "example.org", "example.net"}, "example registry")
        row("example-registry")
        print("ALL SUITES OK")
        return 0
    finally:
        shutil.rmtree(str(root), onerror=rm_ro)


if __name__ == "__main__":
    sys.exit(main())
