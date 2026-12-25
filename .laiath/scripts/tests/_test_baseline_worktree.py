#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for baseline_worktree.py (link, not copy, the task dir). Prints `ALL OK`."""

from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
SCRIPT = (HERE / ".." / "baseline_worktree.py").resolve()
PY = os.environ.get("PYTHON", sys.executable)

# Worktrees live under `<LAIATH_TMP_ROOT>/worktrees/`; point the root at a test-local dir (inherited by the
# subprocess runs and used by the in-process `bwt`) so no test touches the real `.laiath/tmp`.
sys.path.insert(0, str(SCRIPT.parent))
import laiath_tmp  # noqa: E402

_TMPROOT = tempfile.mkdtemp(prefix="bwt-tmproot-")
os.environ["LAIATH_TMP_ROOT"] = _TMPROOT
atexit.register(shutil.rmtree, _TMPROOT, True)


def _wt(kind: str, sha: str) -> Path:
    """The exact worktree path the script uses: `<LAIATH_TMP_ROOT>/worktrees/laiath-<kind>-<task T>-<sha8>`."""
    return laiath_tmp.scratch_dir("worktrees") / f"laiath-{kind}-T-{sha[:8]}"


def expect(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)


def git(*a: str, cwd: Path) -> str:
    p = subprocess.run(["git", "-c", "protocol.file.allow=always", *a], cwd=cwd,
                       capture_output=True, text=True)
    expect(p.returncode == 0, f"git {a}: {p.stderr}")
    return p.stdout.strip()


def run(task: Path, base: str) -> subprocess.CompletedProcess:
    return subprocess.run([PY, str(SCRIPT), str(task), "--base", base],
                          capture_output=True, text=True)


def parse(out: str) -> dict[str, str]:
    return dict(l.split("=", 1) for l in out.splitlines() if "=" in l)


def is_link(p: Path) -> bool:
    return p.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(p))


def _rm(path: Path) -> None:
    def onerr(fn, p, _e):
        os.chmod(p, 0o700)
        fn(p)
    shutil.rmtree(path, onerror=onerr) if path.exists() else None


def _mkrepo(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True)
    git("init", "-q", cwd=d)
    for k, v in (("user.email", "t@t"), ("user.name", "t"), ("core.autocrlf", "false"),
                 ("protocol.file.allow", "always")):
        git("config", k, v, cwd=d)


def test_submodules() -> None:
    # Submodule URLs are file:// URLs, not bare paths: `git clone <bare path>` uses the
    # path directly and skips the `url.<base>.insteadOf` rewrite the tool relies on to
    # clone from the main checkout's modules dir, so a bare path whose origin is gone
    # ("offline") fails to clone. A URL form goes through the rewrite, like a real remote.
    root = Path(tempfile.mkdtemp(prefix="bwt-sub-")).resolve()
    wts: list[Path] = []
    try:
        nest, s1, s2, m = root / "nest", root / "s1", root / "s2", root / "m"
        for r, f in ((nest, "n.txt"), (s1, "s1.txt"), (s2, "s2.txt")):
            _mkrepo(r)
            (r / f).write_text(f)
            git("add", ".", cwd=r)
            git("commit", "-q", "-m", "c", cwd=r)
        git("submodule", "add", "-q", nest.as_uri(), "nest", cwd=s1)
        git("commit", "-q", "-m", "nest", cwd=s1)
        _mkrepo(m)
        git("submodule", "add", "-q", s1.as_uri(), "lib/s1", cwd=m)
        git("submodule", "update", "--init", "--recursive", "-q", cwd=m)
        git("submodule", "add", "-q", s2.as_uri(), "lib/s2", cwd=m)
        git("submodule", "deinit", "-q", "-f", "lib/s2", cwd=m)
        _rm(m / ".git" / "modules" / "lib" / "s2")
        git("commit", "-q", "-m", "base", cwd=m)
        base = git("rev-parse", "HEAD", cwd=m)
        gitlink = git("ls-tree", base, "lib/s1", cwd=m).split()[2]
        url_before = git("config", "submodule.lib/s1.url", cwd=m)
        task = m / ".laiath" / "tasks" / "T"
        task.mkdir(parents=True)
        for o in (nest, s1, s2):  # offline
            o.rename(o.with_name(o.name + "-gone"))

        r = run(task, base)
        expect(r.returncode == 0, f"sub-init-offline rc={r.returncode}: {r.stderr}")
        wt = Path(parse(r.stdout)["BASELINE_WORKTREE"])
        wts.append(wt)
        expect((wt / "lib/s1/s1.txt").exists() and (wt / "lib/s1/nest/n.txt").exists(),
               "submodule files missing")
        expect(git("-C", "lib/s1", "rev-parse", "HEAD", cwd=wt) == gitlink, "submodule sha != gitlink")
        expect(git("config", "submodule.lib/s1.url", cwd=m) == url_before, "main url changed")
        print("ROW baseline-sub:sub-init-offline OK")

        r = run(task, base)
        expect(r.returncode == 0 and Path(parse(r.stdout)["BASELINE_WORKTREE"]) == wt,
               f"sub-reuse-idempotent rc={r.returncode}: {r.stderr}")
        expect(git("-C", "lib/s1", "rev-parse", "HEAD", cwd=wt) == gitlink, "sha changed on reuse")
        print("ROW baseline-sub:sub-reuse-idempotent OK")

        expect(not (wt / "lib/s2").exists() or not any((wt / "lib/s2").iterdir()), "s2 not empty")
        print("ROW baseline-sub:sub-uninit-skipped OK")

        git("update-index", "--cacheinfo", f"160000,{'ab' * 20},lib/s1", cwd=m)
        git("commit", "-q", "-m", "fake", cwd=m)
        base2 = git("rev-parse", "HEAD", cwd=m)
        r = run(task, base2)
        wts.append(_wt("baseline", base2))
        expect(r.returncode == 2, f"sub-init-fails-exit2 rc={r.returncode}")
        expect("ERROR: submodule init failed in" in r.stderr, "missing error text")
        expect("BASELINE_WORKTREE=" not in r.stdout, "stdout has BASELINE_WORKTREE")
        print("ROW baseline-sub:sub-init-fails-exit2 OK")
    finally:
        for w in wts:
            subprocess.run(["git", "worktree", "remove", "--force", str(w)],
                           cwd=root / "m", capture_output=True)
            _rm(w)
        _rm(root)
    print("SUITE baseline-sub OK")


def test_recorded_base() -> None:
    """V05: no --base and no $LAIATH_VALIDATION_BASE -> the task.json base_commit sha (c1), not base_branch's merge-base."""
    tmp = Path(tempfile.mkdtemp(prefix="bwt-rec-")).resolve()
    wt = None
    try:
        _mkrepo(tmp)
        (tmp / "a.txt").write_text("rec1")
        git("add", ".", cwd=tmp)
        git("commit", "-q", "-m", "c1", cwd=tmp)
        c1 = git("rev-parse", "HEAD", cwd=tmp)
        branch = git("branch", "--show-current", cwd=tmp)
        (tmp / "a.txt").write_text("rec2")
        git("commit", "-q", "-am", "c2", cwd=tmp)
        c2 = git("rev-parse", "HEAD", cwd=tmp)
        task = tmp / ".laiath" / "tasks" / "R"
        task.mkdir(parents=True)
        # base_branch names a branch at c2: the legacy merge-base would give c2
        (task / "task.json").write_text(json.dumps(
            {"base_branch": branch, "base_commit": {"sha": c1, "how": "create", "branch": branch}}), encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k != "LAIATH_VALIDATION_BASE"}
        r = subprocess.run([PY, str(SCRIPT), str(task)], capture_output=True, text=True, env=env)
        info = parse(r.stdout)
        if info.get("BASELINE_WORKTREE"):
            wt = Path(info["BASELINE_WORKTREE"])
        expect(r.returncode == 0, f"recorded-base rc={r.returncode}: {r.stderr}")
        expect(info.get("BASELINE_SHA") == c1 and c1 != c2, f"recorded-base sha {info.get('BASELINE_SHA')} != {c1}")
        expect(wt is not None and git("rev-parse", "HEAD", cwd=wt) == c1, "recorded-base worktree HEAD != c1")
        print("ROW recorded-base OK")
    finally:
        if wt is not None:
            subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=tmp, capture_output=True)
            shutil.rmtree(wt, ignore_errors=True)
        _rm(tmp)


def _prtask(repo: Path) -> Path:
    task = repo / ".laiath" / "tasks" / "T"
    task.mkdir(parents=True, exist_ok=True)
    (task / "task.json").write_text(json.dumps({"meta": {"task_type": "pr-review"}}), encoding="utf-8")
    return task


def _prwt(sha: str) -> Path:
    return _wt("prreview", sha)


def _cleanup(repo: Path, wt: Path) -> None:
    subprocess.run(["git", "worktree", "remove", "--force", str(wt)], cwd=repo, capture_output=True)
    _rm(wt)


def _inproc(task: Path, base: str, bwt) -> tuple[int, str, str]:
    import io
    olds = (sys.argv, sys.stdout, sys.stderr)
    sys.argv, sys.stdout, sys.stderr = ["baseline_worktree.py", str(task), "--base", base], io.StringIO(), io.StringIO()
    try:
        rc = bwt.main()
        return rc, sys.stdout.getvalue(), sys.stderr.getvalue()
    finally:
        out, err = sys.stdout, sys.stderr
        sys.argv, sys.stdout, sys.stderr = olds
        del out, err


def test_pr_review() -> None:
    """FIX17: pr-review worktree bytes == the reviewed blobs (attributes, LFS, ident, no intake network)."""
    sys.path.insert(0, str(SCRIPT.parent))
    import baseline_worktree as bwt
    lfs_ok = subprocess.run(["git", "lfs", "version"], capture_output=True).returncode == 0
    tmp = Path(tempfile.mkdtemp(prefix="bwt-pr-")).resolve()
    wts: list[Path] = []
    try:
        _mkrepo(tmp)
        hidden = b"pub fn hidden() {}\n"
        import hashlib
        oid = hashlib.sha256(hidden).hexdigest()
        pointer = f"version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {len(hidden)}\n"
        (tmp / "a.rs").write_bytes(b"$Id$\n")
        (tmp / "lfs.rs").write_bytes(pointer.encode())
        git("add", "a.rs", "lfs.rs", cwd=tmp)
        git("commit", "-q", "-m", "c1", cwd=tmp)
        c1 = git("rev-parse", "HEAD", cwd=tmp)
        store = tmp / ".git" / "lfs" / "objects" / oid[:2] / oid[2:4]
        store.mkdir(parents=True)
        (store / oid).write_bytes(hidden)
        (tmp / ".gitattributes").write_bytes(b"lfs.rs filter=lfs diff=lfs merge=lfs -text\n*.rs ident\n")
        git("add", ".gitattributes", cwd=tmp)
        git("commit", "-q", "-m", "c2", cwd=tmp)
        head = git("rev-parse", "HEAD", cwd=tmp)
        task = _prtask(tmp)
        wt = _prwt(head)
        wts.append(wt)

        # (a) neutralised checkout: bytes == blobs
        r = run(task, head)
        expect(r.returncode == 0, f"U1a rc={r.returncode}: {r.stderr}")
        expect((wt / "lfs.rs").read_bytes() == pointer.encode(), "U1a lfs.rs is not the pointer blob")
        expect((wt / "a.rs").read_bytes() == b"$Id$\n", "U1a ident rewrote a.rs")
        expect("laiath-prreview-" in r.stdout and "laiath-baseline-" not in r.stdout, "U1a path name")
        print("ROW pr-checkout-neutral OK")

        # (c) edited file before a reuse run; (c2) the same with the index updated; (c3) extra untracked file
        (wt / "a.rs").write_bytes(b"edited\n")
        r = run(task, head)
        expect(r.returncode == 2 and "worktree-bytes-mismatch" in r.stderr, f"U1c rc={r.returncode}: {r.stderr}")
        git("add", "a.rs", cwd=wt)
        r = run(task, head)
        expect(r.returncode == 2 and "worktree-bytes-mismatch" in r.stderr, f"U1c2 index-edited rc={r.returncode}")
        (wt / "a.rs").write_bytes(b"$Id$\n")
        git("add", "a.rs", cwd=wt)
        r = run(task, head)
        expect(r.returncode == 0, f"restored reuse rc={r.returncode}: {r.stderr}")
        (wt / "extra.txt").write_text("x")
        r = run(task, head)
        expect(r.returncode == 2 and "worktree-bytes-mismatch" in r.stderr and "extra.txt" in r.stderr,
               f"U1c3 untracked-on-reuse rc={r.returncode}: {r.stderr}")
        print("ROW pr-reuse-verified OK")
        (wt / "extra.txt").unlink()

        # FIX19 U3(b): exact reuse exclusions
        for rel, top in ((".laiath/tasks/TX/evil.rs", ".laiath/tasks/TX"),
                         ("laiath/crates/x/src/target/mod.rs", "laiath"),
                         (".laiath/.machine-liveness.json.d/x", ".laiath/.machine-liveness.json.d")):
            f = wt / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("x")
            r = run(task, head)
            expect(r.returncode == 2 and "worktree-bytes-mismatch" in r.stderr, f"U3b {rel} not refused rc={r.returncode}")
            _rm(wt / top)
        for rel in ("laiath/target/debug/x", ".laiath/.machine-liveness.json"):
            f = wt / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("x")
            r = run(task, head)
            expect(r.returncode == 0, f"U3b {rel} refused rc={r.returncode}: {r.stderr}")
        _rm(wt / "laiath")
        (wt / ".laiath" / ".machine-liveness.json").unlink()
        print("ROW pr-reuse-exclusions-exact OK")

        # FIX21 U3: ci-reports/ (repo-ult lock + junit output) is allowed on reuse; laiath/x.rs still refused
        for rel in ("ci-reports/.repo-ult.lock", "laiath/target/x"):
            f = wt / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("x")
        r = run(task, head)
        expect(r.returncode == 0, f"FIX21 ci-reports reuse refused rc={r.returncode}: {r.stderr}")
        (wt / "laiath" / "x.rs").write_text("x")
        r = run(task, head)
        expect(r.returncode == 2 and "worktree-bytes-mismatch" in r.stderr and "laiath/x.rs" in r.stderr,
               f"FIX21 laiath/x.rs not refused rc={r.returncode}: {r.stderr}")
        _rm(wt / "laiath")
        _rm(wt / "ci-reports")
        print("ROW pr-reuse-ci-reports OK")

        # FIX19 U3(a): `"`-leading and CR-ending paths never reach --stdin-paths
        class _FP:
            def __truediv__(self, _p):
                return self

            def is_symlink(self):
                return False

            def is_file(self):
                return True

        fake_paths = ['"q.rs"', "r.rs\r", "ok.rs"]
        fed: list[bytes] = []

        def fake_gitb(args, cwd, env, inp=None):
            if args[0] == "ls-tree":
                return 0, b"\0".join(f"100644 blob {'a' * 40}\t{p}".encode() for p in fake_paths) + b"\0"
            if args[0] == "ls-files":
                return 0, b"\0".join(p.encode() for p in fake_paths) + b"\0" if "--others" not in args else b""
            if "--stdin-paths" in args:
                fed.append(inp or b"")
                return 0, (("a" * 40 + "\n") * len((inp or b"").split(b"\n")[:-1])).encode()
            return 0, b"x"  # per-path / other: not equal to the blob id -> reported bad

        old_gitb = bwt._gitb
        bwt._gitb = fake_gitb
        try:
            bwt._verify(_FP(), "deadbeef", {}, True)
        finally:
            bwt._gitb = old_gitb
        lines = b"".join(fed).split(b"\n")
        expect(fed and b"ok.rs" in lines and b'"q.rs"' not in lines and b"r.rs\r" not in lines,
               f"U3a quoted / CR path reached --stdin-paths: {fed}")
        print("ROW pr-verify-quoted-cr-per-path OK")

        # FIX19 U3(c): a hook planted in the previous run's hooks dir does not run, hooksPath differs per run
        seen: list[str] = []
        real_env = bwt._pr_env

        def spy_env(e, h):
            seen.append(str(h))
            return real_env(e, h)

        bwt._pr_env = spy_env
        try:
            _cleanup(tmp, wt)
            rc, _o, err = _inproc(task, head, bwt)
            expect(rc == 0 and len(seen) == 1, f"U3c run1 rc={rc}: {err}")
            marker = tmp / "hook-ran.marker"
            hook = Path(seen[0]) / "post-checkout"
            hook.write_text(f"#!/bin/sh\necho x > '{marker.as_posix()}'\n")
            hook.chmod(0o755)
            _cleanup(tmp, wt)
            rc, _o, err = _inproc(task, head, bwt)
            expect(rc == 0 and len(seen) == 2, f"U3c run2 rc={rc}: {err}")
            expect(seen[0] != seen[1], f"U3c hooksPath reused: {seen}")
            expect(not marker.exists(), "U3c planted post-checkout ran")
        finally:
            bwt._pr_env = real_env
            for h in seen:
                shutil.rmtree(h, ignore_errors=True)
        print("ROW pr-hooks-dir-fresh OK")
        _cleanup(tmp, wt)

        # (d) untracked file injected between add and verify (fresh run)
        old_hook = bwt._post_add_hook
        bwt._post_add_hook = lambda w: (w / "inj.txt").write_text("x")
        try:
            rc, _o, err = _inproc(task, head, bwt)
        finally:
            bwt._post_add_hook = old_hook
        expect(rc == 2 and "worktree-bytes-mismatch" in err and "inj.txt" in err, f"U1d rc={rc}: {err}")
        expect(not wt.exists(), "U1d unverified fresh worktree left behind")
        print("ROW pr-fresh-untracked OK")

        # FIX21 U3: a fresh worktree with ci-reports/ content still refuses
        bwt._post_add_hook = lambda w: ((w / "ci-reports").mkdir(exist_ok=True), (w / "ci-reports" / "x").write_text("x"))
        try:
            rc, _o, err = _inproc(task, head, bwt)
        finally:
            bwt._post_add_hook = old_hook
        expect(rc == 2 and "worktree-bytes-mismatch" in err and "ci-reports" in err, f"FIX21 fresh ci-reports rc={rc}: {err}")
        expect(not wt.exists(), "FIX21 unverified fresh worktree left behind")
        print("ROW pr-fresh-ci-reports OK")

        # NEGATIVE CONTROL (a): pre-FIX17 path (identity env, no verify) really rewrites bytes
        old = (bwt._pr_env, bwt._verify)
        bwt._pr_env, bwt._verify = (lambda e, h=None: dict(e)), (lambda *a, **k: [])
        try:
            rc, _o, err = _inproc(task, head, bwt)
            expect(rc == 0, f"U1 negctl rc={rc}: {err}")
            expect((wt / "a.rs").read_bytes() != b"$Id$\n", "U1 negctl: ident did not rewrite a.rs (control void)")
            if lfs_ok:
                expect((wt / "lfs.rs").read_bytes() != pointer.encode(), "U1 negctl: lfs.rs not smudged (control void)")
        finally:
            bwt._pr_env, bwt._verify = old
        _cleanup(tmp, wt)
        print("ROW pr-negctl-a OK")

        # (b) PR .lfsconfig pointing at an attacker URL: no network at intake
        if not lfs_ok:
            print("SKIP: git-lfs absent")
        else:
            (tmp / ".lfsconfig").write_text("[lfs]\n\turl = http://127.0.0.1:9/attacker-lfs\n")
            (tmp / "lfs2.rs").write_bytes(
                ("version https://git-lfs.github.com/spec/v1\noid sha256:" + "ab" * 32 + "\nsize 9\n").encode())
            with open(tmp / ".gitattributes", "ab") as fh:
                fh.write(b"lfs2.rs filter=lfs diff=lfs merge=lfs -text\n")
            git("add", ".lfsconfig", "lfs2.rs", cwd=tmp)
            git("add", ".gitattributes", cwd=tmp)
            git("commit", "-q", "-m", "c3", cwd=tmp)
            head3 = git("rev-parse", "HEAD", cwd=tmp)
            wt3 = _prwt(head3)
            wts.append(wt3)
            r = run(task, head3)
            text = (r.stdout + r.stderr).lower()
            expect(r.returncode == 0 and "batch" not in text and "post" not in text, f"U1b rc={r.returncode}: {text}")
            _cleanup(tmp, wt3)
            bwt._pr_env, bwt._verify = (lambda e, h=None: dict(e)), (lambda *a, **k: [])
            try:
                rc, o, err = _inproc(task, head3, bwt)
            finally:
                bwt._pr_env, bwt._verify = old
            text = (o + err).lower()
            expect("attacker-lfs" in text or "batch" in text or "post" in text,
                   f"U1b negctl: pre-FIX17 path made no network attempt (control void): {text}")
            _cleanup(tmp, wt3)
            print("ROW pr-lfsconfig-no-network OK")

        # prefix collision: a worktree of another commit holds the 8-hex folder name
        (tmp / "b.txt").write_text("b")
        git("add", "b.txt", cwd=tmp)
        git("commit", "-q", "-m", "c4", cwd=tmp)
        head4 = git("rev-parse", "HEAD", cwd=tmp)
        wt4 = _prwt(head4)
        wts.append(wt4)
        git("worktree", "add", "--detach", str(wt4), c1, cwd=tmp)
        r = run(task, head4)
        expect(r.returncode == 2 and "exists at" in r.stderr, f"U1 prefix-collision rc={r.returncode}: {r.stderr}")
        _cleanup(tmp, wt4)
        print("ROW pr-prefix-collision OK")

        # (e) a non-pr-review task: laiath-baseline-* path, no _pr_env, env=None on every git call
        (task / "task.json").write_text(json.dumps({"meta": {"task_type": "model-enable"}}), encoding="utf-8")
        envs: list = []
        real_run = subprocess.run

        def spy(*a, **k):
            envs.append(k.get("env"))
            return real_run(*a, **k)

        import types
        olds = (bwt.subprocess, bwt._pr_env)
        bwt.subprocess = types.SimpleNamespace(run=spy)  # bwt only calls subprocess.run
        bwt._pr_env = lambda e, h=None: (_ for _ in ()).throw(AssertionError("_pr_env used for a non-pr task"))
        prev_skip = os.environ.get("GIT_LFS_SKIP_SMUDGE")
        os.environ["GIT_LFS_SKIP_SMUDGE"] = "1"  # earlier rows left LFS pointers in the repo; this row tests env=None only
        try:
            rc, o, err = _inproc(task, head4, bwt)
        finally:
            bwt.subprocess, bwt._pr_env = olds
            if prev_skip is None:
                os.environ.pop("GIT_LFS_SKIP_SMUDGE", None)
            else:
                os.environ["GIT_LFS_SKIP_SMUDGE"] = prev_skip
        wtb = _wt("baseline", head4)
        wts.append(wtb)
        expect(rc == 0 and "laiath-baseline-" in o and envs and all(e is None for e in envs),
               f"U1e rc={rc} envs={set(map(type, envs))}: {err}")
        _cleanup(tmp, wtb)
        print("ROW pr-non-pr-unchanged OK")

        # (f) GIT_CONFIG entries are appended after an incoming count
        hooks_f = tempfile.mkdtemp(prefix="bwt-hooks-")
        e = bwt._pr_env({"GIT_CONFIG_COUNT": "1", "GIT_CONFIG_KEY_0": "x.y", "GIT_CONFIG_VALUE_0": "z"}, hooks_f)
        n = int(e["GIT_CONFIG_COUNT"])
        expect(e["GIT_CONFIG_KEY_0"] == "x.y" and e["GIT_CONFIG_VALUE_0"] == "z" and e["GIT_CONFIG_KEY_1"] == "attr.tree"
               and e["GIT_CONFIG_VALUE_1"] == bwt.EMPTY_TREE and n > 1 and e[f"GIT_CONFIG_KEY_{n - 1}"], "U1f append")
        expect(e["GIT_LFS_SKIP_SMUDGE"] == "1" and e["GIT_ALLOW_PROTOCOL"] == "file"
               and e["GIT_TERMINAL_PROMPT"] == "0", "U1f fixed env")
        print("ROW pr-env-append OK")
    finally:
        for w in wts:
            _cleanup(tmp, w)
        _rm(tmp)
    print("SUITE pr-review OK")


def test_pr_submodules() -> None:
    """G1: an uninitialised submodule (empty folder) passes; an initialised one at the wrong commit is refused."""
    sys.path.insert(0, str(SCRIPT.parent))
    import baseline_worktree as bwt
    root = Path(tempfile.mkdtemp(prefix="bwt-prsub-")).resolve()
    wts: list[Path] = []
    try:
        s1, s2, m = root / "s1", root / "s2", root / "m"
        for r_, f in ((s1, "s1.txt"), (s2, "s2.txt")):
            _mkrepo(r_)
            (r_ / f).write_text(f)
            git("add", ".", cwd=r_)
            git("commit", "-q", "-m", "c", cwd=r_)
        _mkrepo(m)
        git("submodule", "add", "-q", s1.as_uri(), "lib/s1", cwd=m)
        git("submodule", "add", "-q", s2.as_uri(), "lib/s2", cwd=m)
        git("submodule", "deinit", "-q", "-f", "lib/s2", cwd=m)
        _rm(m / ".git" / "modules" / "lib" / "s2")
        git("commit", "-q", "-m", "base", cwd=m)
        base = git("rev-parse", "HEAD", cwd=m)
        task = _prtask(m)
        for o in (s1, s2):  # offline
            o.rename(o.with_name(o.name + "-gone"))
        wt = _prwt(base)
        wts.append(wt)
        r = run(task, base)
        expect(r.returncode == 0, f"U1g1 empty-submodule rc={r.returncode}: {r.stderr}")
        expect((wt / "lib/s1/s1.txt").exists() and not any((wt / "lib/s2").iterdir()), "U1g1 layout")
        print("ROW pr-sub-empty-ok OK")
        hooks_g = tempfile.mkdtemp(prefix="bwt-hooks-")
        env = bwt._pr_env(dict(os.environ), hooks_g)
        expect(bwt._verify(wt, base, env, False, "T") == [], "U1g2 clean verify")
        sub = wt / "lib" / "s1"
        git("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "x", cwd=sub)
        bad = bwt._verify(wt, base, env, False, "T")
        expect(bad == ["lib/s1"], f"U1g2 wrong-commit submodule not refused: {bad}")
        print("ROW pr-sub-wrong-commit-refused OK")
    finally:
        for w in wts:
            _cleanup(root / "m", w)
        _rm(root)
    print("SUITE pr-sub OK")


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="bwt-repo-")).resolve()
    wt = None
    try:
        git("init", "-q", cwd=tmp)
        git("config", "user.email", "t@t", cwd=tmp)
        git("config", "user.name", "t", cwd=tmp)
        (tmp / "a.txt").write_text("1")
        git("add", ".", cwd=tmp)
        git("commit", "-q", "-m", "c1", cwd=tmp)
        base = git("rev-parse", "HEAD", cwd=tmp)
        (tmp / "a.txt").write_text("2")
        git("commit", "-q", "-am", "c2", cwd=tmp)

        task = tmp / ".laiath" / "tasks" / "T"
        (task / "scenarios").mkdir(parents=True)
        (task / "scenarios" / "where.py").write_text(
            "from pathlib import Path\nprint(Path.cwd())\n")

        r = run(task, base)
        expect(r.returncode == 0, f"first run rc={r.returncode}: {r.stderr}")
        info = parse(r.stdout)
        wt = Path(info["BASELINE_WORKTREE"])
        expect(info["BASELINE_SHA"] == base, "BASELINE_SHA mismatch")
        expect(git("rev-parse", "HEAD", cwd=wt) == base, "worktree HEAD != base")
        link = wt / ".laiath" / "tasks" / "T"
        expect(is_link(link), "task dir is not a symlink/junction")

        (task / "new.txt").write_text("drift?")
        expect((link / "new.txt").read_text() == "drift?", "write not visible via worktree")

        r2 = run(task, base)
        expect(r2.returncode == 0, f"second run rc={r2.returncode}: {r2.stderr}")
        expect(parse(r2.stdout) == info, "second run not idempotent")

        p = subprocess.run([PY, str(link / "scenarios" / "where.py")], cwd=wt,
                           capture_output=True, text=True)
        expect(p.returncode == 0, f"stub failed: {p.stderr}")
        expect(Path(p.stdout.strip()).resolve() == wt.resolve(),
               f"stub cwd {p.stdout.strip()!r} != worktree {wt}")

        # __file__-relative repo root inside the linked stub resolves to the MAIN repo,
        # not the worktree: drivers must use cwd / $LAIATH_REPO_ROOT.
        (task / "scenarios" / "root.py").write_text(
            "from pathlib import Path\n"
            "print(Path(__file__).resolve().parents[4])\n")
        p = subprocess.run([PY, str(link / "scenarios" / "root.py")], cwd=wt,
                           capture_output=True, text=True)
        expect(p.returncode == 0, f"root stub failed: {p.stderr}")
        got = Path(p.stdout.strip()).resolve()
        expect(got != wt.resolve(), f"__file__ root unexpectedly equals worktree {wt}")
        expect(got == tmp, f"__file__ root {got} != main repo {tmp}")

        # pre-existing real dir -> exit 2
        if os.name == "nt":
            os.rmdir(link)  # removes junction only
        else:
            link.unlink()
        expect(task.is_dir() and (task / "new.txt").exists(), "unlink damaged real task dir")
        shutil.copytree(task, link)
        r3 = run(task, base)
        expect(r3.returncode == 2, f"real dir should exit 2, got {r3.returncode}")
        expect("copied task dir" in r3.stderr, "missing hint in stderr")
    finally:
        if wt is not None:
            subprocess.run(["git", "worktree", "remove", "--force", str(wt)],
                           cwd=tmp, capture_output=True)
            shutil.rmtree(wt, ignore_errors=True)
        shutil.rmtree(tmp, ignore_errors=True)
    test_recorded_base()
    test_submodules()
    test_pr_review()
    test_pr_submodules()
    print("ALL OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
