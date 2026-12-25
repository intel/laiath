#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""LAIATH_GPU_SYNC hook for a bare-ssh box (no container): ship a commit's tree, stamp it, print SYNCED / EXEC lines.

    remote_sync.py --box <user@host> --dest <dir> [--ssh "<ssh cmd>"]

Env in (the hook contract of local_sync.py / `remote_test.py --container --sync`): LAIATH_SYNC_COMMIT (full sha),
LAIATH_CASE_CMD, LAIATH_TASK_DIR (optional here; repo-relative when set), LAIATH_SYNC_TREE=base (changes nothing: the
named commit is always the one archived).

What it does: `git archive <sha> -- <CONTAINER_ROOTS>` (the commit's tracked content, never the working tree) plus every
file under LAIATH_TASK_DIR is streamed as one tar over ssh into `remote_test.ship_script(".", stamp_sha=<sha>,
manifest=True)` run in `<dest>` under `flock .laiath-ship.lock` (changed files renamed into place with the remote mtime,
names the previous ship listed and this one lacks deleted, `.synced_commit` written last).
Exit 0 ok / 1 refused or remote failure (reason on stderr, never a SYNCED line) / 255 ssh failure
(`REMOTE-SYNC-ERROR ship` on stdout). On success stdout is `SYNCED <sha>`, `EXEC cd '<dir>' && <cmd>`,
`STAMP <dir>/.synced_commit`.
"""
from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS))

import laiath_tmp  # noqa: E402
import remote_test  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SSH = "ssh -o BatchMode=yes"


_DRIVE_RE = re.compile(r"^[A-Za-z]:[/\\]")


def _posix_dest(dest: str, env: dict) -> str:
    """Undo Git Bash (MSYS) path conversion of a POSIX `--dest`: `/home/u/x` reaches a native python as
    `<git root>/home/u/x` (`C:/.../git/home/u/x`). The box is POSIX, so a drive-letter dest is that rewrite: strip the
    MSYS root (env EXEPATH, else MSYS2 `MSYSTEM_PREFIX`'s parent) and keep the rest. Anything else is returned as given."""
    if not _DRIVE_RE.match(dest):
        return dest
    d = dest.replace("\\", "/")
    for key in ("EXEPATH", "MSYS_ROOT"):
        root = (env.get(key) or "").replace("\\", "/").rstrip("/")
        if root and d.lower().startswith(root.lower() + "/"):
            return d[len(root):]
    return dest


def _fail(msg: str) -> int:
    print(f"remote_sync: {msg}", file=sys.stderr)
    return 1


def _box_dest(dest: str) -> str:
    """The box path `--dest` names. On a Windows host, MSYS bash (the shell LAIATH_GPU_SYNC runs in) rewrites a
    POSIX argument such as `/home/u/d` into `<git root>/home/u/d` before python.exe sees it; the box then read that
    as a path relative to $HOME. `cygpath -u` is the exact inverse of that rewrite. Any other non-absolute dest is
    returned as is and refused by the caller."""
    if os.name == "nt" and re.match(r"^[A-Za-z]:[\\/]", dest):
        try:
            p = subprocess.run(["cygpath", "-u", dest], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        except OSError:
            return dest
        back = p.stdout.strip()
        if p.returncode == 0 and back.startswith("/"):
            print(f"remote_sync: dest {dest} read as {back} (MSYS path conversion undone)", file=sys.stderr)
            return back
    return dest


def _check_commit(repo: Path, commit: str) -> str:
    """'' when `commit` names a commit of `repo`, else the refusal reason (wording of remote_test._sync_check)."""
    if not commit:
        return "commit-missing"
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        return "commit-not-full-sha"
    p = subprocess.run(["git", "-C", str(repo), "cat-file", "-e", f"{commit}^{{commit}}"],
                       capture_output=True, text=True)
    if p.returncode != 0:
        return f"commit-unknown {commit}"
    return ""


def _check_task_dir(repo: Path, task_rel: str) -> str:
    """'' when the (optional) task dir is repo-relative and inside the repo, else the refusal reason."""
    if not task_rel:
        return ""
    if Path(task_rel).is_absolute() or task_rel.startswith(("/", chr(92))):
        return "task-dir-empty"
    try:
        (repo / task_rel).resolve().relative_to(repo.resolve())
    except ValueError:
        return "task-dir-empty (outside trusted root)"
    return ""


def _emit(tf: tarfile.TarFile, src: tarfile.TarFile, member: tarfile.TarInfo) -> None:
    member.uid = member.gid = 0
    member.uname = member.gname = ""
    if member.isreg():
        tf.addfile(member, src.extractfile(member))
    else:
        tf.addfile(member)


def _stream(out_path: str, repo: Path, commit: str, task_rel: str) -> None:
    """Write the whole tar (commit archive members, then task-dir files) to `out_path`; errors raise
    OSError/ValueError/tarfile.TarError. The caller starts ssh only after this returned."""
    fd, path = laiath_tmp.mkstemp(prefix="remote-sync-", suffix=".tar")
    os.close(fd)
    try:
        # a pathspec that matches nothing fails git archive (rc 128): pass only the roots the commit has
        roots = [r.rstrip("/") for r in remote_test.CONTAINER_ROOTS]
        p = subprocess.run(["git", "-C", str(repo), "ls-tree", "-d", "--name-only", commit, "--", *roots],
                           capture_output=True)
        if p.returncode != 0:
            raise OSError(f"git ls-tree failed rc={p.returncode}: {p.stderr.decode('utf-8', 'replace').strip()[:200]}")
        have = set(p.stdout.decode("utf-8", "surrogateescape").splitlines())
        present = [r + "/" for r in roots if r in have]
        if not present:  # no pathspec would archive the whole commit
            tarfile.open(path, "w").close()
            p = subprocess.CompletedProcess([], 0, b"", b"")
        else:
            # git archive applies the checkout EOL conversion: with core.autocrlf=true (Git for Windows default) every
            # text file would reach the Linux box as CRLF; ship the committed bytes (.gitattributes eol rules still apply)
            p = subprocess.run(["git", "-C", str(repo), "-c", "core.autocrlf=false", "-c", "core.eol=lf", "archive",
                                "--format=tar", f"--output={path}", commit, "--", *present], capture_output=True)
        if p.returncode != 0:
            raise OSError(f"git archive failed rc={p.returncode}: {p.stderr.decode('utf-8', 'replace').strip()[:200]}")
        with tarfile.open(out_path, "w") as tf, tarfile.open(path, "r:") as src:
            for m in src:
                parts = m.name.split("/")
                if "target" in parts or ".git" in parts:
                    continue
                _emit(tf, src, m)
            if task_rel:
                root = repo.resolve()
                t = (repo / task_rel).resolve()
                if t.is_dir():
                    for n in sorted(remote_test._walk(t, root)):
                        ti = tf.gettarinfo(str(root / n), arcname=n)
                        ti.uid = ti.gid = 0
                        ti.uname = ti.gname = ""
                        if ti.isreg():
                            with open(root / n, "rb") as fh:
                                tf.addfile(ti, fh)
                        else:
                            tf.addfile(ti)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass


def _run_ship(argv: list[str], repo: Path, commit: str, task_rel: str) -> tuple[int, str]:
    """Build the whole tar locally, then run the ship ssh with that file as stdin; returns (rc, stdout text).
    A local build error returns (-1, "") before ssh starts. stdout goes to a temp file."""
    tfd, tpath = laiath_tmp.mkstemp(prefix="remote-sync-ship-", suffix=".tar")
    os.close(tfd)
    ofd, opath = laiath_tmp.mkstemp(prefix="remote-sync-out-", suffix=".txt")
    try:
        try:
            _stream(tpath, repo, commit, task_rel)
        except (OSError, ValueError, tarfile.TarError) as e:
            print(f"remote_sync: ship-build {e}", file=sys.stderr)
            rc = -1
        else:
            try:
                with open(tpath, "rb") as tin:
                    proc = subprocess.Popen(argv, stdin=tin, stdout=ofd)
                    rc = proc.wait()
            except OSError as e:
                print(f"remote_sync: spawn {e}", file=sys.stderr)
                rc = 255
    finally:
        os.close(ofd)
        try:
            os.remove(tpath)
        except OSError:
            pass
    try:
        if rc == -1:
            return rc, ""
        with open(opath, encoding="utf-8", errors="replace") as fh:
            return rc, fh.read()
    finally:
        try:
            os.remove(opath)
        except OSError:
            pass


def main(argv: list[str] | None = None, repo: Path | None = None, env: dict | None = None) -> int:
    repo = repo or REPO_ROOT
    env = os.environ if env is None else env
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--box", required=True, help="ssh target, user@host")
    ap.add_argument("--dest", required=True, help="absolute directory on the box to ship into")
    ap.add_argument("--ssh", default=DEFAULT_SSH, help=f'ssh command prefix (default: "{DEFAULT_SSH}")')
    args = ap.parse_args(argv)
    args.dest = _posix_dest(args.dest, env)
    if _DRIVE_RE.match(args.dest):
        return _fail("windows-path-dest: the box is POSIX; set MSYS_NO_PATHCONV=1 or write the dest as //home/...")
    if "'" in args.dest:
        return _fail("quote-in-dest")
    args.dest = _box_dest(args.dest)
    if not args.dest.startswith("/"):
        return _fail(f"dest-not-absolute {args.dest}")

    commit = (env.get("LAIATH_SYNC_COMMIT") or "").strip()
    case_cmd = env.get("LAIATH_CASE_CMD") or ""
    task_rel = (env.get("LAIATH_TASK_DIR") or "").strip()
    why = _check_commit(repo, commit) or _check_task_dir(repo, task_rel)
    if why:
        return _fail(why)

    ship = remote_test.ship_script(".", stamp_sha=commit, manifest=True)
    d = shlex.quote(args.dest)
    remote = f"mkdir -p {d} && cd {d} && flock .laiath-ship.lock bash -c {shlex.quote(ship)}"
    rc, out = _run_ship(remote_test._ssh_argv(args.ssh, args.box, remote), repo, commit, task_rel)
    if rc == -1:  # local tar build failed: ssh never started (reason already on stderr)
        return 1
    ship_dir = ""
    for line in out.splitlines():
        if line.startswith("SHIP-DIR "):
            ship_dir = line[len("SHIP-DIR "):].strip()
        else:
            print(line, file=sys.stderr)
    if rc == 255:
        print("REMOTE-SYNC-ERROR ship", flush=True)
        return 255
    if rc != 0:
        return _fail(f"ship failed rc={rc}")
    if not ship_dir or "'" in ship_dir:
        return _fail("ship-dir-missing")
    print(f"SYNCED {commit}")
    print(f"EXEC cd '{ship_dir}' && {case_cmd}")
    print(f"STAMP {ship_dir}/.synced_commit", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
