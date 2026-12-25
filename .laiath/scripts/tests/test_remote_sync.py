# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for remote_sync.py (bare-ssh LAIATH_GPU_SYNC hook). No network: the ssh command is a local script that runs
its last argument in bash, `flock` is a stub that execs the rest; repos and destinations live under laiath_tmp dirs."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / ".laiath" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import laiath_tmp  # noqa: E402
import remote_sync  # noqa: E402


def _posix(p: Path) -> str:
    s = p.as_posix()
    if os.name == "nt" and re.match(r"^[A-Za-z]:/", s):  # Git Bash path form
        s = "/" + s[0].lower() + s[2:]
    return s


def _need_tools() -> str:
    b = shutil.which("bash")
    ok = False
    if b and shutil.which("git"):
        probe = subprocess.run([b, "-c", "command -v mktemp find xargs cmp mv tar comm sort date"],
                               capture_output=True)
        ok = probe.returncode == 0 and len(probe.stdout.split()) == 9
    if not ok:
        pytest.skip("bash with mktemp/find/xargs/cmp/mv/tar/comm/sort/date and git not available")
    return b


@pytest.fixture
def work():
    d = Path(laiath_tmp.mkdtemp(prefix="remote-sync-test-"))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


def _git(repo: Path, *a: str) -> str:
    p = subprocess.run(["git", "-C", str(repo), "-c", "user.email=t@t", "-c", "user.name=t", *a],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    return p.stdout.strip()


def _w(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8", newline="")


FILES = ("laiath/a.rs", "workloads/w.txt", "tools/t.py", ".laiath/scripts/s.py", "skills/k.md")


def _make_repo(work: Path) -> tuple[Path, str, str]:
    """A repo with one file per CONTAINER_ROOT; returns (repo, sha1, sha2). sha2 changes a.rs, adds b.rs, drops t.py."""
    repo = work / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    for f in FILES:
        _w(repo, f, f"one {f}\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "one")
    sha1 = _git(repo, "rev-parse", "HEAD")
    _w(repo, "laiath/a.rs", "two\n")
    _w(repo, "laiath/b.rs", "new\n")
    _git(repo, "rm", "-q", "tools/t.py")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "two")
    sha2 = _git(repo, "rev-parse", "HEAD")
    return repo, sha1, sha2


def _fake_ssh(work: Path, rc: int | None = None) -> str:
    """The --ssh string: a script that ignores the ssh options and the box and runs its last argument in bash with
    a stub `flock` first on PATH. With `rc`, it exits with that code without running anything."""
    bindir = work / "bin"
    bindir.mkdir(exist_ok=True)
    (bindir / "flock").write_text('#!/bin/bash\nshift\nexec "$@"\n', encoding="utf-8", newline="\n")
    body = (f"exit {rc}\n" if rc is not None
            else f'export PATH="{_posix(bindir)}:$PATH"\nexec bash -c "${{@: -1}}"\n')
    script = work / "fakessh.sh"
    script.write_text("#!/bin/bash\n" + body, encoding="utf-8", newline="\n")
    for p in (bindir / "flock", script):
        p.chmod(0o755)
    return f"bash {_posix(script)}"


def _sync(work: Path, repo: Path, commit: str, dest: Path, capsys, extra_env=None, ssh: str | None = None):
    env = {"LAIATH_SYNC_COMMIT": commit, "LAIATH_CASE_CMD": "echo hi"}
    env.update(extra_env or {})
    rc = remote_sync.main(["--box", "u@h", "--dest", _posix(dest), "--ssh", ssh or _fake_ssh(work)], repo, env)
    cap = capsys.readouterr()
    return rc, cap.out, cap.err


def test_ships_any_commit_exact_content(work, capsys):
    _need_tools()
    repo, sha1, sha2 = _make_repo(work)
    # an uncommitted edit and an untracked file must not travel: only the named commit's tracked content does
    _w(repo, "laiath/a.rs", "dirty\n")
    _w(repo, "laiath/untracked.rs", "u\n")
    _w(repo, ".laiath/tasks/t1/note.md", "task file\n")
    dest = work / "dest"

    rc, out, err = _sync(work, repo, sha1, dest, capsys, {"LAIATH_TASK_DIR": ".laiath/tasks/t1"})
    assert rc == 0, err
    assert (dest / "laiath/a.rs").read_text(encoding="utf-8") == "one laiath/a.rs\n"  # sha1, not HEAD, not dirty
    assert (dest / "tools/t.py").exists() and not (dest / "laiath/b.rs").exists()
    assert not (dest / "laiath/untracked.rs").exists()
    assert (dest / ".laiath/tasks/t1/note.md").read_text(encoding="utf-8") == "task file\n"
    assert (dest / ".synced_commit").read_text(encoding="utf-8").strip() == sha1
    lines = out.splitlines()
    assert lines[0] == f"SYNCED {sha1}"
    assert lines[1].startswith("EXEC cd '") and lines[1].endswith("' && echo hi")
    assert lines[2].startswith("STAMP ") and lines[2].endswith("/.synced_commit")

    # a second ship of another commit: content follows, the file the new commit dropped is deleted (manifest), the stamp moves
    rc, out, err = _sync(work, repo, sha2, dest, capsys)
    assert rc == 0, err
    assert (dest / "laiath/a.rs").read_text(encoding="utf-8") == "two\n"
    assert (dest / "laiath/b.rs").exists() and not (dest / "tools/t.py").exists()
    assert (dest / ".synced_commit").read_text(encoding="utf-8").strip() == sha2
    assert out.splitlines()[0] == f"SYNCED {sha2}"


def test_ships_committed_bytes_under_autocrlf(work, capsys):
    """core.autocrlf=true (Git for Windows default) must not turn the shipped files into CRLF: bytes == blob."""
    _need_tools()
    repo, sha1, sha2 = _make_repo(work)
    _git(repo, "config", "core.autocrlf", "true")
    dest = work / "dest"
    rc, out, err = _sync(work, repo, sha2, dest, capsys)
    assert rc == 0, err
    for f in ("laiath/a.rs", "laiath/b.rs", "skills/k.md"):
        blob = subprocess.run(["git", "-C", str(repo), "cat-file", "blob", f"{sha2}:{f}"], capture_output=True).stdout
        assert (dest / f).read_bytes() == blob, f


def test_base_tree_ships_named_commit(work, capsys):
    _need_tools()
    repo, sha1, sha2 = _make_repo(work)
    dest = work / "dest"
    rc, out, err = _sync(work, repo, sha1, dest, capsys, {"LAIATH_SYNC_TREE": "base"})
    assert rc == 0, err
    assert out.splitlines()[0] == f"SYNCED {sha1}"
    assert (dest / "laiath/a.rs").read_text(encoding="utf-8") == "one laiath/a.rs\n"
    assert (dest / ".synced_commit").read_text(encoding="utf-8").strip() == sha1
    assert not (dest / "laiath/b.rs").exists()  # HEAD's file is absent: the base var picks nothing else


def test_refusals_print_no_synced(work, capsys):
    _need_tools()
    repo, sha1, _ = _make_repo(work)
    dest = work / "dest"
    cases = [
        ("", None, "commit-missing"),
        ("0" * 40, None, "commit-unknown " + "0" * 40),
        (sha1, "/abs/task", "task-dir-empty"),
        (sha1, "../outside", "outside trusted root"),
    ]
    for commit, task, reason in cases:
        extra = {"LAIATH_TASK_DIR": task} if task else None
        rc, out, err = _sync(work, repo, commit, dest, capsys, extra)
        assert rc == 1, (reason, err)
        assert "SYNCED" not in out
        assert err.startswith("remote_sync: ") and reason in err
    assert not dest.exists()  # nothing was shipped for any refusal
    rc = remote_sync.main(["--box", "u@h", "--dest", "/it's", "--ssh", "x"], repo, {"LAIATH_SYNC_COMMIT": sha1})
    assert rc == 1 and "SYNCED" not in capsys.readouterr().out


def test_dest_msys_rewrite_undone_or_refused(work, capsys, monkeypatch):
    """V08 (task 12-11): MSYS bash rewrote `--dest /home/user/laiath-mc` to `C:/.../git/<ver>/home/user/laiath-mc`
    and the ship landed in `~/C:/...` on the box. The rewrite is undone (cygpath -u); a relative dest is refused."""
    calls = []

    class _P:
        returncode = 0
        stdout = "/home/user/laiath-mc\n"

    def fake_run(argv, **kw):
        calls.append(argv)
        return _P()

    monkeypatch.setattr(remote_sync.os, "name", "nt")
    monkeypatch.setattr(remote_sync.subprocess, "run", fake_run)
    assert remote_sync._box_dest("C:/Users/u/scoop/apps/git/2.56.1/home/user/laiath-mc") == "/home/user/laiath-mc"
    assert calls == [["cygpath", "-u", "C:/Users/u/scoop/apps/git/2.56.1/home/user/laiath-mc"]]
    assert remote_sync._box_dest("/home/user/x") == "/home/user/x" and len(calls) == 1  # POSIX dest: untouched
    rc = remote_sync.main(["--box", "u@h", "--dest", "rel/dir", "--ssh", "x"], work, {"LAIATH_SYNC_COMMIT": "0" * 40})
    cap = capsys.readouterr()
    assert rc == 1 and "dest-not-absolute rel/dir" in cap.err and "SYNCED" not in cap.out


def test_end_to_end_local_fake_ssh(work, capsys):
    _need_tools()
    repo, sha1, _ = _make_repo(work)
    dest = work / "dest"
    # no mtime preservation: files land with the remote (now) mtime, not the commit time
    rc, out, err = _sync(work, repo, sha1, dest, capsys)
    assert rc == 0, err
    assert "SHIP-DIR" not in out and "SHIP-DIR" not in err  # the dir line is consumed, not relayed
    ship_dir = re.search(r"^EXEC cd '([^']+)'", out, re.M).group(1)
    assert out.splitlines()[2] == f"STAMP {ship_dir}/.synced_commit"
    assert not [d for d in dest.iterdir() if d.name.startswith(".laiath-ship.") and d.is_dir()]
    assert (dest / ".synced_manifest").exists()
    # ssh rc 255 is REMOTE-SYNC-ERROR, exit 255, no SYNCED; another non-zero rc is exit 1
    rc, out, err = _sync(work, repo, sha1, work / "d2", capsys, ssh=_fake_ssh(work, rc=255))
    assert rc == 255 and "REMOTE-SYNC-ERROR ship" in out and "SYNCED" not in out
    rc, out, err = _sync(work, repo, sha1, work / "d3", capsys, ssh=_fake_ssh(work, rc=3))
    assert rc == 1 and "SYNCED" not in out


def test_ssh_255_keeps_remote_text(work, capsys):
    _need_tools()
    repo, sha1, _ = _make_repo(work)
    script = work / "ssh255.sh"
    script.write_text("#!/bin/bash\necho remote-line-x\nexit 255\n", encoding="utf-8", newline="\n")
    script.chmod(0o755)
    rc, out, err = _sync(work, repo, sha1, work / "d255", capsys, ssh=f"bash {_posix(script)}")
    assert rc == 255 and "REMOTE-SYNC-ERROR ship" in out and "SYNCED" not in out
    assert "remote-line-x" in out + err


def test_stream_error_prints_no_synced(work, capsys, monkeypatch):
    """A local error after the archive members must fail before ssh starts: no SYNCED, no remote call, no stamp."""
    _need_tools()
    repo, sha1, _ = _make_repo(work)
    _w(repo, ".laiath/tasks/t1/note.md", "task file\n")
    dest = work / "dest"

    def boom(*a, **k):
        raise OSError("simulated unreadable task file")

    # record only the ssh call (its argv carries the box "u@h"); the local git calls also go through Popen
    # (subprocess.run uses it), and they legitimately run before the tar is built
    spawned = []
    real_popen = subprocess.Popen

    def rec(args, *a, **k):
        if isinstance(args, (list, tuple)) and "u@h" in args:
            spawned.append(args)
        return real_popen(args, *a, **k)

    monkeypatch.setattr(remote_sync.remote_test, "_walk", boom)
    monkeypatch.setattr(remote_sync.subprocess, "Popen", rec)
    rc, out, err = _sync(work, repo, sha1, dest, capsys, {"LAIATH_TASK_DIR": ".laiath/tasks/t1"})
    assert rc == 1, err
    assert "SYNCED" not in out
    assert "ship-build" in err
    assert not spawned  # ssh never started
    assert not dest.exists()  # no stamp, nothing shipped
    # positive control: without the fault the same call syncs, and the recorder sees exactly that one ssh call
    monkeypatch.undo()
    monkeypatch.setattr(remote_sync.subprocess, "Popen", rec)
    rc, out, err = _sync(work, repo, sha1, dest, capsys, {"LAIATH_TASK_DIR": ".laiath/tasks/t1"})
    assert rc == 0 and out.startswith(f"SYNCED {sha1}"), err
    assert len(spawned) == 1, spawned


def test_refuses_short_sha(work, capsys):
    _need_tools()
    repo, sha1, _ = _make_repo(work)
    dest = work / "dest"
    rc, out, err = _sync(work, repo, sha1[:12], dest, capsys)
    assert rc == 1 and "commit-not-full-sha" in err and "SYNCED" not in out
    assert not dest.exists()


def test_contract_doc_names_every_field():
    text = (REPO_ROOT / "docs" / "harness" / "gpu-sync-contract.md").read_text(encoding="utf-8")
    for token in ("LAIATH_SYNC_COMMIT", "LAIATH_CASE_CMD", "LAIATH_TASK_DIR", "LAIATH_SYNC_TREE", "SYNCED", "EXEC",
                  "STAMP", ".synced_commit", "STAMP-CHECK skipped", "tar -m", "FUTURE-MTIME"):
        assert token in text, token
    # exit codes 0 / 1 / 255, each as a table row
    for rc in ("0", "1", "255"):
        assert re.search(rf"^\| {rc} \|", text, re.M), f"exit code {rc} row"
    # the mtime rule section and the example value
    assert "## The mtime rule" in text
    assert 'LAIATH_GPU_SYNC="python .laiath/scripts/remote_sync.py --box <b> --dest <d>"' in text
    # positive control: a doc without a token must fail the same check
    assert "LAIATH_SYNC_COMMIT" not in text.replace("LAIATH_SYNC_COMMIT", "")
