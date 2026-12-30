# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for remote_test.py (shared remote build-and-test recipe). No network: ssh/ship are monkeypatched or
--dry-run is used; fake repos live under tmp_path."""
from __future__ import annotations

import argparse
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = REPO_ROOT / ".laiath" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import remote_test  # noqa: E402


def _w(root: Path, rel: str, text: str = "x") -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def _fake_repo(tmp_path: Path) -> Path:
    _w(tmp_path, "laiath/crates/a/build.rs",
       'fn main() {\n'
       '    // ../../../ignored/in_comment.txt\n'
       '    let p = format!("{manifest}/../../../data/side.yaml");\n'
       '    let q = format!("{manifest}/../../../data/missing.yaml");\n'
       '}\n')
    _w(tmp_path, "laiath/crates/b/build.rs", 'fn main() { let p = manifest.join("sycl"); }\n')
    _w(tmp_path, "laiath/crates/c/build.rs", 'fn main() { let p = format!("{m}/../../inner.toml"); }\n')
    _w(tmp_path, "laiath/inner.toml")
    _w(tmp_path, "laiath/src/lib.rs")
    _w(tmp_path, "laiath/target/debug/big.o")
    _w(tmp_path, "laiath/crates/a/target/z.o")
    _w(tmp_path, "laiath/third_party/lib/.git", "gitdir: x")
    _w(tmp_path, "laiath/.git/HEAD")
    _w(tmp_path, "data/side.yaml")
    _w(tmp_path, "ignored/in_comment.txt")
    return tmp_path


def _args(**kw) -> argparse.Namespace:
    base = dict(box="u@h", image=None, gpu=False, cache=None, online=False, ssh="ssh", dry_run=False,
                container=None, sync=False, cmd=["cargo", "test"])
    base.update(kw)
    return argparse.Namespace(**base)


def test_side_files_from_build_rs(tmp_path):
    repo = _fake_repo(tmp_path)
    # the literal in a build script outside laiath/ is found; a comment, a missing file and an inside-laiath path are not
    assert remote_test.scan_side_files(repo) == ["data/side.yaml"]


def test_side_files_from_include_str(tmp_path):
    repo = _fake_repo(tmp_path)
    # a lib-test include_str!/include_bytes! of a file outside laiath/ ships (relative to the source file's dir);
    # an include inside laiath/ and a missing target do not
    _w(repo, "laiath/crates/a/src/model/m.rs",
       'const A: &str = include_str!("../../../../../tools/x/models.json");\n'
       'const B: &[u8] = include_bytes!(\n    "../../../../../tools/x/blob.bin");\n'
       'const C: &str = include_str!("../lib.rs");\n'
       'const D: &str = include_str!("../../../../../tools/x/missing.json");\n')
    _w(repo, "tools/x/models.json")
    _w(repo, "tools/x/blob.bin")
    _w(repo, "laiath/crates/a/target/gen.rs", 'include_str!("../../../../tools/x/never.json")')
    _w(repo, "tools/x/never.json")
    assert remote_test.scan_side_files(repo) == ["data/side.yaml", "tools/x/blob.bin", "tools/x/models.json"]


def test_tree_excludes_target_and_git(tmp_path):
    repo = _fake_repo(tmp_path)
    names, side = remote_test.tar_list(repo)
    assert side == ["data/side.yaml"]
    assert "data/side.yaml" in names
    assert "laiath/src/lib.rs" in names and "laiath/inner.toml" in names
    for n in names:
        parts = n.split("/")
        assert "target" not in parts and ".git" not in parts, n
    assert "ignored/in_comment.txt" not in names
    assert len(names) == len(set(names))
    assert re.fullmatch(r"[0-9a-f]{12}", remote_test.tree_hash(names))


def test_compose_offline_cache_image(tmp_path):
    s = remote_test.compose(_args(image="img:tag", cache="/cc dir"), "/tmp/rt-1")
    assert "docker run --rm" in s["run"] and "img:tag" in s["run"]
    assert "CARGO_NET_OFFLINE=true" in s["run"]
    assert "'/cc dir'" in s["run"] and ":/cargo-cache" in s["run"] and "CARGO_HOME=/cargo-cache" in s["run"]
    assert "setvars.sh" in s["run"] and "chown -R" in s["run"]
    assert "/dev/dri" not in s["run"]
    assert "rm -rf /tmp/rt-1" == s["clean"] and "tar -xf -" in s["ship"]

    d = remote_test.compose(_args(image="img:tag"), "/tmp/rt-1")
    assert "$HOME/.laiath-linux-build-cargo" in d["run"]
    g = remote_test.compose(_args(image="img:tag", gpu=True, online=True), "/tmp/rt-1")
    assert "/dev/dri" in g["run"] and "CARGO_NET_OFFLINE" not in g["run"]

    b = remote_test.compose(_args(cmd=["a && b"]), "/tmp/rt-1")  # no image: box shell, offline env, shell string kept
    assert "docker" not in b["run"] and "CARGO_NET_OFFLINE=true" in b["run"] and "a && b" in b["run"]
    assert "cd /tmp/rt-1/laiath" in b["run"]
    # non-login ssh shell: env.sh and rustup's cargo dir come before the cd (exit 127 `cargo: command not found`)
    assert b["run"].index('export PATH="$HOME/.cargo/bin:$PATH"') < b["run"].index("cd /tmp/rt-1/laiath")
    assert "[ -f ~/.config/laiath/env.sh ] && . ~/.config/laiath/env.sh;" in b["run"]
    o = remote_test.compose(_args(cmd=["true"], online=True), "/tmp/rt-1")
    assert "CARGO_NET_OFFLINE" not in o["run"] and '$HOME/.cargo/bin' in o["run"]


def test_rc_and_header(tmp_path, monkeypatch, capsys):
    repo = _fake_repo(tmp_path)
    calls: list[str] = []

    def fake_ship(argv, repo_, names):
        calls.append("ship")
        return 0

    def fake_ssh(argv):
        calls.append("run" if len(calls) == 1 else "clean")
        return 7 if len(calls) == 2 else 0

    monkeypatch.setattr(remote_test, "_ship", fake_ship)
    monkeypatch.setattr(remote_test, "_ssh", fake_ssh)
    rc = remote_test.main(["--box", "u@h", "--", "cargo", "test"], repo=repo)
    out = capsys.readouterr().out
    assert rc == 7 and calls == ["ship", "run", "clean"]
    assert re.match(r"REMOTE-TEST box=u@h image=none tree=[0-9a-f]{12} side=1\n", out)

    calls.clear()
    monkeypatch.setattr(remote_test, "_ship", lambda *a: 255)
    rc = remote_test.main(["--box", "u@h", "--image", "i", "--", "true"], repo=repo)
    out = capsys.readouterr().out
    assert rc == 255 and "REMOTE-TEST-ERROR ship" in out and "image=i" in out

    # --dry-run: header, the three ssh lines and the tar list; runs nothing
    monkeypatch.setattr(remote_test, "_ssh", lambda a: pytest.fail("dry-run must not run ssh"))
    rc = remote_test.main(["--box", "u@h", "--dry-run", "--", "true"], repo=repo)
    out = capsys.readouterr().out
    assert rc == 0 and out.startswith("REMOTE-TEST box=u@h")
    assert "TAR data/side.yaml" in out and "SSH-RUN" in out and "target/" not in out


# ---- --container / --sync (d-q4m-s1-container-exec) ----

SHA = "a" * 40
BOX = ["--box", "usr@192.0.2.11", "--container", "laiath-test-container"]


def test_compose_container():
    s = remote_test.compose(_args(container="laiath-test-container", cmd=["cargo test && echo ok"]), "")
    # serialized: concurrent ships into /work race tar's unlink+create (`Cannot open: File exists`)
    assert s["ship"].startswith("docker exec -i laiath-test-container flock /tmp/laiath-remote-test-ship.lock bash -c ")
    # staged ship: tar into a stage under /work, then rename only changed files (no in-place tar over /work)
    assert "tar -xf - -C /work" not in s["ship"] and "mv -fT" in s["ship"] and "D=/work" in s["ship"]
    assert ".laiath-ship." in s["ship"] and "tar -m -xf -" in s["ship"]
    assert s["run"].startswith("docker exec -i -w /work laiath-test-container bash -lc ")
    assert "~/.config/laiath/env.sh" in s["run"] and "cd /work && cargo test && echo ok" in s["run"]
    assert s["clean"] == "" and "docker run" not in s["run"]


@pytest.mark.parametrize("extra", [["--image", "i"], ["--gpu"], ["--cache", "/c"], ["--online"]])
def test_container_refuses_image_gpu_cache_online(extra, capsys):
    with pytest.raises(SystemExit) as e:
        remote_test.main(BOX + extra + ["--", "true"])
    assert e.value.code == 2 and "--container excludes" in capsys.readouterr().err


def test_container_needs_value(capsys):
    with pytest.raises(SystemExit) as e:
        remote_test.main(["--box", "u@h", "--container"])
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        remote_test.main(["--box", "u@h", "--container", " ", "--", "true"])
    assert e.value.code == 2
    with pytest.raises(SystemExit) as e:
        remote_test.main(["--box", "u@h", "--sync", "--", "true"])
    assert e.value.code == 2


def _stub_git(monkeypatch, files):
    monkeypatch.setattr(remote_test, "_git_ls", lambda repo: list(files))
    monkeypatch.setattr(remote_test, "_index_blobs", lambda repo, names: {})  # fake repo: no git index


def test_container_tar_list_roots_and_task_dir(tmp_path, monkeypatch):
    for rel in ("laiath/src/lib.rs", "laiath/target/x.o", "workloads/w.py", "docs/a.md", ".laiath/scripts/s.py",
                ".laiath/tasks/t/validation-testset.yaml", ".laiath/tasks/t/scratch/f.txt", "skills/a.md"):
        _w(tmp_path, rel)
    _stub_git(monkeypatch, ["laiath/src/lib.rs", "laiath/target/x.o", "workloads/w.py", "docs/a.md",
                            ".laiath/scripts/s.py", "skills/a.md", "tools/gone.py"])
    names = remote_test.container_tar_list(tmp_path, ".laiath/tasks/t")
    assert names == sorted(set(names))
    assert "laiath/src/lib.rs" in names and "workloads/w.py" in names and "skills/a.md" in names
    assert ".laiath/scripts/s.py" in names
    assert ".laiath/tasks/t/validation-testset.yaml" in names and ".laiath/tasks/t/scratch/f.txt" in names
    assert "laiath/target/x.o" not in names and "docs/a.md" not in names and "tools/gone.py" not in names
    with pytest.raises(ValueError):
        remote_test.container_tar_list(tmp_path, "../outside")


def test_task_dir_through_tasks_symlink(tmp_path, monkeypatch):
    """A linked worktree's `.laiath/tasks` is a symlink to the main checkout's task store: the task files ship under
    their repo-relative names; any other link out of the repo is still refused."""
    repo, store = tmp_path / "wt", tmp_path / "main-tasks"
    _w(store, "t/validation-testset.yaml")
    _w(store, "t/scenarios/a.sh")
    _w(tmp_path, "elsewhere/x.txt")
    (repo / ".laiath").mkdir(parents=True)
    try:
        os.symlink(store, repo / ".laiath" / "tasks", target_is_directory=True)
        os.symlink(tmp_path / "elsewhere", repo / "other", target_is_directory=True)
    except OSError as e:
        pytest.skip(f"no symlink support: {e}")
    _stub_git(monkeypatch, [])
    names = remote_test.container_tar_list(repo, ".laiath/tasks/t")
    assert ".laiath/tasks/t/validation-testset.yaml" in names and ".laiath/tasks/t/scenarios/a.sh" in names
    assert remote_test.task_dir_path(repo, ".laiath/tasks/t") == repo.resolve() / ".laiath" / "tasks" / "t"
    for bad in ("other", ".laiath/tasks/../../other", ".laiath/tasks/../../../elsewhere"):
        with pytest.raises(ValueError):
            remote_test.task_dir_path(repo, bad)


def test_task_dir_lock_files_not_shipped(tmp_path, monkeypatch):
    """HG-012: host OS lock files of the task dir never ship (a held one is unreadable on Windows: the box join's
    sync held `.box-sync.<box>.lock` and the ship died `[Errno 13]`); base mode filters the same way."""
    for rel in (".laiath/tasks/t/validation-testset.yaml", ".laiath/tasks/t/.box-sync.box2.lock",
                ".laiath/tasks/t/sweep-state.lock", ".laiath/tasks/t/runs/x.log"):
        _w(tmp_path, rel)
    _stub_git(monkeypatch, [])
    names = remote_test.container_tar_list(tmp_path, ".laiath/tasks/t")
    assert ".laiath/tasks/t/validation-testset.yaml" in names and ".laiath/tasks/t/runs/x.log" in names
    assert not [n for n in names if n.endswith(".lock")], names
    monkeypatch.setattr(remote_test, "_commit_entries", lambda repo, c: {})
    bnames, _e = remote_test.container_tar_list_base(tmp_path, "c" * 40, ".laiath/tasks/t")
    assert ".laiath/tasks/t/validation-testset.yaml" in bnames
    assert not [n for n in bnames if n.endswith(".lock")], bnames


def test_container_dry_run(tmp_path, monkeypatch, capsys):
    _w(tmp_path, "laiath/src/lib.rs")
    _stub_git(monkeypatch, ["laiath/src/lib.rs"])
    monkeypatch.setattr(remote_test, "_ssh", lambda a: pytest.fail("dry-run must not run ssh"))
    rc = remote_test.main(BOX + ["--dry-run", "--", "true"], repo=tmp_path, env={})
    out = capsys.readouterr().out
    assert rc == 0
    assert re.match(r"REMOTE-TEST box=usr@192\.0\.2\.11 container=laiath-test-container tree=[0-9a-f]{12}\n", out)
    assert "docker exec -i laiath-test-container flock /tmp/laiath-remote-test-ship.lock bash -c " in out
    assert "TAR laiath/src/lib.rs" in out
    assert "SSH-CLEAN" not in out


def test_container_run_rc_passthrough(tmp_path, monkeypatch, capsys):
    _w(tmp_path, "laiath/src/lib.rs")
    _stub_git(monkeypatch, ["laiath/src/lib.rs"])
    calls = []
    monkeypatch.setattr(remote_test, "_ship", lambda *a: calls.append("ship") or 0)
    monkeypatch.setattr(remote_test, "_ssh", lambda a: calls.append("run") or 7)
    assert remote_test.main(BOX + ["--", "true"], repo=tmp_path, env={}) == 7
    assert calls == ["ship", "run"]  # additive: no clean step


def _sync_env(**kw):
    env = {"LAIATH_SYNC_COMMIT": SHA, "LAIATH_CASE_CMD": "echo hi", "LAIATH_TASK_DIR": ".laiath/tasks/t"}
    env.update(kw)
    return env


def test_sync_prints_synced_and_exec(tmp_path, monkeypatch, capsys):
    _w(tmp_path, "laiath/src/lib.rs")
    _stub_git(monkeypatch, ["laiath/src/lib.rs"])
    monkeypatch.setattr(remote_test, "_sync_check", lambda repo, commit, env=None: "")
    monkeypatch.setattr(remote_test, "_sync_blobs", lambda *a, **k: {})
    monkeypatch.setattr(remote_test, "_ship", lambda *a: 0)
    monkeypatch.setattr(remote_test, "_ssh", lambda a: pytest.fail("sync must not run the command"))
    rc = remote_test.main(BOX + ["--sync"], repo=tmp_path, env=_sync_env())
    lines = capsys.readouterr().out.splitlines()
    assert rc == 0 and f"SYNCED {SHA}" in lines and "EXEC cd '/work' && echo hi" in lines


def test_sync_refuses_dirty_tree_and_wrong_head(tmp_path, monkeypatch, capsys):
    import subprocess
    run = lambda *c: subprocess.run(["git", "-C", str(tmp_path), *c], check=True, capture_output=True, text=True)
    run("init", "-q")
    run("config", "user.email", "t@t")
    run("config", "user.name", "t")
    _w(tmp_path, "laiath/src/lib.rs", "a")
    run("add", ".")
    run("commit", "-qm", "c")
    head = run("rev-parse", "HEAD").stdout.strip()
    monkeypatch.setattr(remote_test, "_ship", lambda *a: pytest.fail("refused sync must not ship"))
    assert remote_test._sync_check(tmp_path, head) == ""
    assert remote_test._sync_check(tmp_path, SHA).startswith("commit-unknown")
    assert remote_test._sync_check(tmp_path, "") == "commit-missing"
    assert remote_test._sync_check(tmp_path, head, {"LAIATH_SYNC_TREE": "base"}) == ""  # base == shipped tree
    _w(tmp_path, "notes.md", "dirty outside the shipped roots")  # tracked, never shipped: not a refusal
    run("add", "notes.md")
    run("commit", "-qm", "n")
    head = run("rev-parse", "HEAD").stdout.strip()
    _w(tmp_path, "notes.md", "edited")
    assert remote_test._sync_check(tmp_path, head) == ""
    _w(tmp_path, "laiath/src/lib.rs", "dirty")
    assert remote_test._sync_check(tmp_path, head).startswith("tree-dirty: laiath/src/lib.rs")
    rc = remote_test.main(BOX + ["--sync"], repo=tmp_path, env=_sync_env(LAIATH_SYNC_COMMIT=head))
    cap = capsys.readouterr()
    assert rc == 1 and "tree-dirty" in cap.err and "SYNCED" not in cap.out


def test_sync_accepts_snapshot_commit_of_dirty_tree(tmp_path):
    """A staged or unstaged edit under the shipped roots syncs when LAIATH_SYNC_COMMIT is a snapshot commit of the
    working tree (validation_status `_snapshot_commit`, parent HEAD): the shipped content equals that commit. HEAD
    itself is then refused (12-05-qwen4-35b-a3b-s1-quality probe: infra:sync-failed on a staged WP-REFSEQ edit)."""
    import subprocess
    run = lambda *c: subprocess.run(["git", "-C", str(tmp_path), *c], check=True, capture_output=True, text=True)
    run("init", "-q")
    run("config", "user.email", "t@t")
    run("config", "user.name", "t")
    _w(tmp_path, "workloads/me.py", "a")
    _w(tmp_path, "laiath/src/lib.rs", "a")
    run("add", ".")
    run("commit", "-qm", "c")
    head = run("rev-parse", "HEAD").stdout.strip()
    _w(tmp_path, "workloads/me.py", "staged")
    run("add", "workloads/me.py")
    _w(tmp_path, "laiath/src/lib.rs", "unstaged")
    assert remote_test._sync_check(tmp_path, head).startswith("tree-dirty")
    tree = subprocess.run(["git", "-C", str(tmp_path), "write-tree"], check=True, capture_output=True,
                          text=True).stdout.strip()
    stale = run("commit-tree", tree, "-p", "HEAD", "-m", "s").stdout.strip()  # index only: misses lib.rs
    assert remote_test._sync_check(tmp_path, stale).startswith("tree-dirty: laiath/src/lib.rs")
    run("add", "-A")
    tree = run("write-tree").stdout.strip()
    snap = run("commit-tree", tree, "-p", "HEAD", "-m", "s").stdout.strip()
    assert remote_test._sync_check(tmp_path, snap) == ""


def _bash() -> str | None:
    import shutil
    b = shutil.which("bash")
    if not b:
        return None
    import subprocess
    probe = subprocess.run([b, "-c", "command -v mktemp find xargs cmp mv tar"], capture_output=True)
    return b if probe.returncode == 0 and len(probe.stdout.split()) == 6 else None


def test_container_ship_script_is_staged_and_rename_only(tmp_path):
    """Run CONTAINER_SHIP_SH against a fake /work: changed files arrive by rename (a reader's open handle keeps the
    old inode intact), unchanged files keep their inode, new dirs and files appear, nothing is deleted, no stage is
    left behind (the P01 truncated-schema.rs race: tar rewrote files in place under a running cargo build)."""
    import io
    import os
    import subprocess
    import tarfile
    bash = _bash()
    if bash is None:
        pytest.skip("bash with mktemp/find/xargs/cmp/mv/tar not available")
    work = tmp_path / "work"
    _w(work, "laiath/same.rs", "same\n")
    _w(work, "laiath/changed.rs", "old\n")
    _w(work, "laiath/kept_only_remote.rs", "keep\n")
    same_ino = os.stat(work / "laiath/same.rs").st_ino
    # an open reader, like cargo mid-read (POSIX only: Windows refuses a rename over an open file)
    reader = open(work / "laiath/changed.rs", "rb") if os.name != "nt" else io.BytesIO(b"old\n")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in (("laiath/same.rs", b"same\n"), ("laiath/changed.rs", b"new\n"),
                           ("laiath/sub/dir/new.rs", b"fresh\n")):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(data))
        tf.addfile(tarfile.TarInfo(remote_test.SHIP_COMPLETE))
    work_posix = work.as_posix()
    if os.name == "nt" and re.match(r"^[A-Za-z]:/", work_posix):  # Git Bash path form
        work_posix = "/" + work_posix[0].lower() + work_posix[2:]
    script = "set -eo pipefail; " + remote_test._ship_body(work_posix)
    p = subprocess.run([bash, "-c", script], input=buf.getvalue(), capture_output=True)
    try:
        assert p.returncode == 0, p.stderr.decode("utf-8", "replace")
        assert reader.read() == b"old\n"  # the reader never sees a truncated or mixed file
    finally:
        reader.close()
    assert (work / "laiath/changed.rs").read_bytes() == b"new\n"
    assert (work / "laiath/sub/dir/new.rs").read_bytes() == b"fresh\n"
    assert (work / "laiath/kept_only_remote.rs").read_text(encoding="utf-8") == "keep\n"  # additive
    if os.name != "nt":  # inode numbers are not stable through Git Bash on Windows
        assert os.stat(work / "laiath/same.rs").st_ino == same_ino  # unchanged: not rewritten
    assert not [d for d in work.iterdir() if d.name.startswith(".laiath-ship.")]


# ---- ship_script (remote mtime, stamp, manifest delete, future-mtime cleanup; WP1a2) ----

def _ship_bash() -> str | None:
    import shutil
    import subprocess
    b = shutil.which("bash")
    if not b:
        return None
    probe = subprocess.run([b, "-c", "command -v mktemp find xargs cmp mv tar comm sort date"], capture_output=True)
    return b if probe.returncode == 0 and len(probe.stdout.split()) == 9 else None


def _need_bash() -> str:
    b = _ship_bash()
    if b is None:
        pytest.skip("bash with mktemp/find/xargs/cmp/mv/tar/comm/sort/date not available")
    return b


def _posix(p: Path) -> str:
    import os
    s = p.as_posix()
    if os.name == "nt" and re.match(r"^[A-Za-z]:/", s):  # Git Bash path form
        s = "/" + s[0].lower() + s[2:]
    return s


def _tar_bytes(members: dict, mtime: int = 1000) -> bytes:
    import io
    import tarfile
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            ti.mode = 0o644
            ti.mtime = mtime
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def _run_ship(bash, script, data, cwd=None):
    import subprocess
    return subprocess.run([bash, "-c", script], input=data, capture_output=True, cwd=cwd)


def _stamp_runner(bash):
    import subprocess

    def run(cmd):
        p = subprocess.run([bash, "-c", cmd], capture_output=True, text=True)
        return p.returncode, p.stdout
    return run


def test_container_ship_sh_is_ship_script_default():
    assert remote_test.CONTAINER_SHIP_SH == remote_test.ship_script(remote_test.CONTAINER_WORKDIR, complete=True,
                                                                    prune=True)
    assert "-m -xf -" in remote_test.CONTAINER_SHIP_SH and ".synced_commit.prev" not in remote_test.CONTAINER_SHIP_SH


def test_ship_script_lands_remote_mtime(tmp_path):
    import os
    import time
    bash = _need_bash()
    work = tmp_path / "work"
    _w(work, "laiath/same.rs", "same\n")
    (work / "laiath/same.rs").write_bytes(b"same\n")  # byte-equal to the tar member (write_text gives CRLF on Windows)
    os.utime(work / "laiath/same.rs", (5000, 5000))
    script = remote_test.ship_script(_posix(work))
    p = _run_ship(bash, script, _tar_bytes({"laiath/new.rs": b"n\n", "laiath/same.rs": b"same\n"}))
    assert p.returncode == 0, p.stderr.decode("utf-8", "replace")
    assert abs(os.stat(work / "laiath/new.rs").st_mtime - time.time()) < 300  # remote clock, not the tar's 1000
    assert int(os.stat(work / "laiath/same.rs").st_mtime) == 5000  # unchanged file not touched
    assert p.stdout.decode().splitlines()[-1].startswith("SHIP-DIR ")


def test_ship_script_writes_stamp_and_manifest_delete(tmp_path):
    bash = _need_bash()
    work = tmp_path / "work"
    work.mkdir()
    s1 = remote_test.ship_script(_posix(work), stamp_sha=SHA, manifest=True)
    p = _run_ship(bash, s1, _tar_bytes({"a.txt": b"a", "b.txt": b"b", "d/c.txt": b"c"}))
    assert p.returncode == 0, p.stderr.decode("utf-8", "replace")
    assert (work / ".synced_commit").read_text().strip() == SHA
    assert (work / ".synced_manifest").read_text().split() == ["a.txt", "b.txt", "d/c.txt"]
    _w(work, "laiath/target/keep.o", "cache")  # unlisted: never deleted
    sha2 = "b" * 40
    p = _run_ship(bash, remote_test.ship_script(_posix(work), stamp_sha=sha2, manifest=True),
                  _tar_bytes({"a.txt": b"a2"}))
    assert p.returncode == 0, p.stderr.decode("utf-8", "replace")
    assert (work / "a.txt").read_text() == "a2"
    assert not (work / "b.txt").exists() and not (work / "d/c.txt").exists()
    assert (work / "d").is_dir() and (work / "laiath/target/keep.o").exists()
    assert (work / ".synced_commit").read_text().strip() == sha2
    assert (work / ".synced_manifest").read_text().split() == ["a.txt"]
    assert not [d for d in work.iterdir() if d.name.startswith(".laiath-ship.")]
    # a manifest name that climbs out of the tree is refused, nothing outside is removed
    (tmp_path / "victim.txt").write_text("v")
    (work / ".synced_manifest").write_text("a.txt\n../victim.txt\n")
    p = _run_ship(bash, remote_test.ship_script(_posix(work), manifest=True), _tar_bytes({"a.txt": b"a2"}))
    assert p.returncode == 1 and (tmp_path / "victim.txt").exists()


def test_container_sync_prints_stamp(tmp_path, monkeypatch, capsys):
    _w(tmp_path, "laiath/src/lib.rs")
    _stub_git(monkeypatch, ["laiath/src/lib.rs"])
    monkeypatch.setattr(remote_test, "_sync_check", lambda repo, commit, env=None: "")
    seen = []
    monkeypatch.setattr(remote_test, "_sync_blobs", lambda *a, **k: {})
    monkeypatch.setattr(remote_test, "_ship", lambda argv, *a: seen.append(argv) or 0)
    monkeypatch.setattr(remote_test, "_ssh", lambda a: pytest.fail("sync must not run the command"))
    rc = remote_test.main(BOX + ["--sync"], repo=tmp_path, env=_sync_env())
    lines = capsys.readouterr().out.splitlines()
    assert rc == 0
    i = lines.index(f"SYNCED {SHA}")
    assert lines[i + 1].startswith("EXEC ") and lines[i + 2] == "STAMP /work/.synced_commit"
    assert SHA in seen[0][-1] and ".synced_commit.tmp" in seen[0][-1]  # the sync ship writes the stamp


def test_container_exec_ship_invalidates_stamp(tmp_path):
    import os
    bash = _need_bash()
    work = tmp_path / "work"
    _w(work, "a.txt", "old")
    _w(work, ".synced_commit", SHA + "\n")
    script = remote_test.ship_script(_posix(work))
    # a ship that changes a file removes the stamp (the after-check then reads missing)
    p = _run_ship(bash, script, _tar_bytes({"a.txt": b"new"}))
    assert p.returncode == 0 and not (work / ".synced_commit").exists()
    # a no-change ship leaves the stamp's content and mtime untouched
    _w(work, ".synced_commit", SHA + "\n")
    os.utime(work / ".synced_commit", (7000, 7000))
    p = _run_ship(bash, script, _tar_bytes({"a.txt": b"new"}))
    assert p.returncode == 0
    assert (work / ".synced_commit").read_text() == SHA + "\n"
    assert int(os.stat(work / ".synced_commit").st_mtime) == 7000
    # a never-stamped tree: exit 0, no stamp and no .prev created
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    p = _run_ship(bash, remote_test.ship_script(_posix(fresh)), _tar_bytes({"a.txt": b"x"}))
    assert p.returncode == 0
    assert not (fresh / ".synced_commit").exists() and not (fresh / ".synced_commit.prev").exists()


def test_ship_script_failed_ship_clears_stamp(tmp_path):
    from remote_guard import check_stamp
    bash = _need_bash()
    work = tmp_path / "work"
    _w(work, "a.txt", "old")
    _w(work, ".synced_commit", SHA + "\n")
    run = _stamp_runner(bash)
    stamp = _posix(work / ".synced_commit")
    script = remote_test.ship_script(_posix(work), stamp_sha="c" * 40)
    # tar truncated before any member moved: tree unchanged, stamp X kept
    data = _tar_bytes({"a.txt": b"new" * 1000, "b.txt": b"b" * 4000})
    p = _run_ship(bash, script, data[:1200])
    assert p.returncode != 0
    assert (work / "a.txt").read_text() == "old" and (work / ".synced_commit").read_text().strip() == SHA
    assert check_stamp(run, stamp, SHA)[0] == "ok"
    # mv -fT onto a directory fails after the first change: no stamp is left
    (work / "dd").mkdir()
    p = _run_ship(bash, script, _tar_bytes({"a.txt": b"new", "dd": b"file over dir"}))
    assert p.returncode != 0 and not (work / ".synced_commit").exists()
    assert check_stamp(run, stamp, SHA)[0] == "missing" and check_stamp(run, stamp, "c" * 40)[0] == "missing"


def test_ship_script_clears_future_mtime_target(tmp_path):
    import os
    import time
    bash = _need_bash()
    work = tmp_path / "work"
    _w(work, "laiath/target/fut.o", "f")
    _w(work, "laiath/target/ok.o", "f")
    _w(work, "outside.txt", "o")
    future = time.time() + 3600
    os.utime(work / "laiath/target/fut.o", (future, future))
    os.utime(work / "outside.txt", (future, future))
    p = _run_ship(bash, remote_test.ship_script(_posix(work)), _tar_bytes({"a.txt": b"a"}))
    out = p.stdout.decode()
    assert p.returncode == 0, p.stderr.decode("utf-8", "replace")
    assert "FUTURE-MTIME removed n=1 first=laiath/target/fut.o outside=1" in out
    assert not (work / "laiath/target/fut.o").exists()
    assert (work / "laiath/target/ok.o").exists() and (work / "outside.txt").exists()


def test_ship_script_dot_workdir(tmp_path):
    bash = _need_bash()
    dest = tmp_path / "dest"
    dest.mkdir()
    p = _run_ship(bash, remote_test.ship_script(".", stamp_sha=SHA, manifest=True),
                  _tar_bytes({"x/y.txt": b"y"}), cwd=str(dest))
    assert p.returncode == 0, p.stderr.decode("utf-8", "replace")
    assert (dest / "x/y.txt").read_bytes() == b"y"
    assert (dest / ".synced_manifest").read_text().split() == ["x/y.txt"]
    assert (dest / ".synced_commit").read_text().strip() == SHA
    assert p.stdout.decode().splitlines()[-1] == f"SHIP-DIR {_posix(dest)}"


def test_ship_script_ship_id_rules(tmp_path):
    import os
    import time
    bash = _need_bash()
    work = tmp_path / "work"
    work.mkdir()
    ship = work / ".synced_ship"
    stamp = work / ".synced_commit"
    tar1 = _tar_bytes({"a.txt": b"a", "b.txt": b"b"})

    def go(sha, data):
        p = _run_ship(bash, remote_test.ship_script(_posix(work), stamp_sha=sha), data)
        assert p.returncode == 0, p.stderr.decode("utf-8", "replace")

    go(SHA, tar1)
    a = ship.read_text()
    assert re.match(r"^\d+-[A-Za-z0-9]{6}\n$", a)
    os.utime(ship, (7000, 7000))
    go(SHA, tar1)  # no-op ship keeps the id (content and mtime)
    assert ship.read_text() == a and int(os.stat(ship).st_mtime) == 7000
    go(SHA, _tar_bytes({"a.txt": b"a2", "b.txt": b"b"}))
    b = ship.read_text()
    assert b != a and stamp.read_text().strip() == SHA
    # exec ship with a change removes both files
    p = _run_ship(bash, remote_test.ship_script(_posix(work)), _tar_bytes({"a.txt": b"a3"}))
    assert p.returncode == 0 and not ship.exists() and not stamp.exists()
    # truncated tar before any move keeps the id
    go(SHA, tar1)
    c = ship.read_text()
    data = _tar_bytes({"a.txt": b"new" * 1000, "b.txt": b"b" * 4000})
    p = _run_ship(bash, remote_test.ship_script(_posix(work), stamp_sha="c" * 40), data[:1200])
    assert p.returncode != 0 and ship.read_text() == c
    # RT-51: removing a future-mtime target file alone is a change
    _w(work, "laiath/target/fut.o", "f")
    future = time.time() + 3600
    os.utime(work / "laiath/target/fut.o", (future, future))
    go(SHA, tar1)
    assert not (work / "laiath/target/fut.o").exists() and ship.read_text() != c


def test_ship_script_reship_xyx_detected(tmp_path):
    import subprocess
    from remote_guard import check_stamp, check_stamp_ship
    bash = _need_bash()
    W = tmp_path / "work"
    W.mkdir()
    X, Y = "a" * 40, "b" * 40

    def run_local(cmd):
        p = subprocess.run([bash, "-c", cmd], capture_output=True, text=True)
        return p.returncode, p.stdout + p.stderr

    def go(sha, data):
        p = _run_ship(bash, remote_test.ship_script(_posix(W), stamp_sha=sha, manifest=True), data)
        assert p.returncode == 0, p.stderr.decode("utf-8", "replace")

    t_x = _tar_bytes({"a.txt": b"x"})
    t_y = _tar_bytes({"a.txt": b"y"})
    sp = _posix(W / ".synced_commit")
    go(X, t_x)
    _, _, a = check_stamp_ship(run_local, sp, X)
    assert a
    go(Y, t_y)
    go(X, t_x)
    assert check_stamp(run_local, sp, X) == ("ok", X)  # the sha-only check misses it
    v, _, now = check_stamp_ship(run_local, sp, X, want_ship=a, compare_ship=True)
    assert v == "reshipped" and re.match(r"^\d+-[A-Za-z0-9]{6}$", now)
    go(X, t_x)  # no-op ship
    assert check_stamp_ship(run_local, sp, X, want_ship=now, compare_ship=True)[0] == "ok"


def test_ssh_forwards_piped_stdin_only(monkeypatch):
    """The machine-liveness sampler pipes its probe payload on stdin through the exec wrapper: a piped stdin reaches
    ssh, a terminal stays DEVNULL."""
    import subprocess

    seen: list = []

    class _Done:
        returncode = 0

    monkeypatch.setattr(remote_test.subprocess, "run", lambda argv, stdin=None: seen.append(stdin) or _Done())

    class _Stdin:
        def __init__(self, tty):
            self._tty = tty

        def isatty(self):
            return self._tty

    monkeypatch.setattr(remote_test.sys, "stdin", _Stdin(False))
    assert remote_test._ssh(["ssh", "h", "true"]) == 0
    monkeypatch.setattr(remote_test.sys, "stdin", _Stdin(True))
    assert remote_test._ssh(["ssh", "h", "true"]) == 0
    assert seen == [None, subprocess.DEVNULL]


# ---- --workdir (bare box, WP-BOXSYNC, RT-20..RT-24) ----

WBOX = ["--box", "ops@192.0.2.12", "--workdir", "/home/user/laiath-s1q"]


def test_compose_workdir():
    s = remote_test.compose(_args(workdir="/home/user/laiath-s1q", cmd=["cargo test && echo ok"]), "")
    assert s["ship"].startswith("bash -c ") and "docker" not in s["ship"] + s["run"]
    assert "mkdir -p \"$D\"" in s["ship"] and "mv -fT" in s["ship"] and ".laiath-remote-workdir" in s["ship"]
    assert s["ship"].index('mkdir -p "$D"') < s["ship"].index("mktemp -d")
    assert s["run"].startswith("bash -lc ") and "/opt/intel/oneapi/setvars.sh" in s["run"]
    assert "~/.config/laiath/env.sh" in s["run"] and ".cargo/bin" in s["run"] and "CARGO_NET_OFFLINE=true" in s["run"]
    assert 'cd "$D" && cargo test && echo ok' in s["run"] and s["clean"] == ""
    h = remote_test.compose(_args(workdir="$HOME/laiath", cmd=["true"]), "")
    assert 'D="$HOME/laiath"' in h["ship"]


def test_join_cmd_env_prefix_before_one_line():
    # HG-007 follow-up: a gpu0 wrapper `... -- env ZE_AFFINITY_MASK=0` gets the harness command as ONE quoted token;
    # `env ZE_AFFINITY_MASK=0 'echo a; uname -s'` ran the whole line as a program name (rc 127 on the box)
    line = "echo a; uname -s"
    assert remote_test.join_cmd(["env", "ZE_AFFINITY_MASK=0", line]) == f"{{ export ZE_AFFINITY_MASK=0; {line}\n}}"
    assert remote_test.join_cmd(["A=1", "B=x y", line]) == f"{{ export A=1 B='x y'; {line}\n}}"
    assert remote_test.join_cmd([line]) == line
    # anything else keeps shlex.join (argv form, a lone `env`, a program after the assignments)
    assert remote_test.join_cmd(["cargo", "test", "-p", "x y"]) == "cargo test -p 'x y'"
    assert remote_test.join_cmd(["env", line]) == shlex.join(["env", line])
    assert remote_test.join_cmd(["env", "A=1", "ls", "-l"]) == "env A=1 ls -l"
    s = remote_test.compose(_args(workdir="/w", cmd=["env", "ZE_AFFINITY_MASK=0", "echo $ZE_AFFINITY_MASK"]), "")
    assert 'cd "$D" && { export ZE_AFFINITY_MASK=0; echo $ZE_AFFINITY_MASK\n}' in s["run"]
    # the group is valid shell: a failed cd skips the whole line, so nothing runs without the pin
    if shutil.which("bash"):
        g = remote_test.join_cmd(["env", "ZE_AFFINITY_MASK=0", "echo m=$ZE_AFFINITY_MASK # note"])
        ok = subprocess.run(["bash", "-c", "true && " + g], capture_output=True, text=True)
        assert ok.returncode == 0 and ok.stdout.strip() == "m=0"
        bad = subprocess.run(["bash", "-c", "false && " + g], capture_output=True, text=True)
        assert bad.stdout == ""


@pytest.mark.parametrize("extra", [["--image", "i"], ["--gpu"], ["--cache", "/c"], ["--online"],
                                   ["--container", "c"]])
def test_workdir_refuses_container_flags(extra, capsys):
    with pytest.raises(SystemExit) as e:
        remote_test.main(WBOX + extra + ["--", "true"])
    assert e.value.code == 2 and "--workdir excludes" in capsys.readouterr().err


def test_workdir_dry_run_and_sync(tmp_path, monkeypatch, capsys):
    _w(tmp_path, "laiath/src/lib.rs")
    _stub_git(monkeypatch, ["laiath/src/lib.rs"])
    monkeypatch.setattr(remote_test, "_ssh", lambda a: pytest.fail("must not run the command"))
    assert remote_test.main(WBOX + ["--dry-run", "--", "true"], repo=tmp_path, env={}) == 0
    out = capsys.readouterr().out
    assert "workdir=/home/user/laiath-s1q" in out and "TAR laiath/src/lib.rs" in out and "SSH-CLEAN" not in out
    monkeypatch.setattr(remote_test, "_sync_check", lambda repo, commit, env=None: "")
    monkeypatch.setattr(remote_test, "_sync_blobs", lambda *a, **k: {})
    monkeypatch.setattr(remote_test, "_ship", lambda *a: 0)
    rc = remote_test.main(WBOX + ["--sync"], repo=tmp_path, env=_sync_env())
    lines = capsys.readouterr().out.splitlines()
    assert rc == 0 and f"SYNCED {SHA}" in lines and "EXEC cd '/home/user/laiath-s1q' && echo hi" in lines
    # a $HOME workdir resolves to the box's absolute path in the EXEC line
    monkeypatch.setattr(remote_test, "_remote_home", lambda ssh, box: "/home/user")
    rc = remote_test.main(["--box", "u@h", "--workdir", "$HOME/w", "--sync"], repo=tmp_path, env=_sync_env())
    assert rc == 0 and "EXEC cd '/home/user/w' && echo hi" in capsys.readouterr().out.splitlines()


def test_workdir_undoes_msys_path_conversion(tmp_path, monkeypatch, capsys):
    # Git Bash hands a native python `/home/user/x` as `C:/Program Files/Git/home/user/x` (12-08 s2q V20 remote-stale)
    conv = "C:/Program Files/Git/home/user/laiath-s2q"
    pw = remote_test.posix_workdir
    assert pw(conv, {}, msys_root="C:/Program Files/Git") == "/home/user/laiath-s2q"
    assert pw(conv, {"EXEPATH": "C:\\Program Files\\Git\\bin"}, msys_root="") == "/home/user/laiath-s2q"
    assert pw(conv, {"MSYS_ROOT": "C:/Program Files/Git/"}, msys_root="") == "/home/user/laiath-s2q"
    assert pw("/home/user/x", {}, msys_root="") == "/home/user/x" and pw("$HOME/w", {}, msys_root="") == "$HOME/w"
    assert pw("D:/other/x", {"EXEPATH": "C:\\Program Files\\Git\\bin"}, msys_root="") == "D:/other/x"
    _w(tmp_path, "laiath/src/lib.rs")
    _stub_git(monkeypatch, ["laiath/src/lib.rs"])
    monkeypatch.setattr(remote_test, "_msys_root", lambda: "")
    monkeypatch.setattr(remote_test, "_ssh", lambda a: pytest.fail("must not run the command"))
    env = {"EXEPATH": "C:\\Program Files\\Git\\bin"}
    assert remote_test.main(["--box", "u@h", "--workdir", conv, "--dry-run", "--", "true"], repo=tmp_path, env=env) == 0
    out = capsys.readouterr().out
    assert "workdir=/home/user/laiath-s2q " in out and "C:/" not in out.split("TAR ")[0]
    with pytest.raises(SystemExit) as e:  # a drive path outside the MSYS root is refused, never shipped to $HOME/C:/
        remote_test.main(["--box", "u@h", "--workdir", "D:/x", "--dry-run", "--", "true"], repo=tmp_path, env=env)
    assert e.value.code == 2 and "windows-path-workdir" in capsys.readouterr().err


def test_workdir_run_passthrough(tmp_path, monkeypatch):
    _w(tmp_path, "laiath/src/lib.rs")
    _stub_git(monkeypatch, ["laiath/src/lib.rs"])
    calls = []
    monkeypatch.setattr(remote_test, "_ship", lambda *a: calls.append("ship") or 0)
    monkeypatch.setattr(remote_test, "_ssh", lambda a: calls.append("run") or 5)
    assert remote_test.main(WBOX + ["--", "true"], repo=tmp_path, env={}) == 5
    assert calls == ["ship", "run"]


def test_workdir_ship_script_refuses_overwrite_and_marks(tmp_path):
    import io
    import subprocess
    import tarfile
    bash = _bash()
    if bash is None:
        pytest.skip("bash with mktemp/find/xargs/cmp/mv/tar not available")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        ti = tarfile.TarInfo("laiath/a.rs")
        ti.size = 2
        tf.addfile(ti, io.BytesIO(b"hi"))
        tf.addfile(tarfile.TarInfo(remote_test.SHIP_COMPLETE))

    def run(d: Path):
        p = d.as_posix()
        if re.match(r"^[A-Za-z]:/", p):
            p = "/" + p[0].lower() + p[2:]
        return subprocess.run([bash, "-c", remote_test.workdir_ship_sh(p)], input=buf.getvalue(),
                              capture_output=True)

    fresh = tmp_path / "fresh"  # missing dir: created, marker written, file shipped
    assert run(fresh).returncode == 0
    assert (fresh / ".laiath-remote-workdir").exists() and (fresh / "laiath/a.rs").read_bytes() == b"hi"
    assert run(fresh).returncode == 0  # re-ship into a marked dir
    stray = tmp_path / "stray"
    _w(stray, "mine.txt")
    p = run(stray)  # non-empty without marker
    assert p.returncode == 1 and b"refusing" in p.stderr and not (stray / "laiath").exists()
    git = tmp_path / "gitdir"
    _w(git, ".git/HEAD")
    _w(git, ".laiath-remote-workdir", "")
    assert run(git).returncode == 1  # .git wins over the marker


def _base_repo(tmp_path):
    import subprocess
    run = lambda *c: subprocess.run(["git", "-C", str(tmp_path), *c], check=True, capture_output=True, text=True)
    run("init", "-q")
    run("config", "user.email", "t@t")
    run("config", "user.name", "t")
    _w(tmp_path, "laiath/src/lib.rs", "a")
    _w(tmp_path, "laiath/src/gone.rs", "g")
    run("add", ".")
    run("commit", "-qm", "c")
    return run("rev-parse", "HEAD").stdout.strip()


def test_sync_base_ships_commit_blobs_on_dirty_tree(tmp_path, capsys):
    head = _base_repo(tmp_path)
    _w(tmp_path, "laiath/src/lib.rs", "dirty")
    _w(tmp_path, "laiath/src/new_only.rs", "n")  # untracked, only in the working tree
    (tmp_path / "laiath/src/gone.rs").unlink()  # deleted in the working tree, present in the commit
    _w(tmp_path, ".laiath/tasks/t/note.md", "task")
    env = _sync_env(LAIATH_SYNC_COMMIT=head, LAIATH_SYNC_TREE="base")
    rc = remote_test.main(WBOX + ["--sync", "--dry-run"], repo=tmp_path, env=env)
    out = capsys.readouterr().out
    tar = [ln[4:] for ln in out.splitlines() if ln.startswith("TAR ")]
    assert rc == 0 and " tree=base" in out
    assert "laiath/src/gone.rs" in tar and "laiath/src/lib.rs" in tar
    assert "laiath/src/new_only.rs" not in tar and ".laiath/tasks/t/note.md" in tar
    names, blobs = remote_test.container_tar_list_base(tmp_path, head, ".laiath/tasks/t")
    assert names == tar and ".laiath/tasks/t/note.md" not in blobs and blobs["laiath/src/lib.rs"][0] == "100644"


def test_platform_profiles_ship_though_ignored(tmp_path, capsys):
    """V21 (2026-12-10): `.laiath/platforms/` is gitignored, so the box had no profile and `roofline_basis.py
    --platform arc-b390-igpu-box51` refused. Every ship (plain, HEAD sync, base sync) carries those files from the
    working tree; they never come from git blobs."""
    head = _base_repo(tmp_path)
    _w(tmp_path, ".gitignore", ".laiath/platforms/\n")
    _w(tmp_path, ".laiath/platforms/box.json", "{}")
    names = remote_test.container_tar_list(tmp_path, ".laiath/tasks/t")
    assert ".laiath/platforms/box.json" in names
    names, blobs = remote_test.container_tar_list_base(tmp_path, head, ".laiath/tasks/t")
    assert ".laiath/platforms/box.json" in names and ".laiath/platforms/box.json" not in blobs
    rc = remote_test.main(WBOX + ["--sync", "--dry-run"], repo=tmp_path,
                          env=_sync_env(LAIATH_SYNC_COMMIT=head, LAIATH_SYNC_TREE="base"))
    assert rc == 0 and "TAR .laiath/platforms/box.json" in capsys.readouterr().out


def test_sync_base_unknown_commit_and_non_base_dirty(tmp_path, capsys):
    head = _base_repo(tmp_path)
    rc = remote_test.main(WBOX + ["--sync", "--dry-run"], repo=tmp_path,
                          env=_sync_env(LAIATH_SYNC_COMMIT=SHA, LAIATH_SYNC_TREE="base"))
    cap = capsys.readouterr()
    assert rc == 1 and "commit-unknown" in cap.err
    _w(tmp_path, "laiath/src/lib.rs", "dirty")
    rc = remote_test.main(WBOX + ["--sync", "--dry-run"], repo=tmp_path, env=_sync_env(LAIATH_SYNC_COMMIT=head))
    cap = capsys.readouterr()
    assert rc == 1 and "tree-dirty" in cap.err


# ---- WP-BOXSYNC-FIX: the ship side writes exactly the tree `SYNCED <sha>` names (RT-51..RT-90) ----

def _wb(root: Path, rel: str, data: bytes) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def _git(root: Path, *c, **k):
    import subprocess
    return subprocess.run(["git", "-C", str(root), *c], check=True, capture_output=True, **k)


def _repo2(tmp_path: Path, link: bool = False):
    """A repo with LF blobs, an exec script, a symlink entry (`link=True`: made with update-index and
    kept as a plain file in the working tree, core.symlinks=false) and `gone.rs`. Returns (root, head sha)."""
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    for k, v in (("user.email", "t@t"), ("user.name", "t"), ("core.autocrlf", "false"), ("core.symlinks", "false")):
        _git(root, "config", k, v)
    _wb(root, "laiath/src/lib.rs", b"a\n")
    _wb(root, "laiath/src/gone.rs", b"g\n")
    _wb(root, "tools/run.sh", b"echo hi\n")
    _git(root, "add", ".")
    _git(root, "update-index", "--chmod=+x", "tools/run.sh")
    if link:
        blob = _git(root, "hash-object", "-w", "--stdin", input=b"lib.rs").stdout.decode().strip()
        _git(root, "update-index", "--add", "--cacheinfo", f"120000,{blob},laiath/src/link")
        _wb(root, "laiath/src/link", b"lib.rs")
    _git(root, "commit", "-qm", "c")
    return root, _git(root, "rev-parse", "HEAD").stdout.decode().strip()


def _fake_ssh(tmp_path: Path, capture: Path | None = None) -> str:
    """An --ssh command: a python script whose last argv is the remote command. It runs `bash -c <cmd>` with the
    stdin it was given (or, with `capture`, writes its stdin to that file and exits 0)."""
    import shlex
    sc = tmp_path / ("cap_ssh.py" if capture else "fake_ssh.py")
    if capture:
        sc.write_text("import sys\nopen(%r, 'wb').write(sys.stdin.buffer.read())\n" % str(capture), encoding="utf-8")
    else:
        sc.write_text("import subprocess, sys\nsys.exit(subprocess.run(['bash', '-c', sys.argv[-1]]).returncode)\n",
                      encoding="utf-8")
    return f"{shlex.quote(Path(sys.executable).as_posix())} {shlex.quote(sc.as_posix())}"


def _sync_main(repo, head, wd, ssh, base=False, extra=(), **env_kw):
    env = _sync_env(LAIATH_SYNC_COMMIT=head, **env_kw)
    if base:
        env["LAIATH_SYNC_TREE"] = "base"
    return remote_test.main(["--box", "u@h", "--ssh", ssh, "--workdir", wd, "--sync", *extra], repo=repo, env=env)


def _tar_c(members: dict, complete: bool = True) -> bytes:
    import io
    import tarfile
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            ti.mode = 0o644
            tf.addfile(ti, io.BytesIO(data))
        if complete:
            tf.addfile(tarfile.TarInfo(remote_test.SHIP_COMPLETE))
    return buf.getvalue()


def _run_body(bash: str, d: Path, data: bytes):
    import subprocess
    return subprocess.run([bash, "-c", "set -eo pipefail; " + remote_test._ship_body(_posix(d))], input=data,
                          capture_output=True)


def test_base_stream_carries_commit_bytes_and_completion_member(tmp_path, capsys):
    """(b) the captured base stream: commit blob bytes (not the dirty working tree), git mode, symlink, a file
    deleted in the working tree, the completion member last. (g2) `--workdir /x/` ships to `/x.base`."""
    import tarfile
    root, head = _repo2(tmp_path, link=True)
    _wb(root, "laiath/src/lib.rs", b"dirty\n")
    (root / "laiath/src/gone.rs").unlink()
    cap = tmp_path / "stream.tar"
    rc = _sync_main(root, head, "/x/", _fake_ssh(tmp_path, cap), base=True)
    out = capsys.readouterr().out.splitlines()
    assert rc == 0 and f"SYNCED {head}" in out and "EXEC cd '/x.base' && echo hi" in out
    with tarfile.open(cap) as tf:
        members = {m.name: m for m in tf.getmembers()}
        assert tf.extractfile(members["laiath/src/lib.rs"]).read() == b"a\n"
        assert members["tools/run.sh"].mode == 0o755
        assert members["laiath/src/link"].type == tarfile.SYMTYPE and members["laiath/src/link"].linkname == "lib.rs"
        assert "laiath/src/gone.rs" in members
        last = tf.getmembers()[-1]
        assert last.name == remote_test.SHIP_COMPLETE and last.size == 0
    rc = _sync_main(root, head, "/x/", "ssh", base=True, extra=["--dry-run"])
    assert rc == 0 and "EXEC cd '/x.base'" in capsys.readouterr().out
    rc = remote_test.main(["--box", "u@h", "--container", "c", "--sync"], repo=root,
                          env=_sync_env(LAIATH_SYNC_COMMIT=head, LAIATH_SYNC_TREE="base"))
    cap2 = capsys.readouterr()
    assert rc == 1 and "base-needs-workdir" in cap2.err and "SYNCED" not in cap2.out  # (g)


def test_base_sync_lands_in_dot_base_dir_head_dir_untouched(tmp_path, capsys):
    """(b2) a real base ship goes to `<wd>.base`, the HEAD dir keeps its content; (c) a HEAD sync with
    core.autocrlf=true ships LF bytes of a CRLF working-tree file; (e) an old untracked task file gets a box-clock
    mtime."""
    import os
    import time
    _need_bash()
    root, head = _repo2(tmp_path)
    ssh = _fake_ssh(tmp_path)
    box = tmp_path / "box"
    _git(root, "config", "core.autocrlf", "true")
    _wb(root, "tools/run.sh", b"echo hi\r\n")  # CRLF working tree, LF blob
    _wb(root, ".laiath/tasks/t/note.md", b"task\n")
    old = time.time() - 3600
    os.utime(root / ".laiath/tasks/t/note.md", (old, old))
    stamp = time.time() - 5
    assert _sync_main(root, head, _posix(box), ssh) == 0
    capsys.readouterr()
    assert (box / "tools/run.sh").read_bytes() == b"echo hi\n"  # (c)
    assert (box / "laiath/src/lib.rs").read_bytes() == b"a\n"
    assert (box / ".laiath/tasks/t/note.md").stat().st_mtime >= stamp  # (e) tar -m
    _wb(root, "laiath/src/lib.rs", b"dirty\n")
    assert _sync_main(root, head, _posix(box), ssh, base=True) == 0
    capsys.readouterr()
    assert (tmp_path / "box.base/laiath/src/lib.rs").read_bytes() == b"a\n"
    assert (box / "laiath/src/lib.rs").read_bytes() == b"a\n"  # the HEAD dir is untouched
    assert (tmp_path / "box.base/laiath/src/gone.rs").exists()


def test_plain_ship_after_sync_keeps_stamp_under_autocrlf(tmp_path, capsys):
    """(c2) a plain (non --sync) `--workdir` ship of a clean CRLF working tree (core.autocrlf=true) after a sync
    ships the index blobs: no file changes, `.synced_commit` stays; a modified file still ships its bytes."""
    _need_bash()
    root, head = _repo2(tmp_path)
    ssh = _fake_ssh(tmp_path)
    box = tmp_path / "box"
    _git(root, "config", "core.autocrlf", "true")
    _wb(root, "tools/run.sh", b"echo hi\r\n")  # CRLF working tree, LF blob, content-equal to the index
    _wb(root, "laiath/src/lib.rs", b"a\r\n")
    assert _sync_main(root, head, _posix(box), ssh) == 0
    capsys.readouterr()
    assert (box / ".synced_commit").read_text().strip() == head
    rc = remote_test.main(["--box", "u@h", "--ssh", ssh, "--workdir", _posix(box), "--", "true"], repo=root, env={})
    capsys.readouterr()
    assert rc == 0 and (box / ".synced_commit").read_text().strip() == head
    assert (box / "tools/run.sh").read_bytes() == b"echo hi\n" and (box / "laiath/src/lib.rs").read_bytes() == b"a\n"
    _wb(root, "laiath/src/lib.rs", b"edit\n")
    rc = remote_test.main(["--box", "u@h", "--ssh", ssh, "--workdir", _posix(box), "--", "true"], repo=root, env={})
    capsys.readouterr()
    assert rc == 0 and (box / "laiath/src/lib.rs").read_bytes() == b"edit\n" and not (box / ".synced_commit").exists()


def test_ship_body_prunes_dropped_names_and_handles_kind_change(tmp_path):
    """(d) ship {a,b,x/y/z,x/w,d}, then {a,x/y,x/w} with x/y now a file and `d` a real directory: b is gone, x/y is a
    file, x/w stays, the listed real dir, an unlisted file and the target dir are kept, the list is updated."""
    bash = _need_bash()
    d = tmp_path / "t"
    d.mkdir()
    first = {f"laiath/{n}": b"1" for n in ("a", "b", "x/y/z", "x/w", "d")}
    p = _run_body(bash, d, _tar_c(first))
    assert p.returncode == 0, p.stderr.decode("utf-8", "replace")
    assert (d / "laiath/x/y/z").exists() and (d / ".laiath-shipped").exists()
    (d / "laiath/d").unlink()
    _wb(d, "laiath/d/keep", b"k")  # a listed name that is now a real dir: never removed
    _wb(d, "laiath/unlisted", b"u")
    second = {f"laiath/{n}": b"2" for n in ("a", "x/y", "x/w")}
    p = _run_body(bash, d, _tar_c(second))
    assert p.returncode == 0, p.stderr.decode("utf-8", "replace")
    assert not (d / "laiath/b").exists() and (d / "laiath/x/y").is_file() and (d / "laiath/x/w").read_bytes() == b"2"
    assert (d / "laiath/d/keep").exists() and (d / "laiath/unlisted").exists() and d.is_dir()
    names = [n for n in (d / ".laiath-shipped").read_bytes().decode().split(chr(0)) if n]
    assert sorted(names) == ["laiath/a", "laiath/x/w", "laiath/x/y"]
    assert not [x for x in d.iterdir() if x.name.startswith(".laiath-ship.")]


def test_ship_body_refuses_incomplete_stream_and_failed_ship_is_never_synced(tmp_path, monkeypatch, capsys):
    """(f2) a stream without the completion member moves nothing (rc 1); (f) a blob that cannot be read fails the
    ship (rc 255, no SYNCED, nothing moved)."""
    bash = _need_bash()
    d = tmp_path / "t"
    d.mkdir()
    p = _run_body(bash, d, _tar_c({"laiath/a": b"1"}, complete=False))
    assert p.returncode != 0 and b"ship incomplete" in p.stderr and not (d / "laiath").exists()
    root, head = _repo2(tmp_path)
    box = tmp_path / "box"
    monkeypatch.setattr(remote_test, "_sync_blobs", lambda *a, **k: {"laiath/src/gone.rs": ("100644", "0" * 40)})
    rc = _sync_main(root, head, _posix(box), _fake_ssh(tmp_path))
    out = capsys.readouterr()
    assert rc == 255 and "SYNCED" not in out.out and "REMOTE-TEST-ERROR ship" in out.err
    assert not (box / "laiath").exists() and not (box / ".laiath-shipped").exists()


def test_header_commit_tree_and_full_sha(tmp_path, monkeypatch, capsys):
    """(h) a sync header carries `commit-tree=`; a short LAIATH_SYNC_COMMIT prints `SYNCED <40 hex>`."""
    root, head = _repo2(tmp_path)
    tree = _git(root, "rev-parse", f"{head}^{{tree}}").stdout.decode().strip()
    assert remote_test.main(WBOX + ["--sync", "--dry-run"], repo=root, env=_sync_env(LAIATH_SYNC_COMMIT=head)) == 0
    out = capsys.readouterr().out
    assert re.search(rf"tree=[0-9a-f]{{12}} commit-tree={tree}\n", out)
    monkeypatch.setattr(remote_test, "_ship", lambda *a: 0)
    rc = remote_test.main(WBOX + ["--sync"], repo=root, env=_sync_env(LAIATH_SYNC_COMMIT=head[:9]))
    assert rc == 0 and f"SYNCED {head}" in capsys.readouterr().out.splitlines()


def test_batch_reader_many_blobs_and_missing_sha(tmp_path, capsys):
    """(i) 3000 blobs through one `cat-file --batch` within 60 s; a missing sha fails the ship with rc 255."""
    import time
    root, head = _repo2(tmp_path)
    # One pack via fast-import: `hash-object -w` writes one loose object per blob (~50 ms each on Windows, ~150 s).
    stream = b"".join(b"blob\nmark :%d\ndata %d\n%s\n" % (i + 1, len(f"blob {i}\n"), f"blob {i}\n".encode())
                      for i in range(3000))
    marks = tmp_path / "marks"
    _git(root, "fast-import", "--quiet", f"--export-marks={marks}", input=stream)
    mk = dict(ln.split() for ln in marks.read_text().splitlines())
    shas = [mk[f":{i + 1}"] for i in range(3000)]
    assert len(shas) == 3000
    t0 = time.time()
    rd = remote_test._BlobReader(root)
    try:
        for i in (0, 1, 2999, 1500):
            assert rd.read(shas[i]) == f"blob {i}\n".encode()
        for i, sha in enumerate(shas):
            assert rd.read(sha) == f"blob {i}\n".encode()
    finally:
        rd.close()
    assert time.time() - t0 < 60
    drain = [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"]
    assert remote_test._ship(drain, root, ["a"], {"a": ("100644", "1" * 40)}) == 255
    assert "missing" in capsys.readouterr().err


def test_container_wrapper_runs_the_one_body_under_flock():
    """(j) both wrappers carry the one ship body."""
    assert remote_test._ship_body("/work") in remote_test.CONTAINER_SHIP_SH
    assert remote_test._ship_body("/home/user/w") in remote_test.workdir_ship_sh("/home/user/w")
    s = remote_test.compose(_args(container="c", cmd=["true"]), "")
    assert f"flock {remote_test.CONTAINER_SHIP_LOCK} bash -c " in s["ship"]


def test_sync_check_snapshot_untracked_names(tmp_path):
    """(l) a `git add -A` temp-index snapshot of a tree with an untracked file and an untracked nested repo under
    laiath/ is clean; editing the untracked file after the snapshot is tree-dirty."""
    import os
    import subprocess
    root, head = _repo2(tmp_path)
    _wb(root, "laiath/u.rs", b"untracked\n")
    nested = root / "laiath/nested"
    nested.mkdir()
    subprocess.run(["git", "-C", str(nested), "init", "-q"], check=True, capture_output=True)
    _wb(nested, "f.txt", b"n\n")
    subprocess.run(["git", "-C", str(nested), "add", "."], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(nested), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "n"],
                   check=True, capture_output=True)
    env = dict(os.environ, GIT_INDEX_FILE=str(tmp_path / "snap.index"))
    run = lambda *c: subprocess.run(["git", "-C", str(root), *c], check=True, capture_output=True, env=env,
                                    text=True).stdout.strip()
    run("read-tree", "HEAD")
    run("add", "-A")
    snap = run("commit-tree", run("write-tree"), "-p", "HEAD", "-m", "s")
    assert remote_test._sync_check(root, snap) == ""
    _wb(root, "laiath/u.rs", b"edited after the snapshot\n")
    assert remote_test._sync_check(root, snap).startswith("tree-dirty: laiath/u.rs")


# ---- WP-BOXSYNC-EXEC: LAIATH_GPU_NO_SHIP and the whole-cmd EXEC join (RT-51, RT-72, RT-79..RT-97) ----

def _rec_ssh(tmp_path: Path, log: Path, run: bool = True) -> str:
    """Fake --ssh: appends the remote command (last argv) to `log`; with `run` it executes it with `bash -c`."""
    import shlex
    sc = tmp_path / ("rec_ssh.py" if run else "rec_ssh_norun.py")
    body = ("import json, subprocess, sys\n"
            "open(%r, 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n" % str(log))
    body += ("sys.exit(subprocess.run(['bash', '-c', sys.argv[-1]]).returncode)\n" if run else "sys.exit(0)\n")
    sc.write_text(body, encoding="utf-8")
    return f"{shlex.quote(Path(sys.executable).as_posix())} {shlex.quote(sc.as_posix())}"


def _exec_main(root, wd, ssh, cmd, env, extra=()):
    return remote_test.main(["--box", "u@h", "--ssh", ssh, "--workdir", wd, *extra, "--", cmd], repo=root, env=env)


def test_no_ship_env_skips_ship_and_guards_dir(tmp_path, capfd):
    """(a1) base sync then exec with the switch: no ship, base lib.rs still `a`; (a2) no switch: working tree
    shipped; (a3) --sync ignores the switch; (a4) plain --box path ignores it; (a5) env argument only;
    (a6) unsynced fresh dir: rc 1 no-ship-unsynced, dir not created. `capfd`: the remote command's own output
    (the fake ssh child) goes to fd 1, not sys.stdout."""
    import json
    capsys = capfd
    _need_bash()
    root, head = _repo2(tmp_path)
    log = tmp_path / "ssh.log"
    ssh = _rec_ssh(tmp_path, log)
    box = tmp_path / "box"
    wd = _posix(box)
    assert _sync_main(root, head, wd, ssh, base=True) == 0
    exec_line = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("EXEC ")][0][5:]
    log.write_text("")
    _wb(root, "laiath/src/lib.rs", b"edited\n")
    env = {"LAIATH_GPU_NO_SHIP": "1"}
    # real caller: --workdir is the HEAD dir wd (never wd + ".base"); the base EXEC text carries its own cd
    assert _exec_main(root, wd, ssh, exec_line + " && cat laiath/src/lib.rs", env) == 0
    cap = capsys.readouterr()
    assert "SHIP-SKIPPED no-ship-env" in cap.out and "\na\n" in "\n" + cap.out
    assert "no-ship-unsynced" in cap.err
    assert "tar" not in log.read_text()  # (a1) nothing streamed
    assert (tmp_path / "box.base/laiath/src/lib.rs").read_bytes() == b"a\n"
    assert not box.exists()  # HEAD dir never created
    # (a2) HEAD sync (clean tree: a HEAD sync refuses tree-dirty), edit, then no switch: ships the working tree
    _wb(root, "laiath/src/lib.rs", b"a\n")
    assert _sync_main(root, head, wd, ssh) == 0
    capsys.readouterr()
    _wb(root, "laiath/src/lib.rs", b"edited\n")
    _wb(root, "laiath/src/new.rs", b"n\n")
    assert _exec_main(root, wd, ssh, "true", {}) == 0
    assert "SHIP-SKIPPED" not in capsys.readouterr().out
    assert (box / "laiath/src/lib.rs").read_bytes() == b"edited\n" and (box / "laiath/src/new.rs").exists()
    # (a3) --sync with the switch still ships (tracked files back at the commit; untracked new.rs is no refusal)
    _wb(root, "laiath/src/lib.rs", b"a\n")
    assert _sync_main(root, head, wd, ssh, LAIATH_GPU_NO_SHIP="1") == 0
    out = capsys.readouterr().out
    assert f"SYNCED {head}" in out and "SHIP-SKIPPED" not in out
    assert (box / "laiath/src/lib.rs").read_bytes() == b"a\n"
    # (a4) plain --box path (temp dir) ignores the switch
    log2 = tmp_path / "ssh2.log"
    rc = remote_test.main(["--box", "u@h", "--ssh", _rec_ssh(tmp_path, log2, run=False), "--", "true"], repo=root,
                          env=env)
    capsys.readouterr()
    assert rc == 0 and "tar -xf" in log2.read_text()
    # (a5) switch only in the env argument, not os.environ
    assert "LAIATH_GPU_NO_SHIP" not in __import__("os").environ
    assert _exec_main(root, wd, ssh, "true", env) == 0
    assert "SHIP-SKIPPED no-ship-env" in capsys.readouterr().out
    # (a6) fresh dir, no marker: tree-free cmd runs in $HOME, note printed, dir never created
    fresh = tmp_path / "fresh"
    assert _exec_main(root, _posix(fresh), ssh, "echo ran", env) == 0
    cap = capsys.readouterr()
    assert "ran" in cap.out and "no-ship-unsynced" in cap.err and not fresh.exists()
    # (a7) synced HEAD dir: cwd is the dir, no note
    assert _exec_main(root, wd, ssh, "pwd", env) == 0
    cap = capsys.readouterr()
    assert wd in cap.out and "no-ship-unsynced" not in cap.err


def test_no_ship_env_container_guard_and_no_tar(tmp_path, capsys):
    """(j) --container exec with the switch: one recorded argv, `docker exec` with the /work guard, no tar."""
    import json
    root, head = _repo2(tmp_path)
    log = tmp_path / "ssh.log"
    ssh = _rec_ssh(tmp_path, log, run=False)
    rc = remote_test.main(["--box", "u@h", "--ssh", ssh, "--container", "c", "--", "echo ran"], repo=root,
                          env={"LAIATH_GPU_NO_SHIP": "1"})
    out = capsys.readouterr().out
    assert rc == 0 and "SHIP-SKIPPED no-ship-env" in out
    argvs = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert len(argvs) == 1 and argvs[0][-1].startswith("docker exec")
    assert "test -f" not in argvs[0][-1] and "cd /work && echo ran" in argvs[0][-1] and "tar" not in argvs[0][-1]


def test_long_run_command_is_staged_not_sent_inline(tmp_path, capfd, monkeypatch):
    """V21 (2026-12-10): msys ssh cut an 8636-char remote command (`unexpected EOF while looking for matching '`).
    A run step over REMOTE_CMD_MAX goes to the box over stdin first; every ssh remote-command argv stays short,
    the full command runs intact (quotes, `''` case pattern) and its rc comes back; a short one stays inline."""
    import json
    _need_bash()
    root, _ = _repo2(tmp_path)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", _posix(home))
    log = tmp_path / "ssh.log"
    ssh = _rec_ssh(tmp_path, log)
    pad = "'" + "a" * 7000 + "'"
    cmd = f"x={pad}; case \"$x\" in ''|*[!a]*) echo BAD;; *) echo LONG-OK ${{#x}};; esac; exit 3"
    rc = _exec_main(root, _posix(tmp_path / "fresh"), ssh, cmd, {"LAIATH_GPU_NO_SHIP": "1"})
    out = capfd.readouterr().out
    argvs = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert rc == 3 and "LONG-OK 7000" in out and "BAD" not in out
    assert len(argvs) == 2 and all(len(a[-1]) <= remote_test.REMOTE_CMD_MAX for a in argvs)
    assert argvs[1][-1].startswith("bash ") and len(list((home / ".cache/laiath-remote-cmd").iterdir())) == 1
    log.write_text("")
    assert _exec_main(root, _posix(tmp_path / "fresh"), ssh, "echo short", {"LAIATH_GPU_NO_SHIP": "1"}) == 0
    argvs = [json.loads(ln) for ln in log.read_text().splitlines()]
    assert len(argvs) == 1 and "echo short" in argvs[0][-1] and "short" in capfd.readouterr().out


def test_no_ship_lock_released_when_mktemp_fails(tmp_path):
    """(k) mkdir-lock branch (no flock on PATH) and mktemp failing: rc != 0, `.ship.lock` released."""
    import os
    import subprocess
    b = _need_bash()
    shim = tmp_path / "shim"
    shim.mkdir()
    bd = shim / "bin"
    bd.mkdir()
    for name in ("mkdir", "ls", "rmdir", "sleep", "cat", "tar", "find"):
        real = subprocess.run([b, "-c", f"command -v {name}"], capture_output=True, text=True).stdout.strip()
        if real:
            (bd / name).write_text(f'#!/bin/sh\nexec "{real}" "$@"\n', encoding="utf-8")
            (bd / name).chmod(0o755)
    (bd / "mktemp").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    (bd / "mktemp").chmod(0o755)
    box = tmp_path / "lockbox"
    sh = remote_test.workdir_ship_sh(_posix(box))
    env = dict(os.environ, PATH=_posix(bd))  # no flock in the shim dir
    p = subprocess.run([b, "-c", sh], env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert p.returncode != 0 and not (box / ".ship.lock").exists()


def test_sync_exec_override_table():
    import validation_status as vs
    f = vs._sync_exec_override
    cmd3 = "echo 1\necho 2\necho LAST"
    assert f("SYNCED abc\nEXEC cd 'X' && echo 1", cmd3) == "cd 'X' && { " + cmd3 + "\n}"
    assert f("SYNCED abc\nEXEC cd 'X' && ", "\necho 1\necho 2") == "cd 'X' && { \necho 1\necho 2\n}"
    assert f("SYNCED abc\nEXEC cd 'X' && echo 1", "echo 1") == "cd 'X' && echo 1"
    assert f("SYNCED abc\nEXEC cd 'X' && other", "echo 1\necho 2") == "cd 'X' && other"
    assert f("SYNCED abc\nno exec here", "echo 1") is None
    # a cmd line that itself starts with `EXEC ` comes after the real EXEC line: the real one is picked
    assert f("SYNCED abc\nEXEC cd 'X' && echo 1\nEXEC bogus", "echo 1") == "cd 'X' && echo 1"
    assert f("EXEC early\nSYNCED abc\nEXEC cd 'X' && echo 1", "echo 1") == "cd 'X' && echo 1"


def test_task_dir_lock_files_not_shipped(tmp_path, monkeypatch):
    """HG-007 follow-up 3: box-join holds the OS lock `<task>/.box-sync.<box>.lock` around its sync; the ship read that
    file and failed `REMOTE-TEST-ERROR ship [Errno 13] Permission denied` (Windows byte lock). Task `*.lock` files are
    host lock state, never case input, so no ship list carries them."""
    head = _base_repo(tmp_path)
    for rel in (".laiath/tasks/t/.box-sync.gpu0.lock", ".laiath/tasks/t/sweep-state.lock",
                ".laiath/tasks/t/scratch/x.lock", ".laiath/tasks/t/note.md", ".laiath/tasks/t/lock.md"):
        _w(tmp_path, rel)
    names = remote_test.container_tar_list(tmp_path, ".laiath/tasks/t")
    base, _blobs = remote_test.container_tar_list_base(tmp_path, head, ".laiath/tasks/t")
    for got in (names, base):
        assert ".laiath/tasks/t/note.md" in got and ".laiath/tasks/t/lock.md" in got
        assert not [n for n in got if n.endswith(".lock")]
    if sys.platform == "win32":  # the failure itself: a held byte-0 lock makes the file unreadable to another handle
        import msvcrt
        lk = tmp_path / ".laiath/tasks/t/.box-sync.gpu0.lock"
        fd = os.open(str(lk), os.O_RDWR)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            with pytest.raises(PermissionError):
                with open(lk, "rb") as fh:
                    fh.read()
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        finally:
            os.close(fd)
