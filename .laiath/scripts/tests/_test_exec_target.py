#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Selftest for exec_target.py (C-14): LocalExec, SshExec with an injected runner, make_target.
Prints `exec_target <row> ok`."""

from __future__ import annotations

import shlex
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str((HERE / "..").resolve()))
import exec_target as et  # noqa: E402


def row(name):
    print("exec_target %s ok" % name)


def recorder(rc=0, out="OUT", err=""):
    calls = []

    def runner(argv, timeout=None):
        calls.append((list(argv), timeout))
        return rc, out, err
    return runner, calls


def test_local():
    t = et.make_target(None)
    assert isinstance(t, et.LocalExec) and t.is_local and t.spec() == {"kind": "local", "ref": None}
    rc, out, err = t.run([sys.executable, "-c", "print('hi')"])
    assert rc == 0 and out.strip() == "hi", (rc, out)
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td) / "a.txt", Path(td) / "b.txt"
        src.write_text("x")
        t.put(str(src), str(dst))
        assert dst.read_text() == "x"
        back = Path(td) / "c.txt"
        t.get(str(dst), str(back))
        assert back.read_text() == "x"
    t.cleanup()
    assert et.make_target("local").is_local and et.make_target({"kind": "local"}).is_local
    row("local")


def test_ssh_and_put_get():
    runner, calls = recorder()
    t = et.make_target({"kind": "remote", "ref": "box1"}, runner)
    assert isinstance(t, et.SshExec) and not t.is_local and t.spec() == {"kind": "remote", "ref": "box1"}
    assert t.run(["a.exe", "x y"], timeout=5, cwd="C:/d") == (0, "OUT", "")
    argv, to = calls[-1]
    assert argv[0] == "ssh" and "BatchMode=yes" in argv and argv[-2] == "box1" and to == 5, argv
    assert argv[-1] == 'cd /d "C:/d" && a.exe "x y"', argv[-1]
    t.put("l.txt", "C:/r/l.txt")
    assert calls[-1][0][0] == "scp" and calls[-1][0][-1] == "box1:C:/r/l.txt" and calls[-1][0][-2] == "l.txt"
    t.get("C:/r/o.txt", "o.txt")
    assert calls[-1][0][-2] == "box1:C:/r/o.txt" and calls[-1][0][-1] == "o.txt"
    bad, _ = recorder(rc=1, err="denied")
    try:
        et.make_target("remote:box1", bad).put("a", "b")
        raise AssertionError("put rc=1 must raise")
    except et.ExecError:
        pass
    row("ssh put_get")


def test_make_target_specs():
    runner, _ = recorder()
    assert et.make_target("remote:box2", runner).host == "box2"
    assert et.make_target('{"kind": "remote", "ref": "box3"}', runner).host == "box3"
    for bad in ("remote:-oProxyCommand=x", "remote:", "nonsense", {"ref": "x"}):
        try:
            et.make_target(bad, runner)
            raise AssertionError("must refuse %r" % (bad,))
        except ValueError:
            pass
    try:
        et.make_target({"kind": "carrier-pigeon", "ref": "x"})
        raise AssertionError("unknown kind")
    except ValueError as e:
        assert "carrier-pigeon" in str(e)
    row("make_target")


def inner(argv):
    """The command string handed to bash -c, without the profile and env prefixes."""
    s = shlex.split(argv[-1])[2]
    p = et.SshPosixExec.PROFILE_PREFIX + et.SshPosixExec.ENV_PREFIX
    return s[len(p):] if s.startswith(p) else s


def test_posix():
    runner, calls = recorder()
    t = et.make_target({"kind": "remote", "ref": "h", "os": "linux"}, runner)
    assert isinstance(t, et.SshPosixExec) and t.spec() == {"kind": "remote", "ref": "h", "os": "linux"}
    for spec in ({"kind": "remote", "ref": "h"}, {"kind": "remote", "ref": "h", "os": "windows"}):
        assert type(et.make_target(spec, runner)) is et.SshExec, spec
    w = et.make_target({"kind": "remote", "ref": "box1"}, runner)
    w.run(["a.exe", "x y"], timeout=5, cwd="C:/d")
    assert calls[-1][0][-1] == 'cd /d "C:/d" && a.exe "x y"'
    n = len(calls)
    t.run(["sycl-ls", "--verbose"])
    assert len(calls) == n + 1
    argv = calls[-1][0]
    # HOOK-CHANGE-TRIAGE 2026-12-16 HG-003 remote run is `bash -c` after a silenced login profile verdict: ADDED
    assert argv[0] == "ssh" and argv[-2] == "h" and argv[-1].startswith("bash -c "), argv
    pre = et.SshPosixExec.PROFILE_PREFIX + et.SshPosixExec.ENV_PREFIX
    assert shlex.split(argv[-1]) == ["bash", "-c", pre + "sycl-ls --verbose"]
    full = shlex.split(argv[-1])[2]
    assert full == ("{ [ -r /etc/profile ] && . /etc/profile; if [ -f ~/.bash_profile ]; then . ~/.bash_profile; "
                    "elif [ -f ~/.bash_login ]; then . ~/.bash_login; elif [ -f ~/.profile ]; then . ~/.profile; fi; } "
                    "</dev/null >/dev/null 2>&1; "
                    "[ -f ~/.config/laiath/env.sh ] && . ~/.config/laiath/env.sh >/dev/null 2>&1; sycl-ls --verbose"), full
    t.run(["ls"], cwd="/x y")
    full = shlex.split(calls[-1][0][-1])[2]
    assert full.startswith(pre + "cd "), full
    t.run(["ls", "a b'c"], cwd="/x y")
    assert shlex.split(inner(calls[-1][0])) == ["cd", "/x y", "&&", "ls", "a b'c"], inner(calls[-1][0])
    for bad in ("-oProxyCommand=x", ""):
        try:
            et.SshPosixExec(bad, runner)
            raise AssertionError("must refuse host")
        except ValueError:
            pass
    row("posix run")

    runner, calls = recorder(out="/tmp/laiath-verify/exec_target_ab12cd34\n")
    t = et.SshPosixExec("h", runner)
    assert t.tmp("f.txt") == "/tmp/laiath-verify/exec_target_ab12cd34/f.txt" and t.tmp("g").startswith(t._dir)
    assert len(calls) == 1
    assert "mkdir -p /tmp/laiath-verify && mktemp -d /tmp/laiath-verify/exec_target_XXXXXXXX" in inner(calls[0][0])
    t.cleanup()
    assert len(calls) == 2 and inner(calls[1][0]) == "rm -rf /tmp/laiath-verify/exec_target_ab12cd34"
    t.cleanup()
    assert len(calls) == 2
    for forged in ("/etc", "/tmp/laiath-verify/exec_target_/../../etc"):
        t._dir = forged
        t.cleanup()
        assert len(calls) == 2 and t._dir is None, forged
    row("posix tmp_cleanup")

    runner, calls = recorder(out="abc  \n")
    t = et.SshPosixExec("h", runner)
    t.put("l.txt", "/tmp/laiath-verify/d/l.txt")
    assert calls[0][0][0] == "ssh" and inner(calls[0][0]) == "mkdir -p /tmp/laiath-verify/d"
    assert calls[1][0][0] == "scp" and calls[1][0][-2:] == ["l.txt", "h:/tmp/laiath-verify/d/l.txt"]
    t.get("/r/o.txt", "o.txt")
    assert calls[-1][0][-2:] == ["h:/r/o.txt", "o.txt"]
    assert t.exists("/r/p") is True and inner(calls[-1][0]) == "test -e /r/p"
    assert t.sha256("/r/p") == "abc" and inner(calls[-1][0]) == "sh -c 'sha256sum /r/p | cut -d'\"'\"' '\"'\"' -f1'"
    assert t.read_text("/r/p") == "abc  \n" and inner(calls[-1][0]) == "cat /r/p"
    text = "it's \"q\"\nline2"
    t.write_text("/r/w x", text)
    sh_c = shlex.split(inner(calls[-1][0]))
    assert sh_c[:2] == ["sh", "-c"], sh_c
    assert shlex.split(sh_c[2]) == ["printf", "%s", text, ">", "/r/w x"], sh_c
    bad, _ = recorder(rc=1, err="denied")
    try:
        et.SshPosixExec("h", bad).put("a", "/b/c")
        raise AssertionError("put rc=1 must raise")
    except et.ExecError:
        pass
    row("posix put_io")


def test_posix_noisy_profile():
    """HG-003: a login profile that prints to stdout/stderr must not reach the command's output; its env still applies."""
    import os
    import shutil
    import subprocess
    bash = shutil.which("bash")
    if not bash:
        row("posix noisy_profile skipped (no bash)")
        return
    td = et.laiath_tmp.mkdtemp(prefix="hg003_home_")
    try:
        home = Path(td).as_posix()
        (Path(td) / ".profile").write_text("echo PROFILE-NOISE-OUT\necho PROFILE-NOISE-ERR >&2\n"
                                           "export LAIATH_HG003_MARK=from-profile\n", newline="\n")
        env = dict(os.environ, HOME=home)

        def runner(argv, timeout=None):
            # emulate the remote side: sshd hands argv[-1] to the login user's shell as one command line
            assert argv[0] == "ssh"
            r = subprocess.run([bash, "--norc", "--noprofile", "-c", argv[-1]], capture_output=True, text=True,
                               env=env, timeout=60)
            return r.returncode, r.stdout, r.stderr
        t = et.SshPosixExec("h", runner)
        rc, out, err = t.run(["sh", "-c", 'printf "%s\\n" "$LAIATH_HG003_MARK"; echo cmd-err >&2; exit 3'])
        assert (rc, out, err.strip()) == (3, "from-profile\n", "cmd-err"), (rc, out, err)
    finally:
        shutil.rmtree(td, ignore_errors=True)
    row("posix noisy_profile")


if __name__ == "__main__":
    test_local()
    test_ssh_and_put_get()
    test_make_target_specs()
    test_posix()
    test_posix_noisy_profile()
