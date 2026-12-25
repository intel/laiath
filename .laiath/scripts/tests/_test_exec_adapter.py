#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Selftest for exec_adapter.py: WrapperExec (injected runner), from/to_gpu_exec, resolve_target.
Prints `exec_adapter <row> ok`."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str((HERE / "..").resolve()))
import exec_adapter as ea  # noqa: E402
import exec_target as et  # noqa: E402


def row(name):
    print("exec_adapter %s ok" % name)


def test_local():
    for w in (None, "", "  ", "local"):
        t = ea.from_gpu_exec(w)
        assert isinstance(t, et.LocalExec) and t.is_local, w
    assert ea.to_gpu_exec(None) == "local" and ea.to_gpu_exec("local") == "local"
    row("local")


def test_wrapper_run():
    calls = []

    def runner(argv, timeout=None):
        calls.append((list(argv), timeout))
        return 0, "OUT", ""

    t = ea.from_gpu_exec("ssh -o BatchMode=yes box1", runner)
    assert isinstance(t, ea.WrapperExec) and not t.is_local
    assert t.spec() == {"kind": "wrapper", "ref": "ssh -o BatchMode=yes box1"}
    assert t.run(["a.exe", "x y"], timeout=7) == (0, "OUT", "")
    argv, to = calls[-1]
    assert argv == ["bash", "-c", "ssh -o BatchMode=yes box1 'a.exe '\"'\"'x y'\"'\"''"] and to == 7, argv
    t.run(["ls"], cwd="/d e")
    assert calls[-1][0][2].endswith("'cd '\"'\"'/d e'\"'\"' && ls'"), calls[-1][0][2]
    row("wrapper-run")


def test_run_only():
    t = ea.WrapperExec("w", lambda a, timeout=None: (0, "", ""))
    for f, args in ((t.put, ("a", "b")), (t.get, ("a", "b")), (t.tmp, ("n",)), (t.exists, ("p",)),
                    (t.sha256, ("p",)), (t.read_text, ("p",)), (t.write_text, ("p", "x"))):
        try:
            f(*args)
        except et.ExecError as e:
            assert str(e) == "wrapper target is run-only: no file transfer", str(e)
        else:
            raise AssertionError("no ExecError")
    row("run-only")


ENV_ARG = "'[ -f ~/.config/laiath/env.sh ] && . ~/.config/laiath/env.sh >/dev/null 2>&1;'"


def test_to_gpu_exec():
    assert ea.to_gpu_exec("remote:box1") == "ssh -o BatchMode=yes box1 " + ENV_ARG
    assert ea.to_gpu_exec({"kind": "remote", "ref": "b2"}) == "ssh -o BatchMode=yes b2 " + ENV_ARG
    try:
        ea.to_gpu_exec("remote:-oProxy")
    except ValueError:
        pass
    else:
        raise AssertionError("option-like host accepted")
    # HG-007: the wrapper string lands in LAIATH_GPU_EXEC, which a scrubbed pr-review child keeps (LAIATH_ prefix):
    # it must carry no identity / known_hosts path (the transport inherits the caller env instead)
    w = ea.to_gpu_exec("remote:box1").split()
    assert "-i" not in w and not any("UserKnownHostsFile" in x or "IdentityFile" in x or ".ssh" in x for x in w), w
    row("to-gpu-exec")


def test_to_gpu_exec_env_prefix():
    """HG-008: the remote wrapper sources ~/.config/laiath/env.sh before the command, and the command still runs
    (and keeps its own exit code) when the file is absent: the prefix ends in `;`, never `&&`. Replayed with a fake
    `ssh` that runs its joined remote words in a local shell, exactly as sshd hands them to the login shell."""
    import os
    import shutil
    import subprocess
    assert ENV_ARG.endswith(";'") and "&& ." in ENV_ARG
    assert ea.REMOTE_ENV_ARG == ENV_ARG and et.SshPosixExec.ENV_PREFIX.strip() in ea.REMOTE_ENV_ARG
    bash = shutil.which("bash")
    if bash is None:
        row("to-gpu-exec-env-prefix (no bash: static part only)")
        return
    base = Path(__file__).resolve().parents[2] / "tmp"
    base.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(base)) as td:
        home, bindir = Path(td) / "home", Path(td) / "bin"
        bindir.mkdir()
        home.mkdir()
        # fake ssh: drop `-o X` and the host, run the remaining words as one remote command line (what sshd does)
        (bindir / "ssh").write_text('#!/bin/sh\nshift 3\nexec sh -c "$*"\n', encoding="utf-8", newline="\n")
        os.chmod(bindir / "ssh", 0o755)

        def runner(argv, timeout=None):
            assert argv[:2] == ["bash", "-c"], argv
            # relative HOME/PATH keep the replay free of host path-form differences (Git Bash vs POSIX)
            p = subprocess.run([bash, "-c", 'HOME=home PATH="bin:$PATH"; export HOME PATH; ' + argv[2]],
                               cwd=td, capture_output=True, text=True, timeout=60)
            return p.returncode, p.stdout, p.stderr

        def run(cmd):
            return ea.from_gpu_exec(ea.to_gpu_exec("remote:box1"), runner).run(cmd)

        rc, out, _ = run(["sh", "-c", "echo [$LAIATH_HG008]; exit 3"])
        assert rc == 3 and out.strip() == "[]", (rc, out)  # no env file: command runs, own rc
        (home / ".config" / "laiath").mkdir(parents=True)
        (home / ".config" / "laiath" / "env.sh").write_text("echo NOISE\nexport LAIATH_HG008=set\n", encoding="utf-8",
                                                           newline="\n")
        rc, out, _ = run(["sh", "-c", "echo [$LAIATH_HG008]"])
        assert rc == 0 and out.strip() == "[set]", (rc, out)  # env file sourced, its output discarded
    row("to-gpu-exec-env-prefix")


def test_resolve():
    with tempfile.TemporaryDirectory() as td:
        env = {"LAIATH_GPU_EXEC": "ssh envbox"}
        t, src = ea.resolve_target(td, env)
        assert src == "LAIATH_GPU_EXEC" and isinstance(t, ea.WrapperExec)
        t, src = ea.resolve_target(td, {})
        assert t is None and src == "unnamed"
        p = Path(td) / "platforms-input.json"
        p.write_text("{not json")
        assert ea.resolve_target(td, {})[1] == "unnamed"
        assert ea.resolve_target(td, env)[1] == "LAIATH_GPU_EXEC"
        p.write_text(json.dumps({"platforms": [{"id": "x", "exec_target": {"kind": "remote", "ref": "pbox"}}]}))
        t, src = ea.resolve_target(td, env)
        assert src == "platforms-input" and t.spec() == {"kind": "remote", "ref": "pbox"}, (src, t)
        # HG-008: the row-level os (what `platform_measure.py declare` writes) picks the POSIX ssh target
        p.write_text(json.dumps([{"id": "z", "os": "linux", "exec_target": {"kind": "remote", "ref": "lbox"}}]))
        t, src = ea.resolve_target(td, env)
        assert src == "platforms-input" and isinstance(t, et.SshPosixExec) and t.host == "lbox", (src, t)
        p.write_text(json.dumps([{"id": "w", "os": "windows", "exec_target": {"kind": "remote", "ref": "wbox"}}]))
        assert type(ea.resolve_target(td, env)[0]) is et.SshExec
        p.write_text(json.dumps([{"id": "y", "exec_target": {"kind": "local", "ref": "local"}}]))
        t, src = ea.resolve_target(td, env)
        assert src == "platforms-input" and t.is_local
    row("resolve")


def main():
    test_local()
    test_wrapper_run()
    test_run_only()
    test_to_gpu_exec()
    test_to_gpu_exec_env_prefix()
    test_resolve()
    print("exec_adapter selftest ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
