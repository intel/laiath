#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Execution target for platform probes (C-14): one interface for the local box and a remote host.

  ExecTarget.run(cmd, timeout=None, cwd=None) -> (rc, out, err)     cmd is an argv list
  ExecTarget.put(src, dst) / .get(src, dst)                         copy local->target / target->local
  make_target(spec, runner=None) -> ExecTarget

spec (the scope platforms[] `exec_target` row) is None / "local" / "remote:<ref>" / a JSON string / a dict
{kind: local|remote, ref: <ssh alias>}. No transport is fixed: SshExec (ssh alias from the user's ssh config,
`ko_exec.sh` conventions: BatchMode, ConnectTimeout, host never starts with '-') is the first implementation;
a new kind is one more entry in _KINDS. The runner of SshExec is injectable: runner(argv, timeout=None) ->
(rc, out, err); the default runs argv with subprocess.
"""
from __future__ import annotations

import hashlib
import json
import os
import posixpath
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import laiath_tmp  # noqa: E402

SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "-o", "ServerAliveInterval=15",
            "-o", "ServerAliveCountMax=4"]


class ExecError(OSError):
    """A transfer or target-side helper command failed."""


def _ps_argv(script: str) -> list:
    return ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script]


class ExecTarget:
    is_local = False

    def run(self, cmd, timeout=None, cwd=None):
        raise NotImplementedError

    def put(self, src, dst):
        raise NotImplementedError

    def get(self, src, dst):
        raise NotImplementedError

    def tmp(self, name: str) -> str:
        """A scratch path on the target."""
        raise NotImplementedError

    def exists(self, path) -> bool:
        raise NotImplementedError

    def sha256(self, path) -> str:
        raise NotImplementedError

    def read_text(self, path) -> str:
        """File text on the target, "" when absent."""
        raise NotImplementedError

    def write_text(self, path, text: str):
        raise NotImplementedError

    def spec(self) -> dict:
        raise NotImplementedError

    def cleanup(self):
        pass


class LocalExec(ExecTarget):
    is_local = True

    def __init__(self):
        self._dir = None

    def run(self, cmd, timeout=None, cwd=None):
        r = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout, r.stderr

    def put(self, src, dst):
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copy(src, dst)

    get = put

    def tmp(self, name):
        if self._dir is None:
            self._dir = laiath_tmp.mkdtemp(prefix="exec_target_")
        return os.path.join(self._dir, name)

    def exists(self, path):
        return Path(path).exists()

    def sha256(self, path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    def read_text(self, path):
        try:
            return Path(path).read_text(errors="replace")
        except OSError:
            return ""

    def write_text(self, path, text):
        Path(path).write_text(text)

    def spec(self):
        return {"kind": "local", "ref": None}

    def cleanup(self):
        if self._dir:
            shutil.rmtree(self._dir, ignore_errors=True)
            self._dir = None


def _default_runner(argv, timeout=None):
    r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr


class SshExec(ExecTarget):
    """Remote Windows host reached through ssh/scp (host = ssh config alias)."""

    def __init__(self, host: str, runner=None):
        if not host or str(host).startswith("-"):
            raise ValueError("refusing ssh host %r -- empty or looks like an ssh option" % (host,))
        self.host = host
        self._runner = runner or _default_runner
        self._dir = None

    def run(self, cmd, timeout=None, cwd=None):
        line = subprocess.list2cmdline([str(c) for c in cmd])
        if cwd:
            line = 'cd /d "%s" && %s' % (cwd, line)
        rc, out, err = self._runner(["ssh", *SSH_OPTS, self.host, line], timeout=timeout)
        return rc, out, err

    def put(self, src, dst):
        rc, _, err = self._runner(["scp", *SSH_OPTS, str(src), "%s:%s" % (self.host, dst)], timeout=None)
        if rc != 0:
            raise ExecError("put %s -> %s:%s failed (rc=%s): %s" % (src, self.host, dst, rc, (err or "").strip()[-200:]))

    def get(self, src, dst):
        rc, _, err = self._runner(["scp", *SSH_OPTS, "%s:%s" % (self.host, src), str(dst)], timeout=None)
        if rc != 0:
            raise ExecError("get %s:%s -> %s failed (rc=%s): %s" % (self.host, src, dst, rc, (err or "").strip()[-200:]))

    def tmp(self, name):
        if self._dir is None:
            rc, out, err = self.run(_ps_argv("$d = Join-Path ([IO.Path]::GetTempPath()) ('exec_target_' + [guid]::NewGuid().ToString('N')); "
                                             "New-Item -ItemType Directory -Path $d | Out-Null; $d"), timeout=60)
            if rc != 0 or not out.strip():
                raise ExecError("remote temp dir failed (rc=%s): %s" % (rc, (err or "").strip()[-200:]))
            self._dir = out.strip().splitlines()[-1].strip()
        return self._dir + "\\" + name

    def exists(self, path):
        rc, _, _ = self.run(_ps_argv("if (Test-Path -LiteralPath '%s') { exit 0 } else { exit 1 }" % path), timeout=60)
        return rc == 0

    def sha256(self, path):
        rc, out, err = self.run(_ps_argv("(Get-FileHash -Algorithm SHA256 -LiteralPath '%s').Hash" % path), timeout=120)
        if rc != 0 or not out.strip():
            raise ExecError("remote sha256 %s failed (rc=%s): %s" % (path, rc, (err or "").strip()[-200:]))
        return out.strip().lower()

    def read_text(self, path):
        rc, out, _ = self.run(_ps_argv("if (Test-Path -LiteralPath '%s') { Get-Content -Raw -LiteralPath '%s' }" % (path, path)),
                              timeout=60)
        return out if rc == 0 else ""

    def write_text(self, path, text):
        t = text.replace("'", "''")
        rc, _, err = self.run(_ps_argv("Set-Content -LiteralPath '%s' -Value '%s'" % (path, t)), timeout=60)
        if rc != 0:
            raise ExecError("remote write %s failed (rc=%s): %s" % (path, rc, (err or "").strip()[-200:]))

    def spec(self):
        return {"kind": "remote", "ref": self.host}

    def cleanup(self):
        if self._dir:
            try:
                self.run(_ps_argv("Remove-Item -Recurse -Force -LiteralPath '%s'" % self._dir), timeout=60)
            finally:
                self._dir = None


class SshPosixExec(ExecTarget):
    """Remote Linux host reached through ssh/scp; commands run under `bash -c` after the login profile (login PATH)."""

    SCRATCH = "/tmp/laiath-verify"
    PREFIX = "/tmp/laiath-verify/exec_target_"
    # Source the login profile in bash's own order (what `bash -l` reads) with its stdin/stdout/stderr discarded, so a
    # noisy profile (a box whose ~/.profile runs grdctl, HG-003) cannot corrupt the parsed stdout of the command.
    PROFILE_PREFIX = ("{ [ -r /etc/profile ] && . /etc/profile; if [ -f ~/.bash_profile ]; then . ~/.bash_profile; "
                      "elif [ -f ~/.bash_login ]; then . ~/.bash_login; elif [ -f ~/.profile ]; then . ~/.profile; fi; } "
                      "</dev/null >/dev/null 2>&1; ")
    # Source the box's env file (oneAPI setvars etc.) when present; the `;` keeps the command's own exit code.
    ENV_PREFIX = "[ -f ~/.config/laiath/env.sh ] && . ~/.config/laiath/env.sh >/dev/null 2>&1; "

    def __init__(self, host: str, runner=None):
        if not host or str(host).startswith("-"):
            raise ValueError("refusing ssh host %r -- empty or looks like an ssh option" % (host,))
        self.host = host
        self._runner = runner or _default_runner
        self._dir = None

    def run(self, cmd, timeout=None, cwd=None):
        line = shlex.join([str(c) for c in cmd])
        if cwd:
            line = "cd %s && %s" % (shlex.quote(str(cwd)), line)
        line = self.PROFILE_PREFIX + self.ENV_PREFIX + line
        return self._runner(["ssh", *SSH_OPTS, self.host, "bash -c " + shlex.quote(line)], timeout=timeout)

    def put(self, src, dst):
        rc, _, err = self.run(["mkdir", "-p", posixpath.dirname(str(dst)) or "."], timeout=60)
        if rc != 0:
            raise ExecError("put mkdir for %s:%s failed (rc=%s): %s" % (self.host, dst, rc, (err or "").strip()[-200:]))
        rc, _, err = self._runner(["scp", *SSH_OPTS, str(src), "%s:%s" % (self.host, dst)], timeout=None)
        if rc != 0:
            raise ExecError("put %s -> %s:%s failed (rc=%s): %s" % (src, self.host, dst, rc, (err or "").strip()[-200:]))

    def get(self, src, dst):
        rc, _, err = self._runner(["scp", *SSH_OPTS, "%s:%s" % (self.host, src), str(dst)], timeout=None)
        if rc != 0:
            raise ExecError("get %s:%s -> %s failed (rc=%s): %s" % (self.host, src, dst, rc, (err or "").strip()[-200:]))

    def tmp(self, name):
        if self._dir is None:
            rc, out, err = self.run(["sh", "-c", "mkdir -p %s && mktemp -d %sXXXXXXXX" % (self.SCRATCH, self.PREFIX)], timeout=60)
            if rc != 0 or not out.strip():
                raise ExecError("remote temp dir failed (rc=%s): %s" % (rc, (err or "").strip()[-200:]))
            self._dir = out.strip().splitlines()[-1].strip()
        return self._dir + "/" + name

    def exists(self, path):
        rc, _, _ = self.run(["test", "-e", path], timeout=60)
        return rc == 0

    def sha256(self, path):
        rc, out, err = self.run(["sh", "-c", "sha256sum %s | cut -d' ' -f1" % shlex.quote(str(path))], timeout=120)
        if rc != 0 or not out.strip():
            raise ExecError("remote sha256 %s failed (rc=%s): %s" % (path, rc, (err or "").strip()[-200:]))
        return out.strip().lower()

    def read_text(self, path):
        rc, out, _ = self.run(["cat", path], timeout=60)
        return out if rc == 0 else ""

    def write_text(self, path, text):
        rc, _, err = self.run(["sh", "-c", "printf %%s %s > %s" % (shlex.quote(text), shlex.quote(str(path)))], timeout=60)
        if rc != 0:
            raise ExecError("remote write %s failed (rc=%s): %s" % (path, rc, (err or "").strip()[-200:]))

    def spec(self):
        return {"kind": "remote", "ref": self.host, "os": "linux"}

    def cleanup(self):
        d, self._dir = self._dir, None
        if d and d.startswith(self.PREFIX) and ".." not in d:
            self.run(["rm", "-rf", d], timeout=60)


def normalize_spec(spec):
    """-> {kind, ref[, os]}. None -> local."""
    if spec is None or spec == "":
        return {"kind": "local", "ref": None}
    if isinstance(spec, str):
        s = spec.strip()
        if s.startswith("{"):
            spec = json.loads(s)
        elif s == "local":
            return {"kind": "local", "ref": None}
        elif ":" in s:
            kind, ref = s.split(":", 1)
            spec = {"kind": kind, "ref": ref}
        else:
            raise ValueError("bad exec target spec %r (use local, remote:<ssh alias> or JSON {kind, ref})" % spec)
    if not isinstance(spec, dict) or "kind" not in spec:
        raise ValueError("bad exec target spec %r: needs kind" % (spec,))
    out = {"kind": spec["kind"], "ref": spec.get("ref")}
    if spec.get("os"):
        out["os"] = spec["os"]
    return out


_KINDS = {
    "local": lambda ref, runner: LocalExec(),
    "remote": lambda ref, runner, os_=None: (SshPosixExec if os_ == "linux" else SshExec)(ref, runner),
}


def make_target(spec, runner=None) -> ExecTarget:
    s = normalize_spec(spec)
    if s["kind"] not in _KINDS:
        raise ValueError("unknown exec target kind %r (known: %s)" % (s["kind"], ", ".join(sorted(_KINDS))))
    if s["kind"] == "remote":
        return _KINDS["remote"](s["ref"], runner, s.get("os"))
    return _KINDS[s["kind"]](s["ref"], runner)
