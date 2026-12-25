#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Adapter between the task-declared exec target and the `$LAIATH_GPU_EXEC` wrapper string.

  WrapperExec(wrapper, runner=None)   run-only ExecTarget: runs `bash -c '<wrapper> <quoted command>'`
  from_gpu_exec(wrapper)              None / "" / "local" -> LocalExec, else WrapperExec
  to_gpu_exec(spec)                   spec -> wrapper string ("local" or `ssh -o BatchMode=yes <ref> '<env prefix>;'`,
                                      the prefix sourcing ~/.config/laiath/env.sh on the box when present)
  resolve_target(task_dir, env=None)  -> (ExecTarget | None, source) from platforms-input.json, then
                                      $LAIATH_GPU_EXEC, else (None, "unnamed")

The invocation shape mirrors validation_status._run_gpu_exec (wrapper takes the command as ONE shlex-quoted
argument). WrapperExec is run-only: put/get and every file helper (tmp/exists/sha256/read_text/write_text)
raise ExecError, because the wrapper's remote OS and shell are unknown; callers needing transfer use
SshExec via make_target. The task-declared target is the source of truth; the env var is only a fallback.
"""
from __future__ import annotations

import json
import shlex
from pathlib import Path

import os

from exec_target import ExecError, ExecTarget, LocalExec, SshPosixExec, make_target, normalize_spec

RUN_ONLY = "wrapper target is run-only: no file transfer"
DEFAULT_SSH = "ssh -o BatchMode=yes"
REMOTE_ENV_ARG = shlex.quote(SshPosixExec.ENV_PREFIX.strip())  # one ssh argument, ends in `;`


def _default_runner(argv, timeout=None):
    import subprocess
    r = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    return r.returncode, r.stdout, r.stderr


class WrapperExec(ExecTarget):
    is_local = False

    def __init__(self, wrapper: str, runner=None):
        if not wrapper or not str(wrapper).strip():
            raise ValueError("empty wrapper string")
        self.wrapper = str(wrapper).strip()
        self._runner = runner or _default_runner

    def run(self, cmd, timeout=None, cwd=None):
        line = shlex.join([str(c) for c in cmd])
        if cwd:
            line = "cd %s && %s" % (shlex.quote(str(cwd)), line)
        return self._runner(["bash", "-c", "%s %s" % (self.wrapper, shlex.quote(line))], timeout=timeout)

    def put(self, src, dst):
        raise ExecError(RUN_ONLY)

    def get(self, src, dst):
        raise ExecError(RUN_ONLY)

    def tmp(self, name):
        raise ExecError(RUN_ONLY)

    def exists(self, path):
        raise ExecError(RUN_ONLY)

    def sha256(self, path):
        raise ExecError(RUN_ONLY)

    def read_text(self, path):
        raise ExecError(RUN_ONLY)

    def write_text(self, path, text):
        raise ExecError(RUN_ONLY)

    def spec(self):
        return {"kind": "wrapper", "ref": self.wrapper}


def from_gpu_exec(wrapper, runner=None) -> ExecTarget:
    w = (wrapper or "").strip()
    if not w or w == "local":
        return LocalExec()
    return WrapperExec(w, runner)


def to_gpu_exec(spec) -> str:
    s = normalize_spec(spec)
    if s["kind"] == "local":
        return "local"
    if s["kind"] == "wrapper":
        return s["ref"]
    if s["kind"] == "remote":
        ref = s["ref"]
        if not ref or str(ref).startswith("-"):
            raise ValueError("refusing ssh host %r" % (ref,))
        # HG-008: a non-login ssh shell lacks the box toolchain PATH; source the box's env file first (a no-op when
        # absent, the same ENV_PREFIX SshPosixExec uses). It ends in `;`, so the wrapped command always runs.
        return "%s %s %s" % (DEFAULT_SSH, ref, REMOTE_ENV_ARG)
    raise ValueError("unknown exec target kind %r" % (s["kind"],))


def resolve_target(task_dir, env=None):
    """-> (ExecTarget | None, source) with source in platforms-input | LAIATH_GPU_EXEC | unnamed."""
    p = Path(task_dir) / "platforms-input.json"
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        rows = data if isinstance(data, list) else data.get("platforms", [])
        spec = rows[0].get("exec_target") if rows else None
        if isinstance(spec, dict) and "os" not in spec and rows[0].get("os"):
            # HG-008: `declare` writes the OS on the row, not in exec_target; without it a remote linux box
            # resolves to the Windows SshExec (no bash, no env.sh) instead of SshPosixExec
            spec = {**spec, "os": rows[0]["os"]}
        if spec:
            return make_target(spec), "platforms-input"
    except (OSError, ValueError, AttributeError, IndexError, TypeError):
        pass
    e = os.environ if env is None else env
    w = (e.get("LAIATH_GPU_EXEC") or "").strip()
    if w:
        return from_gpu_exec(w), "LAIATH_GPU_EXEC"
    return None, "unnamed"
