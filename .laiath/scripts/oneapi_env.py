#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""One owner of the oneAPI toolchain lookup: where a non-login shell finds sycl-ls, what to tell the user when it
does not, and how a `sycl-ls --verbose` result is judged (exit code and stderr, never stdout alone).

Used by machine_facts (probe PATH line, `--path-export`), platform_linux, platform_profile and platform_measure.
Standard library only.
"""
from __future__ import annotations

import os
import re
import shutil

# Toolchain directories a non-login shell lacks (login shells get them from the profile scripts).
TOOLCHAIN_DIRS = ("/opt/intel/oneapi/compiler/latest/bin", "$HOME/intel/oneapi/compiler/latest/bin",
                  "$HOME/.cargo/bin")
ONEAPI_HINT = ('put the oneAPI tools on PATH in the shell that runs this command: '
               'eval "$(python3 .laiath/scripts/machine_facts.py --path-export)" '
               'or source /opt/intel/oneapi/setvars.sh')
_GPU_TYPE = re.compile(r"^\s*Type\s*:\s*gpu\b", re.I | re.M)
_NOT_FOUND = re.compile(r"no such file or directory", re.I)


class SyclLsError(Exception):
    """sycl-ls is missing or failed; the message names the cause and, when missing, the fix."""


def find_tool(name: str, env: dict | None = None) -> str | None:
    """Absolute path of `name`: PATH first, then TOOLCHAIN_DIRS with $HOME expanded; None when absent."""
    env = os.environ if env is None else env
    found = shutil.which(name, path=env.get("PATH") or "")
    if found:
        return found
    home = env.get("HOME", "")
    for d in TOOLCHAIN_DIRS:
        found = shutil.which(name, path=d.replace("$HOME", home))
        if found:
            return found
    return None


def oneapi_lib_dirs(exe: str | None) -> list[str]:
    """Existing oneAPI shared-library directories (`compiler/*/lib`, `umf/latest/lib`, `tcm/latest/lib`)
    derived from a resolved `sycl-ls` executable path (`<oneapi>/compiler/<ver>/bin/sycl-ls`).
    Needed when `sycl-ls` is invoked from a non-login shell or under setgid `sg render -c` (which strips
    `LD_LIBRARY_PATH` while keeping `SETVARS_COMPLETED=1`)."""
    if not exe:
        return []
    bin_dir = os.path.dirname(os.path.abspath(exe))
    if os.path.basename(bin_dir) != "bin":
        return []
    comp_ver = os.path.dirname(bin_dir)
    comp_root = os.path.dirname(comp_ver)
    oneapi_root = os.path.dirname(comp_root) if os.path.basename(comp_root) == "compiler" else None
    cands = [os.path.join(comp_ver, "lib")]
    if oneapi_root:
        cands.extend([
            os.path.join(oneapi_root, "umf", "latest", "lib"),
            os.path.join(oneapi_root, "tcm", "latest", "lib"),
            os.path.join(oneapi_root, "compiler", "latest", "lib"),
        ])
    out: list[str] = []
    for c in cands:
        if os.path.isdir(c) and c not in out:
            out.append(c)
    return out


def not_found_error() -> SyclLsError:
    return SyclLsError("sycl-ls not found; " + ONEAPI_HINT)


def _tail(err: str, limit: int = 200) -> str:
    lines = [ln.strip() for ln in (err or "").strip().splitlines() if ln.strip()]
    return (lines[-1] if lines else "no stderr")[-limit:]


def check_sycl_ls(rc: int, out: str, err: str) -> str:
    """-> the stdout text of a usable `sycl-ls --verbose` run, else raise SyclLsError.

    rc 127, or an empty listing whose stderr says the program is missing: not found, with the fix command.
    rc other than 0 with no GPU block in the listing: `sycl-ls exited N: <last stderr line>`.
    rc other than 0 with a GPU block (some wrappers exit 1 after a usable listing) is accepted; the caller prints the
    rc through `rc_note`."""
    if rc == 127 or (not (out or "").strip() and _NOT_FOUND.search(err or "")):
        raise not_found_error()
    if rc != 0 and not _GPU_TYPE.search(out or ""):
        combined = (err or "") + ("\n" + out if out else "")
        hint = ""
        if ("UR_RESULT_ERROR_UNINITIALIZED" in combined or "cannot open shared object" in combined):
            if os.environ.get("SETVARS_COMPLETED") and "oneapi" not in (os.environ.get("LD_LIBRARY_PATH") or ""):
                hint = " (SETVARS_COMPLETED is set without oneAPI on LD_LIBRARY_PATH, e.g. after `sg render -c`: run `source <oneapi>/setvars.sh --force`)"
        raise SyclLsError("sycl-ls exited %d: %s%s" % (rc, _tail(err or out), hint))
    return out


def rc_note(rc: int, err: str) -> str:
    """The stderr line for an accepted non-zero exit; "" for rc 0."""
    return "" if rc == 0 else "sycl-ls exited rc %d but listed a GPU; using the listing (%s)" % (rc, _tail(err, 80))
