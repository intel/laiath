#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Credential-scrubbed child environment for pr-review (R4) processes (FIX11; plan.md section 17 CW4, DA-13).

`for_task(task_dir, env)` returns `dict(env)` untouched for every task type except `pr-review`; for a pr-review task
it returns `scrub(env, scratch)` with a fresh scratch dir per call and prints one `CHILD-ENV` echo line (names only,
never a value). Stdlib + `task_types` only.
"""
from __future__ import annotations

import atexit
import os
import re
import shlex
import shutil
import site
import sys
from pathlib import Path
from typing import Mapping

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import laiath_tmp  # noqa: E402
import task_types  # noqa: E402

KEEP_EXACT = frozenset("""PATH PATHEXT SYSTEMROOT SYSTEMDRIVE WINDIR COMSPEC TEMP TMP TMPDIR GIT_CEILING_DIRECTORIES OS NUMBER_OF_PROCESSORS
PROCESSOR_ARCHITECTURE PROCESSOR_IDENTIFIER PROCESSOR_LEVEL PROCESSOR_REVISION PROGRAMFILES PROGRAMFILES(X86)
PROGRAMW6432 COMMONPROGRAMFILES COMMONPROGRAMFILES(X86) COMMONPROGRAMW6432 PROGRAMDATA LOCALAPPDATA USERNAME USER
LOGNAME SHELL LANG LANGUAGE TERM TZ PWD SHLVL INCLUDE LIB LIBPATH CPATH LIBRARY_PATH LD_LIBRARY_PATH
PKG_CONFIG_PATH CMAKE_PREFIX_PATH CC CXX AR CFLAGS CXXFLAGS LDFLAGS RUSTFLAGS RUSTC RUSTDOC RUSTC_WRAPPER
PYTHONPATH PYTHONIOENCODING PYTHONUTF8 PYTHONDONTWRITEBYTECODE PYTHONUSERBASE VIRTUAL_ENV ORIGINAL_PATH""".split())

KEEP_PREFIX = tuple("""LAIATH_ CARGO_ RUSTUP_ RUST_ ONEAPI_ CMPLR_ SYCL_ ZE_ UR_ IGC_ NEO_ OCL_ MKL TBB DPL_ DNNL ONEDNN
INTEL_ UMF_ CCL_ I_MPI_ LC_ CONDA_ PYTEST_ MSYS MINGW VSCMD_ VSINSTALLDIR VS1 VCTOOLS VCINSTALL WINDOWSSDK UCRT
UNIVERSALCRT FRAMEWORK EXTENSIONSDK DEVENV""".split())

DROP_RE = re.compile(r"TOKEN|SECRET|PASSW|CREDENTIAL|API_?KEY|PRIVATE_KEY|ASKPASS|AUTH_SOCK|AGENT_PID", re.I)
USERINFO_RE = re.compile(r"(?i)\b[a-z][a-z0-9+.-]*://[^/\s@]+@")  # URL userinfo in a kept variable's value
DROP_PREFIX = ("GH_", "GITHUB_", "GIT_", "GCM_", "SSH_", "VSCODE_")
PREFIX_EXEMPT = frozenset(("GIT_CEILING_DIRECTORIES",))  # a kept name under a dropped prefix: stops git rev-parse at .laiath/tmp


def _kept(name: str) -> bool:
    u = name.upper()
    if not (u in KEEP_EXACT or u.startswith(KEEP_PREFIX)):
        return False
    return not (DROP_RE.search(u) or (u.startswith(DROP_PREFIX) and u not in PREFIX_EXEMPT))


def scrub(env: Mapping[str, str], scratch: Path) -> tuple[dict[str, str], list[str]]:
    scratch = Path(scratch)
    win = os.name == "nt"
    out = {k: v for k, v in env.items() if _kept(k) and not USERINFO_RE.search(str(v))}
    upper = {k.upper(): k for k in out}

    def pin(name: str, default: str) -> None:
        if name not in upper:
            out[name] = default
            upper[name] = name

    def setv(name: str, value: str) -> None:
        old = upper.get(name.upper())
        if old is not None:
            del out[old]
        out[name] = value
        upper[name.upper()] = name

    home = Path.home()
    # pin the real tool homes before HOME moves
    pin("CARGO_HOME", str(home / ".cargo"))
    pin("RUSTUP_HOME", str(home / ".rustup"))
    pin("PYTHONUSERBASE", site.getuserbase())
    pin("PYTHONUTF8", "1")
    pin("PYTHONIOENCODING", "utf-8")
    if not win:
        pin("LAIATH_MODEL_DIR", str(home / "laiath-models"))

    fake_home = scratch / "home"
    dirs = [fake_home, scratch / "gh"] + [scratch / "xdg" / n for n in ("config", "data", "state", "cache")]
    if win:
        dirs.append(scratch / "appdata")
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
    gitconfig = scratch / "gitconfig"
    gitconfig.write_text("", encoding="utf-8")

    setv("HOME", str(fake_home))
    if win:
        setv("USERPROFILE", str(fake_home))
        setv("APPDATA", str(scratch / "appdata"))
    setv("XDG_CONFIG_HOME", str(scratch / "xdg" / "config"))
    setv("XDG_DATA_HOME", str(scratch / "xdg" / "data"))
    setv("XDG_STATE_HOME", str(scratch / "xdg" / "state"))
    setv("XDG_CACHE_HOME", str(scratch / "xdg" / "cache"))
    setv("GIT_CONFIG_GLOBAL", str(gitconfig))
    setv("GIT_CONFIG_NOSYSTEM", "1")
    setv("GIT_CONFIG_COUNT", "1")
    setv("GIT_CONFIG_KEY_0", "credential.helper")
    setv("GIT_CONFIG_VALUE_0", "")
    setv("GIT_TERMINAL_PROMPT", "0")
    setv("GCM_INTERACTIVE", "never")
    setv("GH_CONFIG_DIR", str(scratch / "gh"))
    setv("GH_PROMPT_DISABLED", "1")
    # cmd.exe must not run a PR-tracked cargo.bat/cargo.exe from the current directory first
    setv("NoDefaultCurrentDirectoryInExePath", "1")
    # proxy URLs stay dropped; loopback must bypass a system (registry) proxy or urllib gets the proxy's 403
    setv("NO_PROXY", "127.0.0.1,localhost,::1")
    if not win:
        out["no_proxy"] = "127.0.0.1,localhost,::1"

    out_upper = {k.upper() for k in out}
    dropped = sorted(k for k in env if k.upper() not in out_upper)
    return out, dropped


GITHUB_CRED_EXACT = frozenset(("GH_TOKEN", "GITHUB_TOKEN", "GH_ENTERPRISE_TOKEN", "GITHUB_ENTERPRISE_TOKEN"))
GITHUB_CRED_RE = re.compile(r"^(GH|GITHUB)_\w*(TOKEN|PAT|PASSWORD|SECRET)\w*$")


def github_credential_names(env: Mapping[str, str]) -> list[str]:
    """Sorted names (upper-cased compare) of non-empty GitHub credential-looking variables. Names only, never values.

    The user's rule (ask-user Q2) also matches names such as GITHUB_PATH (GitHub Actions always sets it), so a
    pr-review run under Actions is refused; accepted locally and in a headless quality-test run.
    """
    return sorted(k for k, v in env.items()
                  if v and (k.upper() in GITHUB_CRED_EXACT or GITHUB_CRED_RE.match(k.upper())))


def refusal_line(task_dir, env: Mapping[str, str]) -> str | None:
    """pr-review only: the `REFUSED github-credential-in-env names=<names>` line, else None."""
    if task_types.pipeline(task_types.task_type(task_dir)) != "pr-review":
        return None
    names = github_credential_names(env)
    return f"REFUSED github-credential-in-env names={','.join(names)}" if names else None


def for_task(task_dir, env: Mapping[str, str]) -> dict[str, str]:
    if task_types.pipeline(task_types.task_type(task_dir)) != "pr-review":
        return dict(env)
    scratch = Path(laiath_tmp.mkdtemp(prefix="laiath-childenv-"))
    atexit.register(shutil.rmtree, scratch, True)
    out, dropped = scrub(env, scratch)
    print(f"CHILD-ENV scrub=pr-review kept={len(out)} dropped={','.join(dropped)} home={scratch / 'home'}",
          flush=True)
    return out


def remote_line(task_dir, exec_wrapper: str) -> str | None:
    """pr-review only: the `CHILD-ENV scrub=pr-review-remote ...` line of a non-local gpu exec wrapper (HG-018), else None.
    The transport keeps the caller env (HG-007); the line only reports that state."""
    if task_types.pipeline(task_types.task_type(task_dir)) != "pr-review":
        return None
    try:
        first = (shlex.split(exec_wrapper) or [""])[0]
    except ValueError:
        first = exec_wrapper.split(None, 1)[0] if exec_wrapper.strip() else ""
    return f"CHILD-ENV scrub=pr-review-remote transport=caller-env box-env=login wrapper={first}"
