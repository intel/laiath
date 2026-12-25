#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unified temp root `<checkout>/.laiath/tmp/` and cache root `<checkout>/.laiath/cache/` (both gitignored).

Layout (`docs/harness/tmp-cache-layout.md`):
  tmp/run/<pid>-<rand>/   per-process TMPDIR with sentinels and a `.owner` stamp; swept after 24 h unless the owner lives
  tmp/s/<sid8>/           per-session dir (`session_dir`); swept after 7 d
  tmp/t/<task>/           per-task dir (`task_dir`); swept after 30 d
  tmp/shared/             cross-session, safe to share (`shared_dir`); never swept
  tmp/worktrees/, tmp/plan-explore/   via `scratch_dir`; never swept
  cache/<name>/           `cache_dir`; `$LAIATH_CACHE_DIR` replaces the root; only stamped subdirs are swept (30 d)
A sweep removes an entry only when it is older than its TTL AND its owner process is gone (the `.owner` stamp, or the
pid prefix of the name), so one session never deletes the directory of another live job.

Stdlib only; importing this module creates nothing, only the functions create directories. The hooks use the twin
`.claude/hooks/_tmp_layout.py` (same algorithms, pinned by a drift test).

Env `LAIATH_TMP_ROOT` replaces the whole `.laiath/tmp` base. It is test-only: a test points it at a private directory
so it never touches the real run root.

CLI: `python3 .laiath/scripts/laiath_tmp.py` prints the ensured run root; `--session-dir`, `--task-dir` and
`--cache-dir [NAME]` print that ensured path; `--sweep` removes stale entries and prints the count
(`--include-legacy` also removes unstamped `run/` dirs older than 7 d).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

SID_LEN = 8
OWNER_NAME = ".owner"
NO_TASK_PREFIX = "no-task-"
_SESSION_ENV = ("CLAUDE_CODE_SESSION_ID", "CLAUDE_SESSION_ID", "LAIATH_SESSION_ID")
_TTL_RUN, _TTL_SESSION, _TTL_TASK, _TTL_CACHE, _TTL_LEGACY = 86400, 7 * 86400, 30 * 86400, 30 * 86400, 7 * 86400
_LEGACY_WARNED: set[str] = set()
_LIVE: set[str] = set()   # realpaths made by this process: its own `sweep` never removes them

# Why every dir gets BOTH an empty `.laiath/` and an empty `.git/` (runner.md:174): the nearest-ancestor walks stop at
# `<d>/.laiath` (_claim_ledger.py project_root, _claim_step.py, inject-subagent-context.py, _hook_errors.py,
# _entry_capture.py) or at `isdir(<d>/.git)` (audit-loop-enforcer.py find_repo_root and ~23 other hook files). A private
# dir under `<repo>/.laiath/tmp/run/` without them would resolve to the REAL repo and touch its ledgers. An empty `.git/`
# is not a valid gitdir, so `git rev-parse` still climbs: `env()` adds GIT_CEILING_DIRECTORIES for that.
_SENTINELS = (".laiath", ".git")


def checkout_root() -> Path:
    return Path(__file__).resolve().parents[2]


def base() -> Path:
    override = os.environ.get("LAIATH_TMP_ROOT")
    return Path(override) if override else checkout_root() / ".laiath" / "tmp"


def ensure_sentinel(path) -> Path:
    path = Path(path)
    for name in _SENTINELS:
        (path / name).mkdir(parents=True, exist_ok=True)
    return path


def run_root() -> Path:
    root = base() / "run"
    root.mkdir(parents=True, exist_ok=True)
    return ensure_sentinel(root)


def scratch_dir(name: str) -> Path:
    d = base() / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def mkdtemp(prefix: str = "") -> str:
    d = tempfile.mkdtemp(prefix=f"{os.getpid()}-{prefix}", dir=str(run_root()))
    ensure_sentinel(d)
    write_owner(d)
    _LIVE.add(os.path.realpath(d))
    return d


def mkstemp(prefix: str = "", suffix: str = "") -> tuple[int, str]:
    # a file cannot carry a stamp: the pid is parsed from the name
    fd, p = tempfile.mkstemp(prefix=f"{os.getpid()}-{prefix}", suffix=suffix, dir=str(run_root()))
    _LIVE.add(os.path.realpath(p))
    return fd, p


def _inside(path: str, root: str) -> bool:
    path, root = os.path.realpath(path), os.path.realpath(root)
    return path == root or path.startswith(root.rstrip(os.sep) + os.sep)


def env(base_env=None) -> dict:
    out = dict(os.environ if base_env is None else base_env)
    root = run_root()
    cur = out.get("TMPDIR")
    tmp = cur if cur and _inside(cur, str(root)) else str(root)   # nested scoping keeps an inner TMPDIR
    for k in ("TMPDIR", "TEMP", "TMP"):
        out[k] = tmp
    ceiling = os.path.realpath(base())
    parts = [p for p in out.get("GIT_CEILING_DIRECTORIES", "").split(os.pathsep) if p]
    if ceiling not in parts:
        parts.append(ceiling)
    out["GIT_CEILING_DIRECTORIES"] = os.pathsep.join(parts)
    return out


def use_for_process() -> Path:
    e = env()
    for k in ("TMPDIR", "TEMP", "TMP", "GIT_CEILING_DIRECTORIES"):
        os.environ[k] = e[k]
    tempfile.tempdir = e["TMPDIR"]
    return run_root()


def _proc_start(pid: int):
    """Process start time in clock ticks (/proc/<pid>/stat field 22), else None (no /proc, or the pid is gone)."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8", errors="replace") as fh:
            data = fh.read()
        return int(data[data.rindex(")") + 2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _pid_alive(pid, pid_start=None) -> bool:
    """True when `pid` runs. With `pid_start` and a readable /proc the start ticks must match (guards pid reuse)."""
    try:
        pid = int(pid)
        if pid <= 0:
            return False
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass                      # exists, owned by another user
    except (OSError, ValueError, TypeError, OverflowError):
        return False
    if pid_start is not None:
        cur = _proc_start(pid)
        if cur is not None and cur != pid_start:
            return False
    return True


def _owner_pid() -> int:
    """Pid stamped on `s/` and `t/`: the parent, or this process when orphaned (ppid <= 1)."""
    pp = os.getppid()
    return os.getpid() if pp <= 1 else pp


def write_owner(path, sid=None, pid=None) -> Path:
    """(Re)stamp `<path>/.owner` (default pid: this process; `s/` and `t/` pass the long-lived parent, or their own pid when orphaned).
    A CLI caller stamps its invoking shell, so a CLI-only dir is protected by TTL (7 d for `s/`, 30 d for `t/`, refreshed by every call).
    Every call refreshes the mtime (= last use)."""
    path = Path(path)
    pid = os.getpid() if pid is None else pid
    body = {"v": 1, "pid": pid, "sid": sid, "start": int(time.time()), "pid_start": _proc_start(pid)}
    tmp = path / (OWNER_NAME + f".{pid}.tmp")
    try:
        tmp.write_text(json.dumps(body), encoding="utf-8")
        os.replace(tmp, path / OWNER_NAME)
    except OSError:
        pass
    return path


def _read_owner(path):
    try:
        with open(os.path.join(path, OWNER_NAME), encoding="utf-8") as fh:
            d = json.load(fh)
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def _safe_sid(sid) -> str:
    return "".join(c if (c.isalnum() and c.isascii()) or c in "_-" else "_" for c in str(sid))[:64]


def session_id(payload=None, env=None):
    """The single distinct session env value, else payload["session_id"], else None."""
    env = os.environ if env is None else env
    vals = {str(env.get(k, "")).strip() for k in _SESSION_ENV}
    vals.discard("")
    if len(vals) == 1:
        return vals.pop()
    if isinstance(payload, dict):
        sid = payload.get("session_id")
        if isinstance(sid, str) and sid.strip():
            return sid.strip()
    return None


def session_key(payload=None, env=None) -> str:
    sid = session_id(payload, env)
    return _safe_sid(sid)[:SID_LEN] if sid else f"p{os.getppid()}"


def _task_ref(root, sid, env):
    laiath = os.path.join(str(root), ".laiath")
    paths = []
    if sid:
        paths.append(os.path.join(laiath, ".sessions", _safe_sid(sid)[:64] + ".task"))
        if str(env.get("LAIATH_HEADLESS_GOAL", "")) == "1":
            paths.append(os.path.join(laiath, ".current-task"))
    else:
        paths.append(os.path.join(laiath, ".current-task"))
    for p in paths:
        try:
            with open(p, encoding="utf-8") as fh:
                ref = fh.read(4096).strip()
        except OSError:
            continue
        if ref:
            return ref
    return ""


def task_key(root=None, payload=None, env=None) -> str:
    env = os.environ if env is None else env
    root = checkout_root() if root is None else root
    sid = session_id(payload, env)
    ref = _task_ref(root, sid, env).replace("\\", "/").rstrip("/")
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", ref.rsplit("/", 1)[-1])[:64] if ref else ""
    if name in ("", ".", ".."):
        return NO_TASK_PREFIX + session_key(payload, env)
    return name


def _ensure(path: Path, sid=None, stamp=True, pid=None) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    if stamp:
        write_owner(path, sid, pid)
    return path


def session_dir(payload=None, env=None) -> Path:
    return _ensure(base() / "s" / session_key(payload, env), session_id(payload, env), pid=_owner_pid())


def task_dir(root=None, payload=None, env=None) -> Path:
    return _ensure(base() / "t" / task_key(root, payload, env), session_id(payload, env), pid=_owner_pid())


def shared_dir() -> Path:
    return _ensure(base() / "shared", stamp=False)


def cache_root(env=None) -> Path:
    """`env` (a mapping) replaces `os.environ` for the `LAIATH_CACHE_DIR` lookup; nothing is mutated."""
    override = (os.environ if env is None else env).get("LAIATH_CACHE_DIR")
    return Path(override) if override else checkout_root() / ".laiath" / "cache"


def cache_dir(name=None, legacy=None, env=None) -> Path:
    """Cache subdir `name` under the one cache root. Never stamped here (a cache is kept until it is stamped by its
    owner with `write_owner`). `legacy` (a Path) is returned instead, with one stderr line per process, when the new
    subdir does not exist and the legacy one does; nothing is moved or copied. `env` is passed to `cache_root`."""
    root = cache_root(env)
    if name:
        parts = Path(name).parts
        if Path(name).is_absolute() or ".." in parts:
            raise ValueError(f"cache name must be relative without '..': {name!r}")
        new = root.joinpath(*parts)
    else:
        new = root
    if legacy is not None and not new.exists() and Path(legacy).exists():
        key = str(legacy)
        if key not in _LEGACY_WARNED:
            _LEGACY_WARNED.add(key)
            print(f"laiath: using legacy cache {legacy}; new default is {new}; nothing was moved "
                  "(copy it or set LAIATH_CACHE_DIR)", file=sys.stderr)
        return Path(legacy)
    new.mkdir(parents=True, exist_ok=True)
    return new


# at most 7 digits: a pid, never a date such as `20261224-foo` (that stays legacy-kept)
_PID_PREFIX = re.compile(r"^(\d{1,7})-")
# `mkdtemp` names a dir `<pid>-<prefix><8 random chars>`; an unstamped dir without that tail was not made by this tool
_RAND_TAIL = re.compile(r"[a-z0-9_]{8}$")


def _pid_named(name: str, is_dir: bool):
    """The `_PID_PREFIX` match when `name` has the form this tool creates (a dir also needs the random tail), else None."""
    m = _PID_PREFIX.match(name)
    return m if m and (not is_dir or _RAND_TAIL.search(name)) else None


def _owner_gone(e, use_name: bool) -> bool:
    """True when the entry's owner is provably dead. Stamped dir: `.owner`; else (run/ only) the pid prefix of the name."""
    if e.is_dir(follow_symlinks=False):
        o = _read_owner(e.path)
        if o is not None:
            return not _pid_alive(o.get("pid"), o.get("pid_start"))
    m = _pid_named(e.name, e.is_dir(follow_symlinks=False)) if use_name else None
    return not _pid_alive(int(m.group(1))) if m else True


def _sweep_dir(root: Path, min_age_s: float, keep_names: frozenset, *, mode: str = "plain", legacy_age_s=None) -> int:
    """mode `plain`: age only (scratch). `run`: age + owner gone; an unstamped dir without a pid prefix is legacy and kept
    (removed only when older than `legacy_age_s`, if given). `stamped`: only dirs carrying `.owner`; age = newest of the dir
    and its stamp; the owner must be gone."""
    now = time.time()
    cutoff = now - min_age_s
    cur = os.environ.get("TMPDIR")
    removed = 0
    try:
        entries = list(os.scandir(root))
    except FileNotFoundError:
        return 0
    for e in entries:
        if e.name in keep_names:
            continue
        real = os.path.realpath(e.path)
        if real in _LIVE or (cur and _inside(cur, e.path)):
            continue
        try:
            st = e.stat(follow_symlinks=False)
            is_dir = e.is_dir(follow_symlinks=False)
            mtime = st.st_mtime
            if mode == "stamped":
                if not is_dir or _read_owner(e.path) is None:
                    continue
                try:
                    mtime = max(mtime, os.stat(os.path.join(e.path, OWNER_NAME)).st_mtime)
                except OSError:
                    pass
            if mtime > cutoff:
                continue
            if mode in ("run", "stamped"):
                stamped = is_dir and _read_owner(e.path) is not None
                legacy = is_dir and not stamped and not _pid_named(e.name, True)
                if legacy:
                    if legacy_age_s is None or mtime > now - legacy_age_s:
                        continue
                elif not _owner_gone(e, mode == "run"):
                    continue
            if is_dir:
                shutil.rmtree(e.path, ignore_errors=True)
            else:
                os.unlink(e.path)   # a file or a symlink: the link itself, never its target
            removed += 1
        except OSError:
            continue
    return removed


def sweep(min_age_s: float = 86400, include_legacy: bool = False) -> int:
    return _sweep_dir(run_root(), min_age_s, frozenset(_SENTINELS), mode="run",
                      legacy_age_s=_TTL_LEGACY if include_legacy else None)


def sweep_all(legacy: bool = False) -> dict:
    """Sweep run/ (24 h), s/ (7 d), t/ (30 d) and the cache root (30 d). Creates nothing."""
    out = {"run": 0, "s": 0, "t": 0, "cache": 0}
    if (base() / "run").is_dir():
        out["run"] = sweep(_TTL_RUN, include_legacy=legacy)
    out["s"] = _sweep_dir(base() / "s", _TTL_SESSION, frozenset(), mode="stamped")
    out["t"] = _sweep_dir(base() / "t", _TTL_TASK, frozenset(), mode="stamped")
    out["cache"] = _sweep_dir(cache_root(), _TTL_CACHE, frozenset(), mode="stamped")
    return out


def sweep_scratch(name: str, min_age_s: float = 604800) -> int:
    return _sweep_dir(scratch_dir(name), min_age_s, frozenset())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="print the unified run root; --sweep removes stale entries")
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--include-legacy", action="store_true", help="with --sweep: also remove unstamped run/ dirs older than 7 d")
    ap.add_argument("--session-dir", action="store_true")
    ap.add_argument("--task-dir", action="store_true")
    ap.add_argument("--cache-dir", nargs="?", const="", default=None, metavar="NAME")
    args = ap.parse_args(argv)
    if args.sweep:
        print(sum(sweep_all(legacy=args.include_legacy).values()))
    elif args.session_dir:
        print(session_dir())
    elif args.task_dir:
        print(task_dir())
    elif args.cache_dir is not None:
        print(cache_dir(args.cache_dir or None))
    else:
        print(run_root())
    return 0


if __name__ == "__main__":
    sys.exit(main())
