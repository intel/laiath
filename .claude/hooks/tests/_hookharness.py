#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Shared test harness: `load_hook`/`_patched`/`run_main`/`_scratch_repo` and the
`HERE`/`HOOKS_DIR`/`LIVE_HOOKS_DIR`/`REPO_ROOT` path constants, recomputed
from THIS module's own file location (not assumed relative to any one
caller's position).

`HOOKS_DIR` is a SNAPSHOT of `.claude/hooks/` (see `_hooksnapshot.py`), taken
once per process the first time this module is imported without an
inherited, still-fresh `LAIATH_HOOK_SNAPSHOT_DIR` -- this hardens every
`load_hook()` call against another agent concurrently editing the live tree
mid-run. An inherited snapshot dir is sanity-checked
(`_hooksnapshot.snapshot_is_fresh`) before reuse: a corrupted/tampered copy
or a manifest past its staleness bound triggers a fresh re-snapshot instead
of blind reuse. The staleness bound is skipped when `LAIATH_HOOK_SNAPSHOT_OWNER_PID`
(set by `run_tests.py`'s `_take_snapshot`) names a still-alive process --
a long-running parent's own snapshot shouldn't be rejected just for being
older than the bound. If an inherited snapshot IS rejected,
this process prints a stderr warning and takes its own fresh snapshot
instead -- a silent fallback here would mean this child now tests a
DIFFERENT tree than whatever the parent's own drift check compares against.
`LIVE_HOOKS_DIR` is the real, live `.claude/hooks/` path, for the small
number of tests that genuinely need live-tree truth (existence checks,
drift detection) rather than the frozen snapshot. `REPO_ROOT` stays the
live repo root -- only `HOOKS_DIR` is snapshot-backed; a hook loaded via
`load_hook()` that resolves its OWN repo root (by walking up from its own
`__file__` or from a `cwd` inside the snapshot) will see `<snapshot>/.git`
and resolve to the snapshot root, not the live repo -- intentional, see the
accepted trade-off of the snapshot design.

Not collected by pytest (no `test_` prefix). Every other file in this tree
imports from here instead of redefining its own copy.

No external dependencies — stdlib only.
"""

from __future__ import annotations

import atexit
import contextlib
import importlib.util
import io
import json
import os
import re
import signal
import sys
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr

import _hooksnapshot

HERE = os.path.dirname(os.path.abspath(__file__))
LIVE_HOOKS_DIR = os.path.join(HERE, "..")
REPO_ROOT = os.path.abspath(os.path.join(LIVE_HOOKS_DIR, "..", ".."))

# A test file run directly (`cd tests/<dir> && python3 test_x.py`) has neither `LAIATH_HOOK_TEST_CHECKOUT` nor the
# repo root as cwd (both come from `run_tests.py`), so a hook subprocess resolves its repo root from the cwd and
# creates `<cwd>/.laiath/` (telemetry, hook-error log) under the tests tree. Give a direct run what `run_tests.py`
# gives it: cwd = the checkout and the checkout named as the guarded one (`setdefault` keeps the runner's value).
os.environ.setdefault("LAIATH_HOOK_TEST_CHECKOUT", REPO_ROOT)
if os.path.realpath(os.getcwd()) != os.path.realpath(REPO_ROOT):
    os.chdir(REPO_ROOT)

_snapshot_dir = os.environ.get("LAIATH_HOOK_SNAPSHOT_DIR")
_inherited_manifest = None
_rejected_inherited_dir = None
if _snapshot_dir and os.path.isfile(os.path.join(_snapshot_dir, "SNAPSHOT.json")):
    try:
        with open(os.path.join(_snapshot_dir, "SNAPSHOT.json"),
                  encoding="utf-8") as _f:
            _candidate = json.load(_f)
    except (OSError, ValueError):
        _candidate = None  # corrupted/unreadable manifest -> re-snapshot
    # A still-alive owning parent (`LAIATH_HOOK_SNAPSHOT_OWNER_PID`, set by
    # `run_tests.py`'s `_take_snapshot`) means the age-staleness bound
    # shouldn't reject this snapshot just for being a long-running parent's
    # -- that bound exists to catch an ORPHANED env var left behind by a
    # now-dead process, not a legitimately long-lived run.
    _owner_pid = os.environ.get("LAIATH_HOOK_SNAPSHOT_OWNER_PID")
    _owner_alive = False
    if _owner_pid and _owner_pid.isdigit():
        try:
            os.kill(int(_owner_pid), 0)
            _owner_alive = True
        except OSError:
            _owner_alive = False
    if _hooksnapshot.snapshot_is_fresh(_candidate, skip_age_check=_owner_alive):
        _inherited_manifest = _candidate
    else:
        _rejected_inherited_dir = _snapshot_dir
elif _snapshot_dir:
    # Env var present but no SNAPSHOT.json at all -- also a rejection, not a
    # silent "nothing was inherited".
    _rejected_inherited_dir = _snapshot_dir

if _rejected_inherited_dir is not None:
    # A silent fallback here would mean this child now tests a
    # DIFFERENT tree than whatever the parent's own drift check is comparing
    # against, and the child's own atexit exit-3-on-drift would get counted
    # as a plain FAIL by `run_tests.py`'s `rc == 0` gate -- surface it.
    sys.stderr.write(
        "WARNING: inherited LAIATH_HOOK_SNAPSHOT_DIR=%r was rejected "
        "(stale, tampered, corrupted, or missing its SNAPSHOT.json); this "
        "process is taking its OWN fresh snapshot instead of reusing the "
        "parent's -- it will now test a DIFFERENT tree than whatever the "
        "parent's own drift check compares against.\n" % _rejected_inherited_dir)
    sys.stderr.flush()

if _inherited_manifest is not None:
    _snapshot_manifest = _inherited_manifest
else:
    _snapshot_dir, _snapshot_manifest = _hooksnapshot.make_snapshot_checked(
        LIVE_HOOKS_DIR, REPO_ROOT)
    os.environ["LAIATH_HOOK_SNAPSHOT_DIR"] = _snapshot_dir

    def _term_cleanup(signum, _frame, _dir=_snapshot_dir):
        # A bare run killed by SIGTERM/SIGHUP skips atexit (E53b): remove this run's snapshot here, then exit with the signal's code.
        _hooksnapshot.remove_snapshot(_dir)
        os._exit(128 + signum)

    for _sig_name in ("SIGTERM", "SIGHUP"):
        _sig = getattr(signal, _sig_name, None)
        try:
            if _sig is not None and signal.getsignal(_sig) == signal.SIG_DFL:   # never replace a handler the caller installed
                signal.signal(_sig, _term_cleanup)
        except (ValueError, OSError):                                           # not the main thread
            pass

    @atexit.register
    def _cleanup_hook_snapshot():
        drift = _hooksnapshot.live_drift(_snapshot_manifest, REPO_ROOT)
        _hooksnapshot.remove_snapshot(_snapshot_dir)
        if drift:
            sys.stderr.write(
                "WARNING: .claude/hooks/ (or the tracked settings/scripts "
                "files) changed on disk during this test run (snapshot %s); "
                "drifted path(s): %s -- forcing a non-zero exit (source "
                "unstable, verdict withheld) regardless of the test "
                "result.\n" % (_snapshot_dir, ", ".join(drift))
            )
            sys.stdout.flush()
            sys.stderr.flush()
            # `run_tests.py` has its own snapshot-diff/re-run machinery for
            # the subprocess-per-file path; this atexit hook is the ONLY
            # backstop for a bare `python3 <file>.py` invocation, which has
            # no caller to re-run anything against a fresh snapshot. We
            # can't tell from here whether the pending exit code (already
            # decided by e.g. unittest's own `sys.exit()`) was a pass or a
            # fail, so -- matching this repo's existing exit-3 philosophy
            # (WRITING_TESTS.md: source instability preempts reporting a
            # pass/fail verdict) -- force exit 3 unconditionally on any
            # detected drift. `os._exit` is required here (not `sys.exit`):
            # atexit callbacks run after the pending exit code has already
            # been latched, so only a hard process-level exit can override
            # it.
            os._exit(3)

HOOKS_DIR = _snapshot_manifest["hooks_dir"]
SNAPSHOT_DIR = _snapshot_dir
SNAPSHOT_MANIFEST = _snapshot_manifest
import _tmpscope  # noqa: E402,F401  (every mkdtemp below lands in a directory removed at exit)

def load_hook(filename: str):
    """Import a hyphenated hook module by path (not importable as a package)."""
    path = os.path.join(HOOKS_DIR, filename)
    mod_name = "hook_" + re.sub(r"[^0-9a-zA-Z_]", "_", filename)
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None, filename
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def _patched(mod, patches: dict):
    """Temporarily set module attributes, restoring originals afterwards."""
    sentinel = object()
    saved = {k: getattr(mod, k, sentinel) for k in patches}
    try:
        for k, v in patches.items():
            setattr(mod, k, v)
        yield
    finally:
        for k, old in saved.items():
            if old is sentinel:
                delattr(mod, k)
            else:
                setattr(mod, k, old)


@contextlib.contextmanager
def _patched_env(env: dict):
    """Temporarily set `os.environ` entries, restoring originals afterwards."""
    saved = {k: os.environ.get(k) for k in env}
    try:
        for k, v in env.items():
            os.environ[k] = v
        yield
    finally:
        for k, old in saved.items():
            if old is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = old


SEAL_KEY_ENV = "CLAIM_AUDIT_SEAL_KEY_FILE"      # `_claim_ledger.KEY_FILE_ENV`: names the seal key file; wins over the schema path in every form
SEAL_KEY_NAME = "seal.key"


def provision_seal_key(home: str) -> str:
    """Create a 32-byte seal key file in `home` (`<home>/.laiath/.claim-audit/seal.key`, directory 0700, file 0600) and return its path.
    The seal is on in the shipped schema (CA-5, ) and a writer never mints a key (UD-8), so a test home needs a key of its own
    or every ledger write records a `hook_gap(seal_key_missing)` row and a stderr line. Idempotent: an existing 32-byte key is kept."""
    d = os.path.join(home, ".laiath", ".claim-audit")
    os.makedirs(d, mode=0o700, exist_ok=True)
    path = os.path.join(d, SEAL_KEY_NAME)
    if not (os.path.isfile(path) and os.path.getsize(path) == 32):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o600)   # binary: a text-mode write turns a 0x0A key byte into CRLF (33+ bytes), which the binary key read rejects
        try:
            os.write(fd, os.urandom(32))
        finally:
            os.close(fd)
    return path


def seal_key_env(home: str) -> dict:
    """The env mapping (`SEAL_KEY_ENV` -> a key file in `home`) for a test that builds its own home and runs a hook or the library with it."""
    return {SEAL_KEY_ENV: provision_seal_key(home)}


@contextlib.contextmanager
def no_seal_key():
    """Opt out of the harness key: inside the block the seal key file does not exist (the env names a file that is never created), so the
    behaviour of a missing key (`hook_gap(seal_key_missing)`, rows written unsealed) can be tested. Restores the previous value."""
    d = tempfile.mkdtemp()
    try:
        with _patched_env({SEAL_KEY_ENV: os.path.join(d, "absent", SEAL_KEY_NAME)}):
            yield
    finally:
        try:
            os.rmdir(d)
        except OSError:
            pass


def _install_default_seal_key():
    """Every test process gets a key of its own: a throwaway home under the temp dir holds it, `SEAL_KEY_ENV` names it for this process and
    for every hook subprocess a test starts with the inherited environment. A caller that sets the variable itself (a test of the key
    provisioner, a test home with its own key) overrides it; `no_seal_key()` opts out."""
    home = tempfile.mkdtemp(prefix="hookharness-seal-")
    os.environ[SEAL_KEY_ENV] = provision_seal_key(home)
    os.environ.setdefault("LAIATH_HOOK_REPEAT_OFF", "1")        # tests that deny repeatedly in one project dir pin the first-denial text; batch 5b tests the repeat form with the switch off
    os.environ.setdefault("LAIATH_HOOK_DETAIL_INLINE", "1")     # tests that pin the full message text see it inline; the file mode has its own test

    @atexit.register
    def _remove_default_seal_key():
        import shutil
        shutil.rmtree(home, ignore_errors=True)


_install_default_seal_key()


def own_seal_key_placement(testcase):
    """For a test class that places its own keys (a test project root with the schema key path, the per-session key files, the per-run override of
    its own): drop the harness default key for the test and restore it afterwards (also when the test pops or sets the variable itself)."""
    saved = os.environ.pop(SEAL_KEY_ENV, None)

    def restore():
        if saved is None:
            os.environ.pop(SEAL_KEY_ENV, None)
        else:
            os.environ[SEAL_KEY_ENV] = saved
    testcase.addCleanup(restore)


def scratch_home():
    """A tmp HOME whose `~/.claude/tasks` exists: returns `(home, tasks_root,
    env)`, `env` being the `run_main(env=...)` mapping (HOME, and USERPROFILE
    for Windows, and the seal key file of this home, `provision_seal_key`) that
    points every `os.path.expanduser("~")` there."""
    home = tempfile.mkdtemp()
    tasks_root = os.path.join(home, ".claude", "tasks")
    os.makedirs(tasks_root)
    return home, tasks_root, {"HOME": home, "USERPROFILE": home, **seal_key_env(home)}


def run_main(mod, payload: dict, patches: dict | None = None, env: dict | None = None):
    """Drive a hook's main() with `payload` on stdin, capturing the decision.

    Returns (exit_code, decision_dict_or_None). Decision is parsed from stdout;
    None means the hook exited silently (pass-through).

    `env` temporarily sets `os.environ` entries for the call. Module-attribute
    `patches` only affect the in-process module; environment variables also
    reach any subprocess the hook spawns.
    """
    stdin = io.StringIO(json.dumps(payload))
    stdout, stderr = io.StringIO(), io.StringIO()
    code = 0
    old_stdin = sys.stdin
    sys.stdin = stdin
    try:
        with _patched(mod, patches or {}), _patched_env(env or {}), \
                redirect_stdout(stdout), redirect_stderr(stderr):
            try:
                mod.main()
            except SystemExit as e:
                code = e.code if isinstance(e.code, int) else 0
    finally:
        sys.stdin = old_stdin
    out = stdout.getvalue().strip()
    return code, (json.loads(out) if out else None)


def _scratch_repo():
    """A tmp dir that `find_repo_root` will accept as a repo root."""
    root = tempfile.mkdtemp()
    os.makedirs(os.path.join(root, ".git"))
    return root
