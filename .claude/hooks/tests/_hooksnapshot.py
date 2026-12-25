#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Snapshot-based test isolation for `.claude/hooks/` (hardening the hook
test suite against concurrent `.claude/hooks/` edits).

`_hookharness.py` imports this to give every test process one fixed, hashed,
identifiable copy of `.claude/hooks/` to load hook modules from, instead of
the live (possibly concurrently-edited-by-another-agent) tree. `run_tests.py`
uses it directly to take the snapshot once for a whole run, detect drift
against the live tree afterwards, and re-run against a fresh snapshot when
drift is found.

The manifest's `files` dict is keyed by REPO-RELATIVE path (e.g.
`.claude/hooks/foo.py`, `.claude/settings.json`, `.laiath/scripts/task.py`)
-> sha256 hex digest, so hooks-dir files, the tracked settings file, and the
tracked `.laiath/scripts/` files are all hashed/manifested/drift-checked by
one mechanism. That shared mechanism gives
all three categories the same DRIFT-DETECTION guarantee, but NOT the same
ISOLATION guarantee: hooks-dir files are both copied into the snapshot and
read back from it (`_hookharness.HOOKS_DIR`/`load_hook`), so a concurrent
edit mid-run is invisible to a test. The tracked settings file and
`.laiath/scripts/` files are copied into the snapshot for hashing/drift-
detection only -- the test fixtures that actually use them
(`test_hook_compile_check.py`'s settings read,
`laiath_scripts/smoke_design_scaffold_skip.py`,
`laiath_scripts/smoke_touched_files_filter.py`, ...) still read the LIVE copy directly, never the
snapshot copy. So for those two categories, drift is *detected* after the
fact but not *isolated* during the run: the TOCTOU window closed for
hooks-dir files is still open for settings.json/`.laiath/scripts/`
specifically (an edit-then-revert during a run could still produce a false
green there, even though hooks themselves are fully isolated). This is a
named, accepted residual risk, not an oversight --
don't "fix" it by widening what's tracked.

No import-time side effects -- `make_snapshot`/`make_snapshot_checked`/
`live_drift`/`manifest_drift`/`newest_mtime`/`wait_quiet`/`snapshot_is_fresh`/
`remove_snapshot` are plain functions, called explicitly by the caller.
Stdlib only.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
import sys
import time
from datetime import datetime, timezone

# The unified temp root helper lives in the live checkout (`<checkout>/.laiath/scripts/laiath_tmp.py`); this file sits in
# `<checkout>/.claude/hooks/tests/`, so the path is derived from `__file__` and works for any `live_repo_root` argument.
# Appended (not inserted first) so no other script in that directory can shadow a module the caller already imports.
_LIVE_SCRIPTS = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".laiath", "scripts"))
if _LIVE_SCRIPTS not in sys.path:
    sys.path.append(_LIVE_SCRIPTS)
import laiath_tmp  # noqa: E402

_EXCLUDED_DIRS = ("tests", "__pycache__")

# Repo-relative path of the tracked settings file. Hashed/manifested/drift-
# checked the same way hooks-dir files are, so a hook-side consumer loading
# it from the snapshot and a test-side consumer reading the live copy (e.g.
# `test_hook_compile_check.py`) can't silently diverge mid-run without it
# being caught as drift.
TRACKED_SETTINGS = ".claude/settings.json"

# `.laiath/scripts/` files confirmed loaded live by test fixtures
# (the `laiath_scripts/` smoke tests, `test_implement_dispatch_gate.py`,
# `test_hook_errors.py`) -- brought into the same snapshot+hash+drift
# treatment as the hooks dir gets.
TRACKED_SCRIPTS = (
    ".laiath/scripts/task.py",
    ".laiath/scripts/task_store.py",
    ".laiath/scripts/task_cmds.py",
    ".laiath/scripts/task_laiath.py",
    ".laiath/scripts/scope_validate.py",
    ".laiath/scripts/validation_status.py",
    ".laiath/scripts/laiath_tmp.py",   # validation_status.py and other copied scripts import it inside a snapshot test
    ".laiath/scripts/sweep_state.py",  # inject-subagent-context.py multibox_advisory imports it from the snapshot's own .laiath/scripts
    ".laiath/scripts/gpu_target.py",   # imported by sweep_state.dispatch_note
)


_TRACKED_EXTENSIONS = (".py", ".json")


def _discover_files(root: str) -> list[str]:
    """Paths relative to `root`, restricted to `*.py`/`*.json` files
    (non-code files like `README.md` don't affect test
    behavior, so hashing/drift-checking them is pure false-positive cost --
    a concurrent agent's docs-only edit would otherwise force a full rerun
    or a spurious exit-3), excluding `tests/` and `__pycache__/` anywhere in
    the tree. Sorted for determinism."""
    out = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in _EXCLUDED_DIRS]
        for fn in filenames:
            if not fn.endswith(_TRACKED_EXTENSIONS):
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            out.append(rel)
    return sorted(out)


def _stat_sig(path: str):
    try:
        st = os.stat(path)
        return (st.st_size, st.st_mtime_ns)
    except OSError:
        return None


def _read_stable(path: str, retries: int = 3):
    """Read `path`'s bytes, re-reading up to `retries` times if its stat
    signature (size, mtime_ns) changes across the read -- guards a file
    that's genuinely mid-write by a concurrent edit. Returns
    `(data, stable: bool)`; `stable=False` means it never settled within
    `retries` attempts (caller marks the whole snapshot `unstable`)."""
    data = b""
    for _ in range(retries):
        before = _stat_sig(path)
        with open(path, "rb") as f:
            data = f.read()
        after = _stat_sig(path)
        if before == after:
            return data, True
    return data, False


def _copy_one(src: str, dst: str, files_sha: dict, repo_key: str) -> str | None:
    """Read+hash `src` (stability-checked), write it to `dst`, and record its
    hash under `repo_key` in `files_sha`. Returns `repo_key` if the read was
    UNSTABLE (see `_read_stable`), else `None` -- including the case where
    `src` vanished mid-snapshot (e.g. concurrent delete/rename): it's simply
    absent from this snapshot, same as never existing, not an instability.
    Returning the offending `repo_key` (rather than a bare bool) lets the
    caller name exactly which file(s) were flapping instead of
    just recording an opaque `unstable: True`."""
    try:
        data, stable = _read_stable(src)
    except OSError:
        return None
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with open(dst, "wb") as f:
        f.write(data)
    files_sha[repo_key] = hashlib.sha256(data).hexdigest()
    return None if stable else repo_key


def make_snapshot(live_hooks_dir: str, live_repo_root: str):
    """Copy `live_hooks_dir` into a fresh temp `<S>/.claude/hooks/` (excluding
    `tests/`/`__pycache__/`), add a `<S>/.git/` marker dir, copy
    `live_repo_root`'s tracked settings file and `.laiath/scripts/` files
    (each if currently present), and write a manifest (per-file sha256,
    keyed by REPO-RELATIVE path, + overall sha) to `<S>/SNAPSHOT.json` (a
    sibling of `<S>/.claude/`, never inside the hooks dir itself, so hook
    directory globs never pick it up).

    Returns `(snapshot_root, manifest)`. Does NOT check `manifest["unstable"]`
    -- see `make_snapshot_checked` for the retry/fail-closed wrapper callers
    should normally use.
    """
    snapshot_root = laiath_tmp.mkdtemp("hooksnap-")   # under <checkout>/.laiath/tmp/run/, with its own `.laiath/` and `.git/` sentinels
    snap_hooks_dir = os.path.join(snapshot_root, ".claude", "hooks")
    os.makedirs(snap_hooks_dir, exist_ok=True)
    os.makedirs(os.path.join(snapshot_root, ".git"), exist_ok=True)

    files_sha: dict[str, str] = {}
    unstable_files: list[str] = []

    for rel in _discover_files(live_hooks_dir):
        src = os.path.join(live_hooks_dir, rel)
        dst = os.path.join(snap_hooks_dir, rel)
        bad = _copy_one(src, dst, files_sha, ".claude/hooks/" + rel)
        if bad:
            unstable_files.append(bad)

    live_settings = os.path.join(
        live_repo_root, *TRACKED_SETTINGS.split("/"))
    if os.path.isfile(live_settings):
        dst = os.path.join(snapshot_root, *TRACKED_SETTINGS.split("/"))
        bad = _copy_one(live_settings, dst, files_sha, TRACKED_SETTINGS)
        if bad:
            unstable_files.append(bad)

    for rel in TRACKED_SCRIPTS:
        src = os.path.join(live_repo_root, *rel.split("/"))
        if not os.path.isfile(src):
            continue
        dst = os.path.join(snapshot_root, *rel.split("/"))
        bad = _copy_one(src, dst, files_sha, rel)
        if bad:
            unstable_files.append(bad)

    overall_sha = hashlib.sha256(
        "".join(f"{k}:{files_sha[k]}\n" for k in sorted(files_sha)).encode()
    ).hexdigest()

    manifest = {
        "root": snapshot_root,
        "hooks_dir": snap_hooks_dir,
        "live_hooks_dir": os.path.abspath(live_hooks_dir),
        "live_repo_root": os.path.abspath(live_repo_root),
        "sha": overall_sha,
        "files": files_sha,
        "unstable": bool(unstable_files),
        "unstable_files": unstable_files,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "owner_pid": os.getpid(),
    }
    with open(os.path.join(snapshot_root, "SNAPSHOT.json"), "w",
              encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    return snapshot_root, manifest


def make_snapshot_checked(live_hooks_dir: str, live_repo_root: str,
                           retries: int = 1):
    """`make_snapshot` wrapper that honors the `unstable` flag: a file that
    never settled during copy (mid-write by a concurrent edit) marks the
    whole snapshot `unstable`. Retries up to `retries` times (bounded,
    default 1 -- a single retake) before failing closed with a
    `RuntimeError` rather than silently proceeding with a possibly-torn
    snapshot. Each failed attempt's snapshot dir is removed before retrying
    or raising. The `RuntimeError` names the specific unstable repo-relative
    path(s) from the last failed attempt, not just the hooks
    dir in general, so whoever reads it knows which file is flapping."""
    attempt = 0
    unstable_files: list[str] = []
    while True:
        root, manifest = make_snapshot(live_hooks_dir, live_repo_root)
        if not manifest["unstable"]:
            return root, manifest
        unstable_files = manifest["unstable_files"]
        remove_snapshot(root)
        attempt += 1
        if attempt > retries:
            raise RuntimeError(
                "hook snapshot source unstable: file(s) %s did not settle "
                "across %d attempt(s) -- a concurrent edit appears to be in "
                "progress; re-run once it's finished."
                % (unstable_files, attempt))


def live_drift(manifest: dict, live_repo_root: str) -> list[str]:
    """Repo-relative paths (`.claude/hooks/...`, `.claude/settings.json`,
    `.laiath/scripts/...`) that differ between `manifest` (a `make_snapshot`
    result, or its reloaded `SNAPSHOT.json`) and the CURRENT state of the
    live repo rooted at `live_repo_root`: modified, added, or deleted files
    all count. Empty list means no drift."""
    known = manifest["files"]
    live_hooks_dir = os.path.join(live_repo_root, ".claude", "hooks")
    current = {".claude/hooks/" + p for p in _discover_files(live_hooks_dir)}
    if os.path.isfile(os.path.join(live_repo_root, *TRACKED_SETTINGS.split("/"))):
        current.add(TRACKED_SETTINGS)
    for rel in TRACKED_SCRIPTS:
        if os.path.isfile(os.path.join(live_repo_root, *rel.split("/"))):
            current.add(rel)

    changed = []
    for rel in sorted(set(known) | current):
        if rel not in current or rel not in known:
            changed.append(rel)
            continue
        try:
            with open(os.path.join(live_repo_root, *rel.split("/")), "rb") as f:
                data = f.read()
        except OSError:
            changed.append(rel)
            continue
        if hashlib.sha256(data).hexdigest() != known[rel]:
            changed.append(rel)
    return changed


def manifest_drift(manifest_a: dict, manifest_b: dict) -> list[str]:
    """Repo-relative paths that differ between two ALREADY-TAKEN snapshot
    manifests' `files` dicts -- a pure in-memory dict diff, no live-source
    re-read. Use this (instead of `live_drift` a second time) when deciding
    whether source changed between two snapshots you already took: comparing
    two fixed, already-on-disk artifacts has no TOCTOU window, whereas
    `live_drift`'s live read followed moments later by a fresh `make_snapshot`
    call does (an edit landing in that gap is silently missed). Empty list
    means no drift between the two snapshots."""
    a, b = manifest_a["files"], manifest_b["files"]
    return sorted(rel for rel in set(a) | set(b) if a.get(rel) != b.get(rel))


def newest_mtime(live_hooks_dir: str, live_repo_root: str) -> float:
    """Maximum `st_mtime` across the live source this harness tracks: every
    file `_discover_files(live_hooks_dir)` finds, every directory
    `os.walk(live_hooks_dir)` visits (pruning `tests`/`__pycache__` the same
    way `_discover_files` does -- directory mtimes catch deletes/renames,
    including atomic rename-writes, that a file-only scan would miss), and
    `TRACKED_SETTINGS`/`TRACKED_SCRIPTS` under `live_repo_root` if present.
    Any path that raises `OSError` (vanished mid-scan) is skipped rather than
    failing the whole scan. Used by `wait_quiet` to detect a source tree
    that's still being edited (a snapshot taken mid-edit of a
    multi-step change can capture a half-finished state)."""
    newest = 0.0
    for rel in _discover_files(live_hooks_dir):
        try:
            newest = max(newest,
                         os.stat(os.path.join(live_hooks_dir, rel)).st_mtime)
        except OSError:
            pass
    for dirpath, dirnames, _filenames in os.walk(live_hooks_dir):
        dirnames[:] = [d for d in dirnames if d not in _EXCLUDED_DIRS]
        try:
            newest = max(newest, os.stat(dirpath).st_mtime)
        except OSError:
            pass
    live_settings = os.path.join(live_repo_root, *TRACKED_SETTINGS.split("/"))
    try:
        if os.path.isfile(live_settings):
            newest = max(newest, os.stat(live_settings).st_mtime)
    except OSError:
        pass
    for rel in TRACKED_SCRIPTS:
        src = os.path.join(live_repo_root, *rel.split("/"))
        try:
            if os.path.isfile(src):
                newest = max(newest, os.stat(src).st_mtime)
        except OSError:
            pass
    return newest


def wait_quiet(live_hooks_dir: str, live_repo_root: str, quiet_s: float,
               max_wait_s: float, poll_s: float = 0.5) -> bool:
    """Block until the tracked source tree (see `newest_mtime`) has been
    quiet -- no file or directory touched -- for at least `quiet_s` seconds,
    polling every `poll_s` seconds (capped to whatever time remains before
    `max_wait_s`). Returns True as soon as a quiet window of that length is
    observed. Returns False once `max_wait_s` has elapsed without ever
    observing one (the caller should treat this as "verdict withheld", not a
    pass). A future-dated mtime (clock skew) makes `time.time() -
    newest_mtime(...)` negative, which never satisfies `>= quiet_s`, so this
    simply runs out the `max_wait_s` deadline and returns False rather than
    silently reporting a false pass."""
    deadline = time.time() + max_wait_s
    while True:
        if time.time() - newest_mtime(live_hooks_dir, live_repo_root) >= quiet_s:
            return True
        now = time.time()
        if now >= deadline:
            return False
        time.sleep(min(poll_s, deadline - now))


def snapshot_is_fresh(manifest: dict, max_age_s: int = 3600,
                       skip_age_check: bool = False) -> bool:
    """Sanity-check a REUSED snapshot manifest (e.g. inherited via
    `LAIATH_HOOK_SNAPSHOT_DIR` from a parent process) against the snapshot's
    OWN on-disk files -- NOT live source. Recomputes each recorded file's
    sha256 from `manifest['root']` and compares against the manifest's
    recorded hashes (catches a corrupted/tampered/partially-removed snapshot
    dir) and, unless `skip_age_check` is set, rejects a manifest older than
    `max_age_s` (default 1h, to avoid an indefinitely-reused stale env var
    export in a long-lived shell). `skip_age_check=True` is for a snapshot
    inherited from a parent process that is STILL ALIVE and still owns it
    (a long-running parent's own snapshot shouldn't be rejected
    just for being older than `max_age_s` -- the age check exists to catch
    an ORPHANED env var left behind by a now-dead process, not a legitimately
    long-lived run); see `_hookharness.py`'s `LAIATH_HOOK_SNAPSHOT_OWNER_PID`
    liveness check for how the caller decides when to pass this.
    Returns True iff the snapshot is still trustworthy to reuse as-is."""
    if not isinstance(manifest, dict) or not isinstance(
            manifest.get("files"), dict) or not manifest.get("hooks_dir"):
        return False
    try:
        created = datetime.fromisoformat(manifest["created_at"])
    except (KeyError, ValueError, TypeError):
        return False
    if created.tzinfo is None:
        created = created.replace(tzinfo=timezone.utc)
    if not skip_age_check and \
            (datetime.now(timezone.utc) - created).total_seconds() > max_age_s:
        return False

    root = manifest.get("root")
    if not root or not os.path.isdir(root):
        return False
    for rel, expected_sha in manifest.get("files", {}).items():
        path = os.path.join(root, *rel.split("/"))
        try:
            with open(path, "rb") as f:
                data = f.read()
        except OSError:
            return False
        if hashlib.sha256(data).hexdigest() != expected_sha:
            return False
    return True


def remove_snapshot(snapshot_root: str) -> None:
    shutil.rmtree(snapshot_root, ignore_errors=True)


SWEEP_MIN_AGE_S = 24 * 3600     # a kept-for-reproduction snapshot stays at least this long

# Name prefixes of the temp directories the hook and script tests create. `sweep_stale` removes an old
# directory of any of these, so a run that was killed before its own cleanup does not leave it behind.
# A prefix under 8 characters is left out because it could match a directory this suite does not own.
SWEEP_PREFIXES = (
    "plan-explore-state-", "ext-claim-",   # legacy /tmp leftovers (`oplock` is 6 characters: left out, see the rule above)
    "hooksnap-", "hooktest-scratch-", "hooktest-run-", "laiath-childenv-", "audit-loop-err-",
    "audit-loop-test-", "bwt-hooks-", "bwt-prsub-", "bwt-rec-", "bwt-repo-", "bwt-sub-",
    "ca2-elsewhere-", "ca2-link-", "ca2-other-", "ca2-step-", "cite-diff-", "claim_negative_test_",
    "claims_yaml_step_", "covers-gate-", "design-scaffold-test-", "epic-path-", "epic-summary-",
    "epic_tests_", "foreign-task-", "hookharness-seal-", "htl_selftest_", "inject-cap-",
    "inject-debug-tree-test-", "inject-live-capture-sm-", "inject-live-capture-test-",
    "inject-vstatus-test-", "inject-vstatus-test-notask-", "k44-oracle-",
    "kgate_base_", "lintscope_cc_", "per_test_run_", "pin-task-", "pr_impact_", "pr_impact_chk_",
    "prchk_pol_", "prchk_wt_", "pri-f14-", "pri-f16-", "pri-f19-", "pri-f20-", "probe-cwd-",
    "probe-py-", "probe-tree-", "pvb_test_", "pwg-prefix-", "pwg-prreview-", "pwg-scope-",
    "pwg-scratch-", "pwg-worktree-", "ra-record-", "refrepos-", "route-b-brief-", "rvscan-f16-",
    "rvscan-f18-", "rvscan-f19-", "rvscan-f19t-", "rvscan-f20-", "sc-trace-", "settle-repo-",
    "ss-skipcheck-", "step-deny-text-", "step-gate-cwd-", "step-gate-fixes-", "step-hook-link-",
    "step-hook-out-", "task-base-", "touched-files-test-", "vjob-test-", "vlint-legacy-",
    "vreplay-j60-", "vstatus-ai-job-real-", "vstatus-ai-real-", "vstatus-autoinstall-job-",
    "vstatus-autoinstall-live-", "vstatus-bench-", "vstatus-bp-target-", "vstatus-capture-live-",
    "vstatus-capture-remote-live-", "vstatus-crash-sidelog-", "vstatus-da-", "vstatus-dh-",
    "vstatus-dk-", "vstatus-dn-", "vstatus-gpubox-", "vstatus-hh-home-", "vstatus-jci-",
    "vstatus-ledger-", "vstatus-liveness-live-", "vstatus-liveness-remote-live-",
    "vstatus-machine-watch-live-", "vstatus-mw-", "vstatus-mw-fail-", "vstatus-nobash-",
    "vstatus-out-", "vstatus-prsync-", "vstatus-prt-", "vstatus-pvb-env-", "vstatus-pvb-nofile-",
    "vstatus-sib-", "vstatus-stubbash-", "vstatus-test-", "w7-b2-raw-", "w7-b2-root-", "wo-test-",
)


def _pid_alive(pid) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True             # EPERM: the pid exists
    return True


def sweep_stale(tmp_dir: str | None = None, min_age_s: float = SWEEP_MIN_AGE_S,
                now: float | None = None) -> list[str]:
    """Remove `hooksnap-*` and other known test-prefix directories left in the temp dir by an interrupted run (SIGKILL, kill -TERM
    before the handler existed, a kept-for-reproduction snapshot nobody collected). Removes only a real
    directory (never a symlink) owned by this user whose mtime is older than `min_age_s` and whose
    SNAPSHOT.json `owner_pid` (when recorded) is not a live process. Returns the removed paths; never raises."""
    removed: list[str] = []
    try:
        tmp_dir = tmp_dir or tempfile.gettempdir()
        now = time.time() if now is None else now
        uid = os.getuid() if hasattr(os, "getuid") else None
        with os.scandir(tmp_dir) as it:
            for e in it:
                try:
                    if not e.name.startswith(SWEEP_PREFIXES) or e.is_symlink() or not e.is_dir(follow_symlinks=False):
                        continue
                    st = e.stat(follow_symlinks=False)
                    if uid is not None and st.st_uid != uid:
                        continue
                    if now - st.st_mtime < min_age_s:
                        continue
                    pid = None
                    try:
                        with open(os.path.join(e.path, "SNAPSHOT.json"), encoding="utf-8") as f:
                            pid = json.load(f).get("owner_pid")
                    except (OSError, ValueError, AttributeError):
                        pass
                    if _pid_alive(pid):
                        continue
                    shutil.rmtree(e.path, ignore_errors=True)
                    removed.append(e.path)
                except OSError:
                    continue
    except OSError:
        pass
    return removed
