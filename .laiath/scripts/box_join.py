#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Join preflight of a secondary GPU box (design-dynamic-box-join.md 3.1).

Steps, in order; the first failure of host/sync/stamp stops the join: (a) host probe of the box's exec wrapper,
(b) the box's LAIATH_GPU_SYNC of the commit the run path ships (HEAD, or the working-tree snapshot commit on a dirty
tree), (c) the synced stamp equals that commit, (e) RA rows for the box (recorded, never a stop).
There is no build step: the first case on the box builds through the normal run path. No locks here: the busy check and
the per-box sync lock belong to the caller. Only box names, the commit, timestamps and outcome words are printed or
written; the exec and sync strings are passed to helpers and never shown.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import subprocess
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import gpu_target  # noqa: E402
import sweep_state  # noqa: E402

_SECRET_RE = re.compile(r"password=|token=|--password|--token(?=[\s=])|sshpass", re.I)
READY_FILE = "box-ready.json"
# host_ready items checked on the machine running host_ready, so they say nothing about the box.
_LOCAL_ITEMS = ("git", "ssh")


def _box_entry(task_dir: Path, box: str) -> dict:
    return gpu_target.boxes(task_dir).get(box) or {}


def _has_secret(*strings) -> bool:
    return any(s and _SECRET_RE.search(s) for s in strings)


def _host_probe(task_dir: Path, exec_wrapper: str) -> bool:
    """One read-only probe of the box's exec wrapper; True when the box answered (at least one item ok)."""
    import host_ready
    from exec_adapter import from_gpu_exec
    from exec_target import make_target

    s = exec_wrapper.strip()
    target = make_target(s) if s == "local" or s.startswith(("remote:", "{")) else from_gpu_exec(s)
    args = types.SimpleNamespace(repo_dir=None, weights_dir=None, weights_need_gb=None)
    # The probe needs no tree: LAIATH_GPU_NO_SHIP=1 keeps each of its wrapper calls from shipping the working tree first
    # (HG-007 exp-6: every probe call queued on the box ship flock behind a stalled ship, `flock -w 600` each, ~40 min,
    # then exec-unreachable). The sync step owns the ship and its failure detail.
    saved = os.environ.get("LAIATH_GPU_NO_SHIP")
    os.environ["LAIATH_GPU_NO_SHIP"] = "1"
    try:
        # host_ready prints the wrapper ref and probe errors; capture and discard so nothing reaches the CLI.
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            rec = host_ready._probe_record(target, "--exec", args)
    finally:
        if saved is None:
            os.environ.pop("LAIATH_GPU_NO_SHIP", None)
        else:
            os.environ["LAIATH_GPU_NO_SHIP"] = saved
    return any(i.get("status") == "ok" and i.get("id") not in _LOCAL_ITEMS for i in rec.get("items", []))


def _sync_commit(repo_root: Path, head: str) -> str:
    """The commit the sync ships, as `probe` and `run` choose it (validation_status cmd_run `snapshot_sync`): HEAD on a
    tree clean outside `.laiath/tasks/`, else the deterministic snapshot commit of the working tree (the `--sync` hook
    refuses HEAD with `tree-dirty` when the tree differs; HG-007 follow-up / HG-012: a dirty shared tree failed every
    join at step=sync). A pr-review task, or a `head` that is not the live HEAD, keeps `head`. '' when the snapshot
    fails (fail closed)."""
    import validation_status as vs

    root = vs._measure_root(repo_root)
    if (vs._pr_split(root) is not None or vs._live_head(repo_root) != head
            or not vs._worktree_dirty_outside_tasks(root)):
        return head
    return vs._snapshot_commit(root, vs._snapshot_one(root, ["."]))


def _sync(task_dir: Path, sync_cmd: str, commit: str) -> tuple:
    """The run path's sync helper for HEAD `commit` (a dirty tree ships its snapshot commit, `_sync_commit`).
    Returns (ok, sync output); output stays internal (never printed)."""
    import validation_status as vs

    repo_root = vs.get_repo_root()
    want = _sync_commit(repo_root, commit)
    if not want:
        return False, "snapshot-failed: snapshot commit of the working tree failed"
    verdict, out = vs._gpu_sync(task_dir, repo_root, sync_cmd, want, "true")
    return verdict == "ok", (out if verdict == "ok" else f"{verdict}\n{out}")


# Refusal classes a failed sync prints (remote_test._sync_check and its caller, the ship check, the infra gate). Only
# the class word reaches the CLI: the sync output itself can carry the exec / sync strings (it goes to the detail file).
_SYNC_CAUSES = ("snapshot-failed", "tree-dirty", "commit-missing", "commit-unknown", "status-failed",
                "base-needs-workdir", "no-ship-unsynced", "TASK-DIR-NOT-SHIPPED", "target-down")


# remote_test's own failure line `REMOTE-TEST-ERROR <step>` (step words only); an `[Errno N]` in the output adds
# `:errnoN` (digits only). HG-012: a failed ship printed none of _SYNC_CAUSES, so the join said `cause=unknown`.
_REMOTE_STEPS = ("ship", "upload", "run", "resolve-home", "spawn")


def _sync_cause(out: str) -> str:
    out = out or ""
    for c in _SYNC_CAUSES:
        if re.search(rf"(?<![\w-]){re.escape(c)}(?![\w-])", out):
            return c
    m = re.search(r"REMOTE-TEST-ERROR (" + "|".join(map(re.escape, _REMOTE_STEPS)) + r")(?![\w-])", out)
    if m:
        e = re.search(r"\[Errno (\d{1,5})\]", out)
        return f"remote-{m.group(1)}" + (f":errno{e.group(1)}" if e else "")
    return "unknown"


def _stamp(task_dir: Path, exec_wrapper: str, sync_out: str, commit: str) -> tuple[bool, str]:
    """(ok, detail): ok when the box's stamp of the synced tree equals the commit the sync shipped (its `SYNCED` line,
    which `_sync` already matched against HEAD or the snapshot commit), else `commit`. The read runs with
    LAIATH_GPU_NO_SHIP=1: without it the wrapper ships the working tree again first, and that ship removes
    `.synced_commit` at its first change (HG-007 exp-5). `detail` names the verdict, want and got for the fail line."""
    import remote_guard
    import validation_status as vs

    parsed = remote_guard.parse_sync(sync_out)
    path = parsed["stamp"]
    if not path:
        return False, "STAMP-CHECK no STAMP line in the sync output\n" + (sync_out or "")
    want = parsed["synced"] or commit
    repo_root = vs.get_repo_root()
    env = {**os.environ, "LAIATH_GPU_NO_SHIP": "1"}
    out_seen: list[str] = []

    def run(c: str) -> tuple[int, str]:
        rc, out = vs._run_gpu_exec(exec_wrapper, c, repo_root, env=env)
        out_seen.append(f"rc={rc}\n{out or ''}")
        return rc, out

    verdict, got = remote_guard.check_stamp(run, path, want)
    detail = f"STAMP-CHECK {verdict} path={path} want={want} got={got}\n" + "".join(out_seen)
    return verdict == "ok", detail


def _write_detail(task_dir: Path, box: str, text: str) -> str:
    """Keep the failed step's raw output in `<task>/scratch/box-join-<box>.log` (lines naming a secret redacted) and return
    the path relative to the task dir; the CLI line names only this path, never the output. '' when not writable."""
    lines = ["<redacted>" if _SECRET_RE.search(ln) else ln for ln in (text or "").splitlines()]
    dest = Path(task_dir) / "scratch" / f"box-join-{sweep_state.box_slug(box)}.log"
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    except OSError:
        return ""
    return dest.relative_to(Path(task_dir)).as_posix()


def fail_line(box: str, res: dict) -> str:
    """The `BOX-JOIN-FAIL` line of a failed preflight; `cause=` (a `_SYNC_CAUSES` word) only on a sync failure, and
    ` detail=<path>` names the kept raw output when there is one."""
    cause = f" cause={res['cause']}" if res.get("cause") else ""
    tail = f" detail={res['detail']}" if res.get("detail") else ""
    return f"BOX-JOIN-FAIL box={box} step={res['step']} reason={res['reason']}{cause}{tail}"


def _ra_counts(res) -> dict:
    if isinstance(res, dict) and isinstance(res.get("ok"), int) and isinstance(res.get("n"), int):
        return {"ok": res["ok"], "n": res["n"]}
    if isinstance(res, (tuple, list)) and len(res) == 2 and all(isinstance(x, int) for x in res):
        return {"ok": res[0], "n": res[1]}
    return {"ok": 0, "n": 0}


def preflight(task_dir: Path, box: str, commit: str, *, run_ra=None) -> dict:
    task_dir = Path(task_dir)
    ent = _box_entry(task_dir, box)
    exec_w = ent.get("LAIATH_GPU_EXEC", "") or ""
    sync_cmd = ent.get("LAIATH_GPU_SYNC", "") or ""
    checks: dict = {}

    def fail(step: str, reason: str, detail: str = "", cause: str = "") -> dict:
        res = {"ok": False, "step": step, "reason": reason, "checks": checks}
        if cause:
            res["cause"] = cause
        if detail:
            res["detail"] = _write_detail(task_dir, box, f"step={step} reason={reason}\n{detail}")
        return res

    if _has_secret(exec_w, sync_cmd):
        return fail("host", "secret")
    try:
        up = _host_probe(task_dir, exec_w)
    except Exception:
        up = False
    checks["host"] = "ok" if up else "fail"
    if not up:
        return fail("host", "exec-unreachable")
    if not sync_cmd:
        checks["sync"] = "fail"
        return fail("sync", "sync-failed", "no-sync-cmd", cause="no-sync-cmd")
    exc_cause = ""
    try:
        sync_ok, sync_out = _sync(task_dir, sync_cmd, commit)
    except Exception as e:
        import traceback
        sync_ok, sync_out = False, traceback.format_exc()
        exc_cause = f"sync-exception:{type(e).__name__}"  # the class name only: the message can carry exec / sync strings
    checks["sync"] = "ok" if sync_ok else "fail"
    if not sync_ok:
        return fail("sync", "sync-failed", sync_out or "sync step returned no output", cause=exc_cause or _sync_cause(sync_out))
    try:
        stamp_ok, stamp_detail = _stamp(task_dir, exec_w, sync_out, commit)
    except Exception:
        import traceback
        stamp_ok, stamp_detail = False, traceback.format_exc()
    checks["stamp"] = "ok" if stamp_ok else "fail"
    if not stamp_ok:
        return fail("stamp", "stamp-mismatch", stamp_detail)
    if run_ra is not None:
        try:
            checks["ra"] = _ra_counts(run_ra(box))
        except Exception:
            checks["ra"] = {"ok": 0, "n": 0, "error": True}
    return {"ok": True, "step": "-", "reason": "", "checks": checks}


def _key(task_dir: Path, box: str) -> str:
    ent = _box_entry(Path(task_dir), box)
    return gpu_target.box_key(ent.get("LAIATH_GPU_EXEC"), ent.get(gpu_target.SELECTOR)) or sweep_state.box_slug(box)


def _read(task_dir: Path) -> dict:
    try:
        d = json.loads((Path(task_dir) / READY_FILE).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def write_ready(task_dir: Path, box: str, commit: str, result: dict) -> None:
    task_dir = Path(task_dir)
    doc = _read(task_dir)
    doc[_key(task_dir, box)] = {
        "name": box, "commit": commit,
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "checks": (result or {}).get("checks", {}),
    }
    dest = task_dir / READY_FILE
    tmp = task_dir / (READY_FILE + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8", newline="\n")
    for attempt in range(40):
        try:
            os.replace(tmp, dest)
            return
        except PermissionError:
            # a concurrent reader holds the file open on Windows; same loop as sweep_state.update
            if attempt == 39:
                raise
            time.sleep(0.025)


def ready_at(task_dir: Path, box: str, commit: str) -> bool:
    rec = _read(Path(task_dir)).get(_key(Path(task_dir), box))
    return isinstance(rec, dict) and rec.get("commit") == commit


def main_cli(task_dir: Path, box: str, repo_root: Path | None = None) -> int:
    """`validation_status.py box-join <task> --box <b>`: refusals exit 2, failure exit 5, success exit 0."""
    task_dir = Path(task_dir)
    err = gpu_target.box_error(task_dir, {gpu_target.BOX_ENV: box})
    if err:
        print(err)
        return 2
    if box in ("", gpu_target.PRIMARY):
        print(f"box-join-primary box={box or gpu_target.PRIMARY}")
        return 2
    ent = _box_entry(task_dir, box)
    if gpu_target.exec_id(ent.get("LAIATH_GPU_EXEC")) == "local":
        print(f"box-join-local box={box}")
        return 2
    if _has_secret(ent.get("LAIATH_GPU_EXEC"), ent.get("LAIATH_GPU_SYNC")):
        print(f"box-join-secret box={box}")
        return 2
    p = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo_root or task_dir), capture_output=True, text=True)
    commit = (p.stdout or "").strip()
    res = preflight(task_dir, box, commit)
    if not res["ok"]:
        print(fail_line(box, res))
        return 5
    write_ready(task_dir, box, commit, res)
    ra = res["checks"].get("ra") or {"ok": 0, "n": 0}
    print(f"BOX-JOIN-READY box={box} sha={commit[:12]} ra={ra['ok']}/{ra['n']}")
    return 0
