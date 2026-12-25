# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Run registry: an append-only per-session record of launched background agents and shells.

File `<root>/.laiath/.option-pipeline/runs/<session_id>.jsonl`, one JSON row per line, each under 400 bytes, written with a single
`os.write` on an `O_APPEND` fd (no lock, no rewrite, no rotation). Row: `{v, ts, ev: launch|stop, kind: agent|shell, id, owner, atype?,
out?, item?, via?}`. `via`: launch | resume | moved (launch rows with a known owner), pending (PreToolUse launch row, id `tu:<tool_use_id>`,
live for `PENDING_S`, closed by a stop row of the PostToolUse launch), start (SubagentStart row, owner unknown, never live on its own; it
only merges with the known-owner launch row of the same id), stop-tool (TaskStop). Split: a row with a non-empty owner and a via
other than start goes to `<sid>.sub.jsonl`, every other row to `<sid>.jsonl`; `rows` merges both by ts (equal ts: launch row first, then
the main file's row first). Bounds, per file: launch rows are skipped once that file is >= 2 MiB, readers read the last 2 MiB of each file and
ignore rows older than 24 h, `sweep` unlinks at most 20 files (main and sub) older than 7 days. Stdlib only; every function is total (a failure contributes nothing).
"""

import glob
import json
import os
import re
import time

SUB_SUFFIX = ".sub.jsonl"
SID_RE = re.compile(r"[A-Za-z0-9_.-]{1,120}")
CAP_BYTES = 2 * 1024 * 1024
MAX_ROW = 400
STALE_S = 24 * 3600
NO_OUT_S = STALE_S         # quiet live shell stays live up to STALE_S (one hung shell was quiet 21.5 h; 7200 released it wrongly)
ADOPT = True               # stage 2: `main_live` adopts sub-agent shell rows whose owner's last row is a stop (the shadow script may switch it off)
PENDING_S = 120            # a `via=pending` row is live this long
SWEEP_AGE_S = 7 * 24 * 3600
SWEEP_MAX = 20


def runs_dir(base):
    return os.path.join(base, ".laiath", ".option-pipeline", "runs")


def path_of(base, sid):
    if not isinstance(sid, str) or not SID_RE.fullmatch(sid) or sid in (".", ".."):
        return None
    if sid.endswith(".sub"):
        return None
    return os.path.join(runs_dir(base), sid + ".jsonl")


def sub_path_of(base, sid):
    if not isinstance(sid, str) or not SID_RE.fullmatch(sid) or sid in (".", "..") or sid.endswith(".sub"):
        return None
    return os.path.join(runs_dir(base), sid + SUB_SUFFIX)


def _is_sub(row):
    return isinstance(row.get("owner"), str) and row["owner"] != "" and row.get("via") != "start"


def _encode(row):
    line = json.dumps(row, separators=(",", ":"), ensure_ascii=True)
    if len(line) >= MAX_ROW and row.get("out"):
        row = {k: v for k, v in row.items() if k != "out"}
        line = json.dumps(row, separators=(",", ":"), ensure_ascii=True)
    if len(line) >= MAX_ROW and row.get("atype"):
        row = {k: v for k, v in row.items() if k != "atype"}
        line = json.dumps(row, separators=(",", ":"), ensure_ascii=True)
    return line + "\n" if len(line) < MAX_ROW else None


def append(base, sid, row):
    """Append one row; True when written. Skips a launch row when the file is >= 2 MiB. Total."""
    try:
        if not isinstance(row, dict):
            return False
        p = sub_path_of(base, sid) if _is_sub(row) else path_of(base, sid)
        if p is None:
            return False
        line = _encode(row)
        if line is None:
            return False
        os.makedirs(os.path.dirname(p), exist_ok=True)
        if row.get("ev") == "launch":
            try:
                if os.path.getsize(p) >= CAP_BYTES:
                    return False
            except OSError:
                pass
        fd = os.open(p, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line.encode("ascii"))
        finally:
            os.close(fd)
        return True
    except Exception:
        return False


def _read(p, now):
    """Parsable rows of the last CAP_BYTES of one registry file, newer than 24 h, in file order. Total."""
    out = []
    try:
        with open(p, "rb") as f:
            f.seek(0, os.SEEK_END)
            n = f.tell()
            f.seek(max(0, n - CAP_BYTES))
            data = f.read()
        lines = data.split(b"\n")
        if n > CAP_BYTES:
            lines = lines[1:]          # first line may be cut
        for ln in lines:
            if not ln.strip():
                continue
            try:
                r = json.loads(ln.decode("utf-8", "replace"))
            except Exception:
                continue
            if not isinstance(r, dict) or r.get("ev") not in ("launch", "stop") or not isinstance(r.get("id"), str):
                continue
            ts = r.get("ts")
            if not isinstance(ts, (int, float)) or now - ts > STALE_S:
                continue
            out.append(r)
    except Exception:
        return []
    return out


def _merge(a, b):
    """Two-pointer merge by ts, each list's order kept; equal ts: launch row first, same ev: `a` first. Total."""
    out = []
    try:
        i = j = 0
        while i < len(a) and j < len(b):
            x, y = a[i], b[j]
            if x["ts"] < y["ts"]:
                take_a = True
            elif x["ts"] > y["ts"]:
                take_a = False
            elif x.get("ev") == y.get("ev"):
                take_a = True
            else:
                take_a = x.get("ev") == "launch"
            if take_a:
                out.append(x)
                i += 1
            else:
                out.append(y)
                j += 1
        out += a[i:] + b[j:]
    except Exception:
        return []
    return out


def rows(base, sid, now=None):
    """Parsable rows of the last 2 MiB of each session file (main and sub), newer than 24 h, merged by ts. Total."""
    try:
        p, q = path_of(base, sid), sub_path_of(base, sid)
        if p is None or q is None:
            return []
        now = time.time() if now is None else now
        return _merge(_read(p, now), _read(q, now))
    except Exception:
        return []


def live_rows(base, sid, owner, now=None):
    """Gate readers' view: `_live` without `via=pending` rows (a PreToolUse row not yet closed by PostToolUse never changes a gate decision)."""
    return _live(base, sid, owner, now, False)


TASK_OUT_GLOB = ("/tmp/claude-%d/*/*/tasks/*.output" % os.getuid()) if hasattr(os, "getuid") else "/tmp/claude-*/*/*/tasks/*.output"


def _task_outputs():
    """`{task id: output path}` from one glob of the harness task output files (finished-shell close path). `{}` on any error."""
    try:
        return {os.path.basename(p)[:-len(".output")]: p for p in glob.glob(TASK_OUT_GLOB)}
    except Exception:
        return {}


def _live(base, sid, owner, now=None, pending=True, adopt=False):
    """`{id: row}`: last row per id is a launch (no later stop), owner equal to `owner` (None = main), shell exit marker not set. Total.

    Merge: a `via=start` row (SubagentStart, owner unknown) is live only through the known-owner launch row of the same id (last launch
    row with a via other than start, not followed by a stop); a `via=pending` row is live for `PENDING_S`; a shell row with no `out` is
    live for `NO_OUT_S`. `adopt` (main view only, `owner` None): a shell row whose owner is a sub-agent whose last row is a stop is
    admitted too (adopt criterion: shell kind, owner row exists, owner's last row is a stop); everything else is unchanged."""
    live = {}
    outs = None
    try:
        now = time.time() if now is None else now
        last, known = {}, {}
        for r in rows(base, sid, now):
            i = r["id"]
            last[i] = r
            if r.get("ev") == "stop":
                known.pop(i, None)
            elif r.get("via") != "start":
                known[i] = r
        for i, r in last.items():
            if r.get("ev") != "launch":
                continue
            if r.get("via") == "start":
                r = known.get(i)
                if r is None:
                    continue
            if r.get("owner") != owner and not (
                    adopt and owner is None and r.get("kind") == "shell" and r.get("owner") is not None
                    and last.get(r["owner"], {}).get("ev") == "stop"):
                continue
            if r.get("via") == "pending" and (not pending or now - r["ts"] > PENDING_S):
                continue
            if r.get("kind") == "shell":
                if isinstance(r.get("out"), str) and r["out"]:
                    try:
                        from _subagent_live import shell_task_exited
                        if shell_task_exited(r["out"]):
                            continue
                    except Exception:
                        pass
                elif now - r["ts"] > NO_OUT_S:
                    continue
                else:
                    try:
                        if outs is None:
                            outs = _task_outputs()
                        p = outs.get(i)
                        if p:
                            from _subagent_live import shell_task_exited
                            if shell_task_exited(p):
                                continue
                    except Exception:
                        pass
            live[i] = r
    except Exception:
        pass
    return live


def main_live(base, sid, now=None):
    """The main-thread live set: `live_rows` with owner None (stage 2 and the shadow script share this name)."""
    return _live(base, sid, None, now, True, ADOPT)


def sweep(base, now=None):
    """Unlink at most 20 files (main `.jsonl` and `.sub.jsonl` alike) in `runs/` with mtime older than 7 days. Total."""
    n = 0
    try:
        d = runs_dir(base)
        now = time.time() if now is None else now
        for name in os.listdir(d):
            if n >= SWEEP_MAX:
                break
            p = os.path.join(d, name)
            try:
                if name.endswith(".jsonl") and now - os.path.getmtime(p) > SWEEP_AGE_S:
                    os.unlink(p)
                    n += 1
            except OSError:
                pass
    except Exception:
        pass
    return n
