# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Scheduler state for multi-box validation sweeps (`<task>/sweep-state.json`).

Pure data module (stdlib only, never imports `validation_status`): box roles, per-box marker names,
the claim rule with the cross-box tier barrier and the round stop verdict.
`validation_status.py` is the only writer (through `mutate` / `update`); hooks and monitor read via `load`.

Conventions chosen where the plan left them open:
- `after` is `dict[case_id -> list[case_id]]` (prerequisites that must be done green).
- `next_claim` returns the case id for `claim`/`released` and for the informational verdicts
  `tier-gated`/`barrier-wait`/`barrier-held` (the gated case); `(None, "none")` when nothing is left.
- a closed round answers `stopped` (closed by a stop row) or `closed` (any other reason) with no case.
"""
from __future__ import annotations

import calendar
import json
import os
import re
import time
from pathlib import Path
from typing import Callable

try:
    from gpu_target import PRIMARY
except ImportError:  # scripts dir not on sys.path
    PRIMARY = "primary"

SCHEMA = "laiath.sweep-state/v1"
STATE_FILE = "sweep-state.json"
LOCK_FILE = "sweep-state.lock"
GREEN = {"PASS", "FRESH", "MODEL-LIMIT"}


class LockTimeout(Exception):
    """The lock cap was hit; nothing was written."""


# ---------------------------------------------------------------- roles and markers

def role(box: str | None) -> str:
    return PRIMARY if box in (None, "", PRIMARY) else "secondary"


def box_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)


def marker_names(box: str | None) -> dict[str, str]:
    if role(box) == PRIMARY:
        return {"job": ".validation-job.json", "offset": ".validation-job.offset",
                "running": ".validation-running.json", "stamp": ".validation-stamp.json",
                "infra": "infra.json", "infra_lock": "infra.lock"}
    s = box_slug(str(box))
    return {"job": f".validation-job.{s}.json", "offset": f".validation-job.{s}.offset",
            "running": f".validation-running.{s}.json", "stamp": f".validation-stamp.{s}.json",
            "infra": f"infra.{s}.json", "infra_lock": f"infra.{s}.lock"}


def job_glob() -> str:
    return ".validation-job*.json"


def marker_glob() -> str:
    return ".validation-running*.json"


# ---------------------------------------------------------------- idle boxes (HG-010)
# The duty to start one execution agent per box is validation-testset-c-execution-and-gate.md §8 "Boxes and shared sweeps"
# rule 7; these helpers only name a configured box with nothing running so the duty cannot go unnoticed.

JOB_LIVE_S = 180  # basis: validation_status.JOB_HUNG_S (six missed 30 s job heartbeats)
BOX_ENV_RE = re.compile(r"\bLAIATH_GPU_BOX=([A-Za-z0-9_.-]+)")
SWEEP_RUN_RE = re.compile(r"validation_status\.py\s+run\s+([^\s`'\"]+)([^\n`]*)")
_VALUE_FLAGS = ("--tier", "--target", "--machine")


def sweep_args(rest: str) -> str:
    """The sweep selection of a `run <task> <rest>` line (`--tier X`, `--stale`, `--remaining`, `--target`, `--machine`),
    without `--detach`; '' when the line selects no sweep (a single-case run)."""
    toks, keep, i = rest.split(), [], 0
    while i < len(toks):
        t = toks[i]
        if t in _VALUE_FLAGS and i + 1 < len(toks):
            keep += [t, toks[i + 1].rstrip(".,;")]
            i += 2
        elif t.rstrip(".,;") in ("--stale", "--remaining"):
            keep.append(t.rstrip(".,;"))
            i += 1
        elif t == "--detach":
            i += 1
        else:
            break
    return " ".join(keep) if any(k in ("--tier", "--stale", "--remaining") for k in keep) else ""


def live_job_boxes(task_dir, now: float | None = None, exclude_pid: int | None = None) -> set[str]:
    """Box slugs (`primary` for the legacy file) with an unfinished job file whose heartbeat is younger than JOB_LIVE_S.
    A job file whose `pid` equals `exclude_pid` (the caller's own job) is skipped; None = every live job file."""
    out: set[str] = set()
    t_now = time.time() if now is None else now
    for p in job_files(task_dir):
        try:
            job = json.loads(p.read_text(encoding="utf-8"))
            hb = calendar.timegm(time.strptime(str(job.get("heartbeat_at")), "%Y-%m-%dT%H:%M:%SZ"))
        except Exception:  # noqa: BLE001 - an unreadable job file names no box
            continue
        if not isinstance(job, dict) or job.get("exit_code") is not None or t_now - hb > JOB_LIVE_S:
            continue
        if exclude_pid is not None and job.get("pid") == exclude_pid:
            continue
        stem = p.name[len(".validation-job"):-len(".json")]
        out.add(stem[1:] if stem.startswith(".") and len(stem) > 1 else PRIMARY)
    return out


def idle_boxes(names, busy, live_slugs=()) -> list[str]:
    """Configured box names (in order) that are neither in `busy` (names) nor in `live_slugs` (job-file slugs)."""
    taken = {box_slug(str(b)) for b in busy} | set(live_slugs)
    return [n for n in names if box_slug(n) not in taken]


def box_env(name: str) -> str:
    """`LAIATH_GPU_BOX=<b> ` for a secondary, '' for the primary (unset = primary)."""
    return "" if role(name) == PRIMARY else f"LAIATH_GPU_BOX={name} "


def dispatch_note(repo_root, prompt: str) -> str:
    """Advisory for an execution-agent (`runner` or `executor`) dispatch that starts a sweep while the task's gpu-target lists more boxes than the
    prompt covers and those boxes run no job: one `MULTIBOX-DISPATCH` line per idle box with its execution-agent command.
    '' when nothing applies. Never raises."""
    try:
        import gpu_target
    except ImportError:
        return ""
    # A run line is on the box its own line names with `LAIATH_GPU_BOX=<b>`; without one it inherits the box named by the nearest
    # earlier line that carries no run command (a header such as `LAIATH_GPU_BOX=b2` on its own line), else it is on the primary.
    text = prompt or ""
    named: set[str] = set()
    for m in SWEEP_RUN_RE.finditer(text):
        own = BOX_ENV_RE.search(text[text.rfind("\n", 0, m.start()) + 1:m.start()])
        if own:
            named.add(own.group(1))
            continue
        box = PRIMARY
        for prev in reversed(text[:m.start()].splitlines()[:-1]):
            if SWEEP_RUN_RE.search(prev):
                break
            hdr = BOX_ENV_RE.search(prev)
            if hdr:
                box = hdr.group(1)
                break
        named.add(box)
    named = named or set(BOX_ENV_RE.findall(text)) or {PRIMARY}
    lines: list[str] = []
    seen: set[str] = set()
    for m in SWEEP_RUN_RE.finditer(prompt or ""):
        task, sel = m.group(1).rstrip(".,;"), sweep_args(m.group(2))
        if not sel or (task, sel) in seen:
            continue
        seen.add((task, sel))
        try:
            td = Path(repo_root) / task
            names = list(gpu_target.boxes(td)) if td.is_dir() else []
            if len(names) < 2:
                continue
            idle = idle_boxes(names, named, live_job_boxes(td))
        except Exception:  # noqa: BLE001 - an advisory never blocks a dispatch
            continue
        for b in idle:
            lines.append(f"MULTIBOX-DISPATCH {task} box={b}: dispatch one more runner with "
                         f"`{box_env(b)}python .laiath/scripts/validation_status.py run {task} {sel} --detach`")
    if not lines:
        return ""
    return "\n".join(lines + [
        "This execution agent covers box(es) " + ", ".join(sorted(named)) + " only. Rule owner: "
        ".claude/commands/laiath/references/validation-testset-c-execution-and-gate.md section 8 "
        "\"Boxes and shared sweeps\" rule 7 (one execution agent per box, same run command). "
        "Skip a box whose execution agent for this sweep you already dispatched."])


def _files(task_dir, pattern: str) -> list[Path]:
    try:
        return sorted(p for p in Path(task_dir).glob(pattern) if not p.name.endswith(".offset"))
    except OSError:
        return []


def job_files(task_dir) -> list[Path]:
    return _files(task_dir, job_glob())


def marker_files(task_dir) -> list[Path]:
    return _files(task_dir, marker_glob())


# ---------------------------------------------------------------- state file

def _empty() -> dict:
    return {"schema": SCHEMA, "rounds": []}


def load(task_dir) -> dict:
    try:
        d = json.loads((Path(task_dir) / STATE_FILE).read_text(encoding="utf-8"))
        if isinstance(d, dict) and d.get("schema") == SCHEMA and isinstance(d.get("rounds"), list):
            d.pop("queue", None)  # an old file may still carry the retired FAIL queue
            return d
    except Exception:  # noqa: BLE001 - load never raises
        pass
    return _empty()


def update(task_dir, fn: Callable[[dict], object]):
    """Load, apply `fn(state)`, write tmp + os.replace. For a caller already holding the lock."""
    state = load(task_dir)
    result = fn(state)
    path = Path(task_dir) / STATE_FILE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    for i in range(40):
        try:
            os.replace(tmp, path)
            break
        except PermissionError:
            if i == 39:
                raise
            time.sleep(0.025)
    return result


def mutate(task_dir, fn: Callable[[dict], object], lock):
    """Take `lock` (a context manager yielding None at its cap), then `update`."""
    with lock as held:
        if held is None:
            raise LockTimeout(str(Path(task_dir) / LOCK_FILE))
        return update(task_dir, fn)


# ---------------------------------------------------------------- rounds and claims

def _next_id(items: list[dict], prefix: str) -> str:
    n = 0
    for it in items:
        m = re.fullmatch(prefix + r"(\d+)", str(it.get("id", "")))
        if m:
            n = max(n, int(m.group(1)))
    return f"{prefix}{n + 1}"


def new_round(state: dict, key: str, head: str, cases: list[tuple[str, int]]) -> dict:
    rnd = {"id": _next_id(state["rounds"], "r"), "key": key, "head": head,
           "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "state": "open", "closed_reason": None,
           "joined": {},
           "cases": [{"id": c, "rank": rk, "claim": None} for c, rk in cases]}
    state["rounds"].append(rnd)
    return rnd


def round_for(state: dict, key: str) -> dict | None:
    for r in state["rounds"]:
        if r.get("state") == "open" and r.get("key") == key:
            return r
    return None


def open_round(state: dict) -> dict | None:
    for r in state["rounds"]:
        if r.get("state") == "open":
            return r
    return None


def close_round(rnd: dict, reason: str, stopped_by: dict | None = None) -> None:
    rnd["state"] = "closed"
    rnd["closed_reason"] = reason
    if stopped_by is not None:
        rnd["stopped_by"] = stopped_by


def _case(rnd: dict, case_id: str) -> dict:
    for c in rnd["cases"]:
        if c["id"] == case_id:
            return c
    raise KeyError(case_id)


def set_claim(rnd: dict, case_id: str, box: str, pid: int, pid_start: float | None) -> None:
    _case(rnd, case_id)["claim"] = {"box": box, "pid": pid, "pid_start": pid_start, "state": "running",
                                    "outcome": None, "log": None, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}


def release_claim(rnd: dict, case_id: str, box: str, pid: int) -> bool:
    """Hand a claim back (claim = None) only when it is running and owned by (box, pid); True when released."""
    c = _case(rnd, case_id)
    cl = c.get("claim") or {}
    if cl.get("state") == "running" and cl.get("box") == box and cl.get("pid") == pid:
        c["claim"] = None
        return True
    return False


def finish_claim(rnd: dict, case_id: str, outcome: str, log: str | None, owner: tuple | None = None) -> bool:
    """Finish a claim. `owner=None`: unconditional (today). `owner=(box, pid)`: only a running claim of that owner."""
    c = _case(rnd, case_id)
    cl = c.get("claim") or {}
    if owner is not None and not (cl.get("state") == "running" and (cl.get("box"), cl.get("pid")) == tuple(owner)):
        return False
    cl.update({"state": "done", "outcome": outcome, "log": log, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")})
    c["claim"] = cl
    return True


def _done(c: dict) -> bool:
    return bool(c.get("claim")) and c["claim"].get("state") == "done"


def _green(c: dict) -> bool:
    return _done(c) and c["claim"].get("outcome") in GREEN


def _red(c: dict) -> bool:
    return _done(c) and c["claim"].get("outcome") not in GREEN


def next_claim(rnd: dict, box: str | None, role_: str, allowed: Callable[[str], bool], local_ids: set,
               after: dict, alive: Callable[[int, float | None], bool],
               prefer: Callable[[str], bool] | None = None) -> tuple[str | None, str]:
    """First claimable case in round order, else the first blocking verdict, else (None, "none").
    `prefer` (HG-018): cases it marks (only this box may take them) are tried first, so a case any box can run
    stays open for another box; the tier barrier and `after` checks below are unchanged."""
    if rnd.get("state") == "closed":
        return None, ("stopped" if rnd.get("closed_reason") == "stopped" else "closed")
    by_id = {c["id"]: c for c in rnd["cases"]}
    blocked: tuple[str | None, str] | None = None

    def takeable(cid: str) -> bool:
        return allowed(cid) and not (cid in local_ids and role_ != PRIMARY)

    order = rnd["cases"]
    if prefer is not None:
        order = [c for c in order if prefer(c["id"])] + [c for c in order if not prefer(c["id"])]
    for c in order:
        cid, rank = c["id"], c["rank"]
        if _done(c):
            continue
        released = False
        cl = c.get("claim")
        if cl and cl.get("state") == "running":
            if alive(cl.get("pid"), cl.get("pid_start")):
                continue
            c["claim"] = None
            released = True
        if not takeable(cid):
            continue
        pre = [by_id[p] for p in after.get(cid, []) if p in by_id]
        if not all(_done(p) for p in pre):  # a red finished prerequisite is claimable: cmd_run's after gate refuses it
            continue
        verdict = None
        for lo in rnd["cases"]:
            if lo["rank"] >= rank or _green(lo):
                continue
            if _red(lo):
                verdict = "tier-gated"
                break
            lcl = lo.get("claim")
            if lcl and lcl.get("state") == "running":
                verdict = verdict or "barrier-wait"
                continue
            if any(_red(by_id[p]) for p in after.get(lo["id"], []) if p in by_id):
                continue  # can never run: does not hold the barrier
            if not takeable(lo["id"]):
                verdict = verdict or "barrier-held"
            else:
                verdict = verdict or "barrier-wait"
        if verdict:
            if blocked is None or verdict == "tier-gated":
                blocked = (cid, verdict)
            continue
        return cid, ("released" if released else "claim")
    return blocked if blocked else (None, "none")
