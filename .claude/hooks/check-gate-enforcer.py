#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Check Gate Enforcer -- Stop hook (headless only, R5 of 10-01-harness-newtest7-cost).

newtest7 (and the two runs before it) reached gate_ready and ended the session
without ever dispatching `check`. When LAIATH_HEADLESS_GOAL=1 and the current task
is gate_ready at the live HEAD, block Stop unless the structured check verdict
record (check_verdict.latest, mode gate, sha HEAD) is `clear`, summary.gate_clear
is true at HEAD, the record is newer than HEAD's commit and the newest
`validation-runs.jsonl` record, AND a completed `owner: check` ledger item ended
after that bound with the autoclose evidence `verdict=clear gate <HEAD12>`.
Handback text is never read.
The result-gate verdict check is skipped (RESULT_GATE_SKIPPED = True): Stop is allowed at a gate_ready HEAD
when summary.gate_clear is true; the verdict check above runs only when the constant is False.
The repo-ult step is skipped too (repo_ult.REPO_ULT_SKIPPED = True): no REPO-ULT: step is named; it is added back only when that constant is False.

At most 2 blocks per HEAD sha (counter `<task_dir>/.check-gate-blocks.json`).
Fails open on any exception.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

if sys.platform == "win32":
    import io as _io
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    elif hasattr(sys.stdout, "detach"):
        sys.stdout = _io.TextIOWrapper(
            sys.stdout.detach(), encoding="utf-8", errors="replace"
        )

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from _hook_errors import fault_point, hook_error, repeat_form, system_cap
except Exception as _e:
    print(json.dumps({"systemMessage": f"HOOK-ERROR check-gate-enforcer helper-import {type(_e).__name__}: {_e}"}))
    sys.exit(0)

NAME = "check-gate-enforcer"

PROJECT_DIR = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
MAX_BLOCKS_PER_HEAD = 2
COUNTER_NAME = ".check-gate-blocks.json"
# User ruling 2026-12-18: the result-gate verdict is always skipped; finish needs
# summary.gate_clear at HEAD only. The verdict branch of main() is kept and runs only when this is False.
RESULT_GATE_SKIPPED = True


_STOP_TAIL = "this stop is blocked at most %d times per HEAD; if a stage cannot finish, report it instead of ending the turn." % MAX_BLOCKS_PER_HEAD


def _detail_file(task_dir, rid: str, text: str):
    """Playbook R12: store a long detail in `<task dir>/hook-detail/check-gate-enforcer-<id>.md` (same path on a repeat, overwritten);
    the project-relative path, or None when the write fails or LAIATH_HOOK_DETAIL_INLINE=1 (the caller keeps the text inline)."""
    if os.environ.get("LAIATH_HOOK_DETAIL_INLINE") == "1":
        return None
    try:
        d = Path(task_dir) / "hook-detail"
        d.mkdir(parents=True, exist_ok=True)
        f = d / f"{NAME}-{rid}.md"
        f.write_text(text.rstrip("\n") + "\n", encoding="utf-8")
        try:
            return f.resolve().relative_to(PROJECT_DIR).as_posix()
        except ValueError:
            return f.as_posix()
    except OSError:
        return None


def _message(rid: str, what: str, nxt: str, details=(), stop: str = _STOP_TAIL) -> str:
    """Hook message contract (SID-009 M1): verdict, NEXT on line 2, STOP, DETAIL lines."""
    return "\n".join([f"{NAME}: blocked ({rid}) \u2014 {what}", f"NEXT: {nxt}", f"STOP: {stop}"]
                     + [f"DETAIL: {d}" for d in details])


def _is_headless() -> bool:
    return os.environ.get("LAIATH_HEADLESS_GOAL") == "1"


def _task_dir() -> Path | None:
    scripts = PROJECT_DIR / ".laiath" / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    from common.paths import get_repo_root  # type: ignore
    import os as _os, sys as _sys
    _d = _os.path.dirname(_os.path.abspath(__file__))
    if _d not in _sys.path:
        _sys.path.insert(0, _d)
    import _task_pointer as _tp

    repo_root = get_repo_root(PROJECT_DIR)
    td = _tp.current_task_path(repo_root)
    return td if td is not None and Path(td).is_dir() else None


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=str(PROJECT_DIR), capture_output=True, text=True,
        timeout=8, check=True,
    ).stdout.strip()


def _head() -> str:
    return _git("rev-parse", "HEAD")


def _head_time() -> datetime:
    return datetime.fromisoformat(_git("show", "-s", "--format=%cI", "HEAD"))


def _parse(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _gate_ready_at(task_dir: Path, head: str) -> bool:
    p = task_dir / "validation-status.json"
    if not p.is_file():
        return False
    st = json.loads(p.read_text(encoding="utf-8"))
    return bool(st.get("summary", {}).get("gate_ready")) and st.get("head_commit") == head


def _check_done_after(task_dir: Path, since: datetime, head: str) -> bool:
    # Same resolution as task.py / subtasks.py: the env ledger wins; an env path with no file is an
    # empty ledger (no fallback to the task-dir file).
    p = Path(os.environ.get("LAIATH_SUBTASKS_FILE") or str(task_dir / "subtasks.json"))
    if not p.is_file():
        return False
    suffix = f" verdict=clear gate {head[:12]}"
    items = json.loads(p.read_text(encoding="utf-8")).get("items", {})
    for it in items.values():
        if (it.get("owner") == "check" and it.get("status") == "completed" and it.get("ended_at")
                and str(it.get("evidence") or "").rstrip().endswith(suffix)):
            if _parse(it["ended_at"]) >= since:
                return True
    return False


def _last_run_time(task_dir: Path) -> datetime:
    last = datetime.min.replace(tzinfo=timezone.utc)
    p = task_dir / "validation-runs.jsonl"
    if not p.is_file():
        return last
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            ts = _parse(json.loads(line)["timestamp"])
        except Exception:
            continue
        last = max(last, ts)
    return last


def _gate_clear_at(task_dir: Path, head: str) -> bool:
    st = json.loads((task_dir / "validation-status.json").read_text(encoding="utf-8"))
    return st.get("head_commit") == head and (st.get("summary") or {}).get("gate_clear") is True


def _verdict_mod():
    scripts = PROJECT_DIR / ".laiath" / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import check_verdict  # type: ignore

    return check_verdict


def _repo_ult_mod():
    scripts = PROJECT_DIR / ".laiath" / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import repo_ult  # type: ignore

    return repo_ult


def _lite_testset(task_dir: Path) -> bool:
    """True when `summary.lite` of validation-status.json (FL / DL testset, task_types.lite_kind, computed by
    validation_status.py) is set: finish needs no repo-ult record. Read from the status JSON, not the testset YAML:
    the hook runs under `python -I -S`, where PyYAML is not importable (HG-020). Callers reach it only after
    _gate_ready_at, so the summary is for HEAD."""
    try:
        st = json.loads((task_dir / "validation-status.json").read_text(encoding="utf-8"))
        return bool((st.get("summary") or {}).get("lite"))
    except Exception:
        return False


def _bump_counter(task_dir: Path, head: str) -> bool:
    """Return True if a block is still allowed for this head (and record it)."""
    p = task_dir / COUNTER_NAME
    try:
        counts = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}
    except Exception:
        counts = {}
    n = int(counts.get(head, 0))
    if n >= MAX_BLOCKS_PER_HEAD:
        return False
    counts[head] = n + 1
    p.write_text(json.dumps(counts), encoding="utf-8")
    return True


def _task_label(task_dir: Path) -> str:
    try:
        return task_dir.resolve().relative_to(PROJECT_DIR).as_posix()
    except Exception:
        return task_dir.as_posix()


def _is_pr_review(task_dir: Path) -> bool:
    scripts = PROJECT_DIR / ".laiath" / "scripts"
    if str(scripts) not in sys.path:
        sys.path.insert(0, str(scripts))
    import task_types  # type: ignore

    return task_types.task_type(task_dir) == "pr-review"


def _fix_max_rounds() -> int:
    try:
        p = json.loads((PROJECT_DIR / ".laiath" / "pr-review-policy.json").read_text(encoding="utf-8"))
        n = (p.get("fix_round") or {}).get("max_rounds")
        if isinstance(n, int) and not isinstance(n, bool) and n >= 1:
            return n
    except Exception:
        pass
    return 2


def _pr_fix_next(task_dir: Path, t: str, status: str):
    """None when the final status at the head is done; else (why, next step) for the R7 round or the publish step.
    A read error of pr-fix.json fails closed (R7 step)."""
    p = task_dir / "pr-fix.json"
    if not p.is_file():
        if status == "PASS":
            return None
        fx = {}
        n = 0
    else:
        try:
            fx = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(fx, dict):
                raise ValueError("not an object")
            rounds = fx.get("rounds")
            n = len(rounds) if isinstance(rounds, list) else 0
        except Exception as e:
            return (f"{t}/pr-fix.json cannot be read ({type(e).__name__})",
                    f"run R7 (`pr_fix.py open {t}`) after repairing {t}/pr-fix.json, then re-score with `review_score.py {t}`.")
    if status == "PASS":
        pub = fx.get("publish") if isinstance(fx.get("publish"), dict) else {}
        st = pub.get("state", "pending")
        if st in ("pushed", "pr-opened", "declined"):
            return None
        err = str(pub.get("error") or "")
        att = pub.get("attempts")
        att = att if isinstance(att, int) and not isinstance(att, bool) else 0
        if st == "failed" and (att >= 2 or err.startswith("pr-moved")):
            return None
        if st == "failed":
            return (f"publish failed (attempt {att}): {err[:200]}",
                    f"run `pr_fix.py publish {t}` (the one retry).")
        return (f"PASS but publish state is {st}", f"run `pr_fix.py publish {t}`.")
    # FAIL
    if fx.get("state") == "exhausted":
        return None
    mx = _fix_max_rounds()
    if n < mx:
        return (f"status FAIL with {n} of {mx} fix rounds used",
                f"run R7 round {n + 1} (`pr_fix.py open {t}`), then re-score with `review_score.py {t}`.")
    return (f"status FAIL, fix rounds {n} reached the bound {mx}, state {fx.get('state')}",
            f"run `pr_fix.py open {t}` (it writes state exhausted), then `review_score.py {t}`.")


def _pr_review_stop(task_dir: Path, head: str) -> None:
    """pr-review done rule (C8): review-score.json status PASS or FAIL at head. Exits the process."""
    t = _task_label(task_dir)
    try:
        sc = json.loads((task_dir / "review-score.json").read_text(encoding="utf-8"))
        if not isinstance(sc, dict):
            sc = {}
    except Exception:
        sc = {}
    try:
        c1 = json.loads((task_dir / "pr-intake.json").read_text(encoding="utf-8"))
        pr_head = c1.get("head_sha") if isinstance(c1, dict) else None
    except Exception:
        pr_head = None
    if not isinstance(pr_head, str) or not pr_head:
        pr_head = None
    nxt = None   # (why, next step) when a final status at the head still needs the R7 / publish step
    if pr_head is not None and sc.get("status") in ("PASS", "FAIL") and sc.get("head_sha") == pr_head:
        nxt = _pr_fix_next(task_dir, t, sc.get("status"))
        if nxt is None:
            sys.exit(0)
    at_head = bool(pr_head) and sc.get("head_sha") == pr_head
    ns = [str(x) for x in (sc.get("not_scored") or [])] if at_head else []
    rem = [(f"{x.get('reason')}: {x.get('remedy')}" if isinstance(x, dict) else str(x))
           for x in (sc.get("remedy") or [])] if at_head else []
    if not _bump_counter(task_dir, head):
        sys.exit(0)
    step = f"run the remedy items, then run `review_score.py {t}` until it writes status PASS or FAIL at this head."
    if nxt is not None:
        why, step = nxt
    elif pr_head is None:
        why = f"no {t}/pr-intake.json head_sha"
    elif not sc:
        why = f"no {t}/review-score.json"
    elif sc.get("head_sha") != pr_head:
        why = f"review-score.json is for head {sc.get('head_sha')}, not {pr_head}"
    else:
        why = (f"review-score.json status is {sc.get('status')}, not PASS or FAIL; not_scored: "
               + (", ".join(ns) or "none listed") + "; remedy: " + ("; ".join(rem) or "none listed"))
    shown = pr_head or head
    reason = _message("pr-review-score", f"headless: pr-review task {t} is not finished at PR head {shown}: {why}.",
                      step)
    print(json.dumps({
        "decision": "block",
        "reason": repeat_form(NAME, _PAYLOAD, reason),
    }, ensure_ascii=False))
    sys.exit(0)


def _valid_pause_hit(payload, role):
    """A valid pause (live agent, validation job, ...) means main waits, not reports:
    emit `valid_pause.hit` and return True. Any failure returns False and the old check runs (fail open)."""
    try:
        import time
        from _valid_pause import valid_pause
        p = valid_pause(payload, role)
        if p is None:
            return False
        try:
            from _hook_errors import append_event
            sid = payload.get("session_id")
            append_event(os.environ.get("CLAUDE_PROJECT_DIR") or payload.get("cwd") or "",
                         {"event_name": "valid_pause.hit", "timestamp": time.time(), "session_id": sid if isinstance(sid, str) else "",
                          "hook": NAME, "role": role, "kind": p.kind})
        except Exception:
            pass
        return True
    except Exception:
        return False


_PAYLOAD = None   # the stdin payload of this call, for repeat_form


def main() -> None:
    global _PAYLOAD
    payload = None
    try:
        fault_point(NAME)
        if not _is_headless():
            sys.exit(0)
        try:
            payload = json.loads(sys.stdin.buffer.read().decode("utf-8", errors="replace") if hasattr(sys.stdin, "buffer") else sys.stdin.read())
            _PAYLOAD = payload
            import _task_pointer as _tpp
            _tpp.set_payload(payload)
        except Exception as e:
            hook_error(NAME, e, None, "open")
        task_dir = _task_dir()
        if task_dir is None:
            sys.exit(0)
        head = _head()
        if _is_pr_review(task_dir):
            _pr_review_stop(task_dir, head)  # always exits
        if not _gate_ready_at(task_dir, head):
            sys.exit(0)
        if RESULT_GATE_SKIPPED and _gate_clear_at(task_dir, head):
            sys.exit(0)
        cv = _verdict_mod()
        rec = cv.latest(task_dir, mode="gate", sha=head)
        bound = max(_head_time(), _last_run_time(task_dir))
        if rec is not None and rec.get("verdict") == "clear" and _gate_clear_at(task_dir, head):
            ts = cv._parse_ts(rec.get("ts"))
            if ts is not None:
                ts = ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)
                if ts >= bound and _check_done_after(task_dir, bound, head):
                    sys.exit(0)
        if isinstance(payload, dict) and _valid_pause_hit(payload, "main-headless"):
            sys.exit(0)  # a valid pause is not a final report (placed after the clear check, before the counted block)
        bg = payload.get("background_tasks") if isinstance(payload, dict) else None
        if isinstance(bg, list) and any(not isinstance(b, dict) or b.get("status") in (None, "running") for b in bg):
            sys.exit(0)  # main waits on a live background task: the check agent may be it; no counted block is spent
        if not _bump_counter(task_dir, head):
            sys.exit(0)
        t = _task_label(task_dir)
        verdict = rec.get("verdict") if rec else None
        dispatch = (
            f"dispatch a `check` agent (SUBTASK) with `CHECK-MODE: gate {head}`, citing {t}/plan.md and "
            f"{t}/wp/ in the dispatch prompt; register it first with "
            f"`python .laiath/scripts/subtasks.py add --title 'check at HEAD' --owner check` "
            "and pass its `SUBTASK: t<N>` line."
        )
        verdict_note = ("the check agent (not main; main's record calls are denied) records its verdict as follows:\n"
                        + cv.RECORD_HINT)
        gate_head = f"headless: task is gate_ready at HEAD {head} but "
        if RESULT_GATE_SKIPPED:
            rid = "gate-not-clear"
            what = gate_head + "summary.gate_clear is not true (result gate skipped: finish needs gate_clear only)."
            steps = [f"run `python .laiath/scripts/validation_status.py summary {t}` and follow its NEXT"]
            verdict_note = ""
        elif verdict == "escalate":
            rid = "gate-escalate"
            what = gate_head + "the newest gate verdict is escalate."
            steps = [f"spawn `plan` with {t}/check-findings.md and the open FIX briefs",
                     f"after plan resolves it, {dispatch}"]
        elif verdict == "not_clear":
            rid = "gate-not-clear"
            what = gate_head + "the newest gate verdict is not_clear."
            steps = ["run the fix loop (implement the FIX briefs listed in the record, then re-run the gate)", dispatch]
        else:
            rid = "gate-no-clear"
            what = gate_head + "no clear gate verdict is recorded for it."
            steps = [dispatch, "a clear verdict must also be newer than that commit and the last validation run, with "
                               "summary.gate_clear true and the check agent's completion evidence"]
        ru = _repo_ult_mod()
        ru_state = "green" if (ru.REPO_ULT_SKIPPED or _lite_testset(task_dir)) else ru.state_at(task_dir, head)  # skipped or lite: no repo-ult step
        if ru_state not in ru.GREEN_STATES:
            if ru_state == "missing":
                steps.insert(0, f"REPO-ULT: no repo-wide record at {head[:12]}: dispatch `runner` (or `executor` for a run at or above the executor threshold, see docs/harness/waiting-time-playbook.md) with a line "
                                f"`REPO-ULT: {t}` for `validation_status.py repo-ult {t} --detach`")
            else:
                steps.insert(0, f"REPO-ULT: {ru_state} at {head[:12]}: send the newest repo-ult record's log and "
                                f"exit code to `debug` (record {t}/repo-ult-runs.jsonl)")
            rid = "repo-ult+" + rid
        then_txt = "\n".join([f"then: {x}" for x in steps[1:]] + ([verdict_note] if verdict_note else []))
        hint_path = _detail_file(task_dir, rid.split("+")[-1], then_txt)
        details = [f"then steps and how check records its verdict: see {hint_path}" if hint_path else then_txt]
        tail = _STOP_TAIL if RESULT_GATE_SKIPPED else "do not end the turn before check returns; " + _STOP_TAIL
        reason = _message(rid, what, steps[0], details, tail)
        hint = ""
        # `reason` carries the full recovery text for the agent.
        print(json.dumps({
            "decision": "block",
            "reason": repeat_form(NAME, _PAYLOAD, reason + hint),
        }, ensure_ascii=False))
        sys.exit(0)
    except SystemExit:
        raise
    except Exception as e:
        hook_error(NAME, e, payload, "open")  # fail open, with a signal


if __name__ == "__main__":
    main()
