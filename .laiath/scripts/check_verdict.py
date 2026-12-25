#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Structured check verdict record (task-local JSONL) + reader library.

`record` appends one C1 line to <task-dir>/check-verdicts.jsonl after write-time
validation; `show` prints the latest matching record. Hooks and the monitor read
the record only, never handback prose.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import task_base  # noqa: E402

FILE = "check-verdicts.jsonl"
VERDICTS = ("clear", "not_clear", "escalate", "fail")
MODES = ("review", "gate", "pr-review")
CAP = 2
MIN_REASON = 15

RECORD_HINT = (
    "Record the verdict (hooks read only the record, never handback text):\n"
    "  python .laiath/scripts/check_verdict.py record <task-dir> --mode review|gate|pr-review "
    "--sha <sha> --verdict clear|not_clear|escalate [--fix wp/FIX<n>.md ...] --reason \"<text>\"\n"
    "  --reason is required (>= 15 chars) for not_clear and escalate; --fix lists the FIX briefs "
    "written for a not_clear; a clear takes no --fix.\n"
    "  mode gate + clear is refused unless validation-status.json summary.gate_clear is true at <sha>.\n"
    "  mode gate + clear is also refused (REFUSED repo-ult-not-green) unless repo-ult-runs.jsonl has a "
    "green or exempt record for <sha> (validation_status.py repo-ult <task>, run by the execution agent (runner or executor)) (not for an FL / DL testset).\n"
    "  Fix-loop cap: after 2 consecutive not_clear the 3rd is refused (REFUSED fix-loop-cap); write no "
    "new FIX brief and record escalate instead (--verdict escalate --reason \"<open FINDINGs>\"); "
    "main then spawns plan.\n"
    "  After an escalate, plan runs `check_verdict.py resolve <task-dir> --escalate-ts <ts> --fix wp/FIX<n>.md "
    "... | --no-fix --reason \"<text>\"` (only plan may; `--no-fix` when the resolution needs no new code brief).\n"
    "  In an interactive run the plan limit (ESCALATE_PLAN_LIMIT) is reached at the 2nd or later escalate since the last "
    "resolution and `resolve` is then refused (REFUSED plan-limit-reached) until main records `check_verdict.py "
    "user-answer <task-dir> --escalate-ts <ts> --quote \"<verbatim>\"`.\n"
    "  A recorded user-answer clears the plan limit only for a credential, secret, resource-access or authorization "
    "question or a section-4 condition; any other decision goes through the option pipeline and decide.py record first.\n"
    "  A headless run has no plan limit: plan's resolve alone closes each escalate, and after HEADLESS_ESCALATE_MAX (2) "
    "escalates no further escalate is recorded or forced (the fix loop goes on with not_clear + FIX briefs); a "
    "not_clear recorded before the resolve is refused (escalate-unresolved).\n"
    "  Ceiling: the 4th review/gate not_clear since the last escalate is refused (REFUSED "
    "fix-loop-ceiling); record escalate instead.\n"
    "  Correction: `record ... --supersede <verdict-id>` (ids are the `id` of `show`, `v<n>` by position) appends the "
    "corrected verdict and retires the named record from the effective view (history rows stay, append-only); every "
    "cap and escalate check then runs as if the retired record were absent; an id not in the effective view is "
    "refused (REFUSED unknown-supersede).\n"
)


_DROP = set()  # ids cmd_record treats as absent while it validates a --supersede replacement


def load_all(task_dir) -> list:
    """Every valid history row, each with its positional `id` (`v<n>`, 1-based; rows are append-only)."""
    p = Path(task_dir) / FILE
    out = []
    if not p.is_file():
        return out
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict) and rec.get("verdict") in VERDICTS and rec.get("mode") in MODES:
            rec["id"] = f"v{len(out) + 1}"
            out.append(rec)
    return out


def load(task_dir) -> list:
    """The effective view: history minus the records a later row supersedes (and the ids in _DROP)."""
    rows = load_all(task_dir)
    gone = {r["supersedes"] for r in rows if r.get("supersedes")} | _DROP
    return [r for r in rows if r["id"] not in gone]


def _parse_ts(ts):
    try:
        return datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None


def latest(task_dir, mode=None, sha=None, since=None):
    found = None
    for rec in load(task_dir):
        if mode and rec.get("mode") != mode:
            continue
        if sha:
            rs = str(rec.get("sha", ""))
            if not rs or not (rs.startswith(sha) or sha.startswith(rs)):
                continue
        if since is not None:
            t = _parse_ts(rec.get("ts"))
            if t is None or t.tzinfo is None or t < since:
                continue
        found = rec
    return found


def not_clear_streak(task_dir) -> int:
    n = 0
    for rec in reversed(load(task_dir)):
        if rec["verdict"] != "not_clear":
            break
        n += 1
    return n


ESC_MODES = ("review", "gate")
ESC_FILE = "escalations.jsonl"
# Q4 (ask-user): the first escalate of a loop is plan-resolvable; from the 2nd since the newest resolution on, the plan
# limit is reached and a `resolve` needs a recorded `user-answer` first (for a decision of the four user kinds or a
# section-4 condition; any other decision goes through the option pipeline). (b) None = no limit, (c) 0 = always.
# A headless run (LAIATH_HEADLESS_GOAL=1) has no user: plan's `resolve` alone closes every escalate, and after
# HEADLESS_ESCALATE_MAX escalates plan's resolution stands: no further escalate is recorded or forced (fix-loop-cap
# and the ceiling stop forcing one), so an escalate -> resolve loop cannot form.
ESCALATE_PLAN_LIMIT = 1
HEADLESS_ESCALATE_MAX = 2


def _headless():
    return os.environ.get("LAIATH_HEADLESS_GOAL") == "1"


def plan_limit():
    """The escalates plan may resolve without a user answer (None = all); read per call, never cached."""
    return None if _headless() else ESCALATE_PLAN_LIMIT


def escalates_since_resolve(rows, recs):
    """The review/gate escalate rows `rows` that came after the newest `resolution` row of `recs`: all of them when
    there is none. A resolution of the newest escalate itself is ignored, so the count is the one that applied when that
    escalate was recorded. Read only by the interactive plan limit."""
    rows = list(rows)
    if not rows:
        return rows
    last_ts = str(rows[-1].get("ts"))
    res = [r for r in recs if r.get("kind") == "resolution" and str(r.get("escalate_ts")) != last_ts]
    if not res:
        return rows
    newest = res[-1]
    for i, r in enumerate(rows):
        if str(r.get("ts")) == str(newest.get("escalate_ts")):
            return rows[i + 1:]
    cut = _utc(newest.get("ts"))
    return [r for r in rows if cut is None or (_utc(r.get("ts")) is not None and _utc(r.get("ts")) > cut)]


def headless_escalates_done(task_dir):
    """True in a headless run that already has HEADLESS_ESCALATE_MAX review/gate escalates."""
    return _headless() and len(escalates(task_dir)) >= HEADLESS_ESCALATE_MAX


# Told to `check` up front (inject-subagent-context.py puts it first in the check context), so check
# reviews to the relaxed bar instead of meeting a refusal after the fact.
HEADLESS_CAP_NOTICE = (
    "HEADLESS ESCALATE CAP: this headless task already has %d escalates, each resolved by plan; you cannot "
    "escalate again. Plan's resolutions (the `resolution` rows of the task's escalations.jsonl: their reason and "
    "FIX briefs) are binding: never raise again a finding they settled. Review to the relaxed bar: only a blocking "
    "finding gets a FIX brief and makes the verdict not_clear - a FINDING HIGH that breaks correctness or an "
    "acceptance criterion, and any plan-deviation, [invariant] or evidence-condition-weakened finding (never "
    "deferred). Every MED and LOW finding is reported in check-findings.md with `| DEFERRED own-round: headless "
    "escalate cap` and is not folded into a FIX brief (this replaces the fold-in rule of behavioral-guidelines.md "
    "section 8). With no blocking finding, record clear." % HEADLESS_ESCALATE_MAX
)


def headless_cap_notice(task_dir):
    """HEADLESS_CAP_NOTICE when the headless escalate cap is reached, else None."""
    return HEADLESS_CAP_NOTICE if headless_escalates_done(task_dir) else None

# Q5 (ask-user): the N-th review/gate not_clear since the newest escalate (or task start) is refused and
# forces an escalate, clears in between notwithstanding. None = off.
NOT_CLEAR_CEILING = 4
MIN_QUOTE = 15
# Escalates recorded before this instant may still be closed by a bare plan.md line
# `ESCALATION-RESOLVED <ts>` (legacy). It is the UTC time this code landed (2026-11-10), never a later
# date: every escalate recorded after it needs a `resolve` record in ESC_FILE.
RESOLUTIONS_SINCE = "2026-11-10T05:22:16Z"
ESC_RESOLVED_RE = re.compile(r'^\s*ESCALATION-RESOLVED[ \t]+(\S+)', re.M)
_ULT_HEAD_RE = re.compile(r'^##\s+ULT\b', re.M)
_ULT_TABLE_ROW_RE = re.compile(r'^\|\s*U\d+\s*\|', re.M)
_ULT_NONE_RE = re.compile(r'^\s*none:\s*\S', re.M)
_H2_RE = re.compile(r'^##\s', re.M)


def brief_ult_ok(text) -> bool:
    """Same rule as implement-dispatch-gate: the `## ULT` section has a `| U<n> |` row or a `none: <reason>` line."""
    hm = _ULT_HEAD_RE.search(text)
    if not hm:
        return False
    body = text[hm.end():]
    n = _H2_RE.search(body)
    body = body[:n.start()] if n else body
    return bool(_ULT_TABLE_ROW_RE.search(body) or _ULT_NONE_RE.search(body))


def escalates(task_dir) -> list:
    return [r for r in load(task_dir) if r["verdict"] == "escalate" and r["mode"] in ESC_MODES]


def esc_records(task_dir) -> list:
    """Valid resolution / user-answer lines of ESC_FILE; [] if missing or unreadable."""
    try:
        p = Path(task_dir) / ESC_FILE
        if not p.is_file():
            return []
        out = []
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                rec = json.loads(line.strip())
            except ValueError:
                continue
            if isinstance(rec, dict) and rec.get("kind") in ("resolution", "user-answer"):
                out.append(rec)
        return out
    except OSError:
        return []


def _legacy_resolved(task_dir, ts) -> bool:
    try:
        p = Path(task_dir) / "plan.md"
        if not p.is_file():
            return False
        text = p.read_text(encoding="utf-8", errors="replace")
        return any(m.group(1).strip("`") == ts for m in ESC_RESOLVED_RE.finditer(text))
    except OSError:
        return False


def _utc(ts):
    t = _parse_ts(ts)
    if t is not None and t.tzinfo is None:
        t = t.replace(tzinfo=timezone.utc)
    return t


def _first(recs, kind, ts):
    return next((r for r in recs if r.get("kind") == kind and str(r.get("escalate_ts")) == ts), None)


def open_escalate(task_dir):
    esc = escalates(task_dir)
    if not esc:
        return None
    e = esc[-1]
    ts = str(e.get("ts"))
    recs = esc_records(task_dir)
    limit = plan_limit()
    if _first(recs, "resolution", ts) is not None and (
            limit is None or len(escalates_since_resolve(esc, recs)) <= limit
            or _first(recs, "user-answer", ts) is not None):
        return None
    t, cut = _utc(ts), _utc(RESOLUTIONS_SINCE)
    if t is not None and cut is not None and t < cut and _legacy_resolved(task_dir, ts):
        return None
    return e


def route_brief(task_dir, brief_rel, brief_bytes):
    """(ok, reason): may an unlisted FIX brief be dispatched after a resolved escalate."""
    try:
        esc = escalates(task_dir)
        if not esc:
            return False, "route-closed"
        if open_escalate(task_dir):
            return False, "escalate-open"
        res = _first(esc_records(task_dir), "resolution", str(esc[-1].get("ts")))
        ent = next((x for x in (res or {}).get("fix", [])
                    if isinstance(x, dict) and x.get("path") == brief_rel), None)
        if ent is None:
            return False, "not-listed"
        if hashlib.sha256(brief_bytes).hexdigest() != ent.get("sha256"):
            return False, "hash-mismatch"
        return True, "ok"
    except Exception as ex:  # fail closed
        return False, f"error {type(ex).__name__}"


def _git(task_dir, *args):
    return subprocess.run(["git", *args], cwd=str(task_dir), capture_output=True, text=True)


def _lite_testset(task) -> bool:
    """True when the task's testset is an FL / DL one (task_types.lite_kind): finish needs no local repo-ult."""
    try:
        import task_types  # type: ignore
        import yaml  # type: ignore

        ts = yaml.safe_load((task / "validation-testset.yaml").read_text(encoding="utf-8"))
        return isinstance(ts, dict) and task_types.lite_kind(ts.get("task_type")) is not None
    except Exception:
        return False


def _gate_clear(task_dir: Path, sha: str):
    if not (task_dir / "validation-testset.yaml").is_file():
        return None
    try:
        st = json.loads((task_dir / "validation-status.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if st.get("head_commit") != sha:
        return False
    return (st.get("summary") or {}).get("gate_clear") is True


def _bad(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    return 2


_FAIL_REASON = re.compile(r"^VALIDATION_FAIL\s+([^:]+):")


def _fail_ids(reason: str) -> list:
    m = _FAIL_REASON.match((reason or "").strip())
    return re.split(r"[\s,]+", m.group(1).strip()) if m else []


def _status_entry(st: dict, cid: str):
    for slugs in (st.get("taxonomy") or {}).values():
        for entries in slugs.values():
            for e in entries:
                if e.get("id") == cid:
                    return e
    return None


def _fail_refusal(task: Path, sha: str, ids: list):
    """State refusal of a `fail` verdict, judged from a recompute of the records (status_now), never from
    validation-status.json: (slug, detail) or None."""
    head = _git(task, "rev-parse", "HEAD").stdout.strip()
    if sha != head:
        return "fail-not-head", f"{sha[:12]} is not HEAD {head[:12]}"
    import validation_status  # type: ignore  # script dir is on sys.path (script run / test insert)

    st = validation_status.status_now(task, sha)
    if st is None:
        return "fail-no-testset", "the task has no validation-testset.yaml"
    if (st.get("summary") or {}).get("gate_clear") is True:
        return "fail-gate-clear", "summary.gate_clear is true at HEAD; there is no failure to record"
    for cid in ids:
        e = _status_entry(st, cid)
        if e is not None and e.get("model_limit"):
            return f"fail-model-limit {cid}", "the case is an accepted model limit"
        if e is None or e.get("state") != "fresh" or not e.get("fail_final"):
            return f"fail-not-fail-final {cid}", "the case is not FAIL-FINAL at HEAD"
    return None


_FINDING = re.compile(r"^\s*-?\s*FINDING\s+(BLOCK|HIGH|MED|LOW)\b")


def _invariant_deferred(task: Path) -> list:
    """DEFERRED plan-deviation / [invariant]-DA FINDING lines: [(line_no, text)]."""
    f = task / "check-findings.md"
    if not f.is_file():
        return []
    inv = set()
    da = task / "design-alignment.md"
    if da.is_file():
        for row in da.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"\s*\|\s*(DA-\d+)\s*\|", row)
            if m and "[invariant]" in row:
                inv.add(m.group(1))
    hits = []
    for n, line in enumerate(f.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if not _FINDING.match(line) or "| DEFERRED" not in line:
            continue
        if "plan-deviation" in line or "evidence-condition-weakened" in line or any(d in inv for d in re.findall(r"DA-\d+", line)):
            hits.append((n, line.strip()))
    return hits


def _fix_candidates(f, base, task):
    """Candidate paths for a --fix argument. A Windows-style path (backslashes) is accepted on every
    platform: on POSIX a backslash is an ordinary filename character, so the slash form is tried too."""
    fp = f.replace("\\", "/")
    return (Path(f), base / f, task / f, Path(fp), base / fp, task / fp)


def cmd_record(a) -> int:
    sup = getattr(a, "supersede", None)
    if sup:
        task = Path(a.task_dir)
        if task.is_dir() and sup not in {r["id"] for r in load(task)}:
            print(f"REFUSED unknown-supersede: {sup} is not a record id of the effective view of {FILE}; "
                  "use an `id` printed by `check_verdict.py show`")
            return 6
        _DROP.add(sup)
    try:
        return _record(a)
    finally:
        _DROP.clear()


def _record(a) -> int:
    task = Path(a.task_dir)
    if not task.is_dir():
        return _bad(f"task dir not found: {task}")
    if a.verdict in ("not_clear", "escalate") and len((a.reason or "").strip()) < MIN_REASON:
        return _bad(f"--reason of >= {MIN_REASON} chars is required for {a.verdict}")
    if a.verdict == "clear":
        hits = _invariant_deferred(task)
        if hits:
            print(f"REFUSED invariant-deferred: check-findings.md:{hits[0][0]} {hits[0][1][:100]}")
            return 6
    fail_ids = []
    if a.verdict == "fail":
        fail_ids = _fail_ids(a.reason)
        if a.mode != "gate":
            return _bad("--verdict fail is recorded only with --mode gate")
        if not fail_ids:
            return _bad("--verdict fail needs --reason starting 'VALIDATION_FAIL <ids>:'")
    r = _git(task, "rev-parse", "--verify", f"{a.sha}^{{commit}}")
    sha = r.stdout.strip()
    if r.returncode != 0 or len(sha) != 40:
        return _bad(f"sha does not resolve to a commit: {a.sha}")
    if a.verdict == "fail":
        ref = _fail_refusal(task, sha, fail_ids)
        if ref:
            print(f"REFUSED {ref[0]}: {ref[1]}")
            return 6
    base = task_base.checkout_root(task) or Path.cwd()
    base_res = base.resolve()
    fixes = []
    for f in a.fix or []:
        hit = next((c for c in _fix_candidates(f, base, task) if c.is_file()), None)
        if hit is None:
            return _bad(f"--fix path does not exist: {f}")
        try:
            fixes.append(hit.resolve().relative_to(base_res).as_posix())
        except ValueError:
            return _bad(f"--fix path outside the repository: {f}")
    gate_clear = _gate_clear(task, sha)
    if a.verdict == "clear" and fixes:
        print("REFUSED clear-with-fix: a clear verdict cannot list FIX briefs")
        return 6
    if a.mode == "gate" and a.verdict == "clear" and (task / "validation-testset.yaml").is_file() and not _lite_testset(task):
        import repo_ult  # type: ignore  # script dir is on sys.path (script run / test insert)

        if not repo_ult.REPO_ULT_SKIPPED:
            st = repo_ult.state_at(task, sha)
            if st not in repo_ult.GREEN_STATES:
                print(f"REFUSED repo-ult-not-green: repo-ult-runs.jsonl has {st} for {sha[:12]}; dispatch the execution agent (runner or executor) "
                      f"for validation_status.py repo-ult {a.task_dir}")
                return 6
    if a.mode == "gate" and a.verdict == "clear" and gate_clear is False:
        print("REFUSED gate-clear-not-green: validation-status.json summary.gate_clear is not true at "
              f"{sha[:12]}; a gate clear cannot be recorded")
        return 6
    if a.verdict == "not_clear" and a.mode in ESC_MODES:
        oe = open_escalate(task)
        if oe:
            print(f"check_verdict: refused (escalate-unresolved) - the newest check escalate ({oe.get('ts')}) has no "
                  "resolution record\n"
                  f"NEXT: return the open escalate ({oe.get('ts')}) to your parent so the plan agent writes the FIX "
                  "briefs and runs check_verdict.py resolve; record no verdict meanwhile\n"
                  "DETAIL: in an interactive run the plan limit (ESCALATE_PLAN_LIMIT) may also hold the resolution until a "
                  "user-answer is recorded for a user-kind decision or a section-4 condition")
            return 6
    done = headless_escalates_done(task)
    if a.verdict == "escalate" and a.mode in ESC_MODES and done:
        print("check_verdict: refused (headless-escalate-cap) - a headless escalate is refused after "
              f"{HEADLESS_ESCALATE_MAX} resolved escalates\n"
              "NEXT: record not_clear with the FIX briefs of the blocking findings (--verdict not_clear --fix "
              "wp/FIX<n>.md --reason \"<blocking FINDINGs>\"), or clear\n"
              "DETAIL: HEADLESS_CAP_NOTICE in .laiath/scripts/check_verdict.py gives the relaxed review bar")
        return 6
    if a.verdict == "not_clear" and not done and not_clear_streak(task) >= CAP:
        print(f"REFUSED fix-loop-cap: {CAP} consecutive not_clear records already exist. Write no new FIX "
              "brief. Record instead:\n"
              f"  python .laiath/scripts/check_verdict.py record {a.task_dir} --mode {a.mode} --sha {a.sha} "
              "--verdict escalate --reason \"<open FINDINGs>\"")
        return 6
    if a.verdict == "not_clear" and a.mode in ESC_MODES and NOT_CLEAR_CEILING is not None and not done:
        n = 1
        for r in reversed(load(task)):
            if r["verdict"] == "escalate" and r["mode"] in ESC_MODES:
                break
            if r["verdict"] == "not_clear" and r["mode"] in ESC_MODES:
                n += 1
        if n >= NOT_CLEAR_CEILING:
            print(f"REFUSED fix-loop-ceiling: this would be review/gate not_clear number {n} since the last "
                  f"escalate (ceiling {NOT_CLEAR_CEILING}), clears in between notwithstanding. Record "
                  f"escalate instead:\n  python .laiath/scripts/check_verdict.py record {a.task_dir} "
                  f"--mode {a.mode} --sha {a.sha} --verdict escalate --reason \"<open FINDINGs>\"")
            return 6
    dirty = bool(_git(task, "status", "--porcelain", "-uno").stdout.strip())
    rec = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "id": f"v{len(load_all(task)) + 1}",
        "mode": a.mode, "sha": sha, "verdict": a.verdict,
        "reason": (a.reason or "").strip(), "fix": fixes,
        "gate_clear": gate_clear, "dirty": dirty,
    }
    if a.supersede:
        rec["supersedes"] = a.supersede
    path = task / FILE
    glue = ""
    if path.is_file() and path.stat().st_size > 0:
        with open(path, "rb") as rf:
            rf.seek(-1, 2)
            glue = "" if rf.read(1) == b"\n" else "\n"
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(glue + json.dumps(rec, ensure_ascii=False) + "\n")
    if a.verdict == "fail":
        print(f"VALIDATION-FAIL {sha[:12]} {' '.join(fail_ids)}")
        return 0
    print(f"VERDICT-RECORDED {a.mode} {sha[:12]} {a.verdict}"
          + (f" (supersedes {a.supersede})" if a.supersede else ""))
    return 0


def _append(path: Path, rec: dict):
    glue = ""
    if path.is_file() and path.stat().st_size > 0:
        with open(path, "rb") as rf:
            rf.seek(-1, 2)
            glue = "" if rf.read(1) == b"\n" else "\n"
    with open(path, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(glue + json.dumps(rec, ensure_ascii=False) + "\n")


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def cmd_resolve(a) -> int:
    task = Path(a.task_dir)
    if not task.is_dir():
        return _bad(f"task dir not found: {task}")
    if len((a.reason or "").strip()) < MIN_REASON:
        return _bad(f"--reason of >= {MIN_REASON} chars is required for resolve")
    esc = escalates(task)
    if not esc or str(esc[-1].get("ts")) != a.escalate_ts:
        print(f"REFUSED not-newest-escalate: {a.escalate_ts} is not the newest review/gate escalate; "
              f"use the ts of the newest escalate record in {ESC_FILE} (the last review/gate row)")
        return 6
    recs = esc_records(task)
    if _first(recs, "resolution", a.escalate_ts) is not None:
        print(f"REFUSED already-resolved: escalate {a.escalate_ts} already has a resolution record; "
              "it is final (append-only, no re-record): dispatch the next review/gate with a new wp/FIX<n>.md brief and record its verdict")
        return 6
    if not a.fix and not a.no_fix:
        return _bad("--fix wp/FIX<n>.md ... or --no-fix is required")
    base = (task_base.checkout_root(task) or Path.cwd()).resolve()
    wp = (task / "wp").resolve()
    fixes = []
    for f in (a.fix or []):
        hit = next((c for c in _fix_candidates(f, base, task) if c.is_file()), None)
        if hit is None or wp not in hit.resolve().parents:
            print(f"REFUSED brief-missing: {f} is not a file under {task / 'wp'}")
            return 6
        data = hit.read_bytes()
        text = data.decode("utf-8", errors="replace")
        if not brief_ult_ok(text):
            print(f"REFUSED brief-no-ult: {f} has no `## ULT` row (| U<n> | ...) or none: line")
            return 6
        try:
            rel = hit.resolve().relative_to(base).as_posix()
        except ValueError:
            return _bad(f"--fix path outside the repository: {f}")
        fixes.append({"path": rel, "sha256": hashlib.sha256(data).hexdigest()})
    limit = plan_limit()
    n_loop = len(escalates_since_resolve(esc, recs))
    if limit is not None and n_loop > limit and _first(recs, "user-answer", a.escalate_ts) is None:
        print(f"REFUSED plan-limit-reached: the interactive plan limit (ESCALATE_PLAN_LIMIT {limit}) is reached for "
              f"this loop (escalate number {n_loop} since the last resolution)\n"
              "NEXT: a recorded user-answer clears it when the decision is a credential, secret, resource-access or "
              f"authorization question or a section-4 condition (check_verdict.py user-answer {a.task_dir} "
              f"--escalate-ts {a.escalate_ts} --quote \"<text>\")\n"
              "DETAIL: any other decision goes through the option pipeline and decide.py record first")
        return 6
    _append(task / ESC_FILE, {"kind": "resolution", "escalate_ts": a.escalate_ts, "fix": fixes,
                              "reason": a.reason.strip(), "ts": _now()})
    print(f"RESOLUTION-RECORDED {a.escalate_ts} {len(fixes)} briefs")
    return 0


def cmd_user_answer(a) -> int:
    task = Path(a.task_dir)
    if not task.is_dir():
        return _bad(f"task dir not found: {task}")
    if len((a.quote or "").strip()) < MIN_QUOTE:
        return _bad(f"--quote of >= {MIN_QUOTE} chars is required")
    if a.escalate_ts not in {str(r.get("ts")) for r in escalates(task)}:
        print(f"REFUSED not-an-escalate: {a.escalate_ts} is not a review/gate escalate ts")
        return 6
    _append(task / ESC_FILE, {"kind": "user-answer", "escalate_ts": a.escalate_ts, "quote": a.quote.strip(),
                              "ts": _now()})
    print(f"USER-ANSWER-RECORDED {a.escalate_ts}")
    return 0


def cmd_show(a) -> int:
    since = None
    if a.since:
        since = _parse_ts(a.since)
        if since is None:
            return _bad(f"bad --since: {a.since}")
        if since.tzinfo is None:
            since = since.replace(tzinfo=timezone.utc)
    rec = latest(a.task_dir, mode=a.mode, sha=a.sha, since=since)
    if rec is None:
        print("NO-VERDICT")
        return 3
    print(json.dumps(rec, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("task_dir")
    r.add_argument("--mode", required=True, choices=MODES)
    r.add_argument("--sha", required=True)
    r.add_argument("--verdict", required=True, choices=VERDICTS)
    r.add_argument("--fix", action="extend", nargs="+")
    r.add_argument("--reason", default="")
    r.add_argument("--supersede", metavar="VERDICT_ID", default=None)
    r.set_defaults(fn=cmd_record)
    rs = sub.add_parser("resolve")
    rs.add_argument("task_dir")
    rs.add_argument("--escalate-ts", required=True)
    rg = rs.add_mutually_exclusive_group()
    rg.add_argument("--fix", action="extend", nargs="+")
    rg.add_argument("--no-fix", action="store_true")
    rs.add_argument("--reason", default="")
    rs.set_defaults(fn=cmd_resolve)
    ua = sub.add_parser("user-answer")
    ua.add_argument("task_dir")
    ua.add_argument("--escalate-ts", required=True)
    ua.add_argument("--quote", default="")
    ua.set_defaults(fn=cmd_user_answer)
    s = sub.add_parser("show")
    s.add_argument("task_dir")
    s.add_argument("--mode", choices=MODES)
    s.add_argument("--sha")
    s.add_argument("--since")
    s.set_defaults(fn=cmd_show)
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:
        return 2 if e.code not in (0, None) else 0
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
