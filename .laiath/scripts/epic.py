#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Epic / stage helper: one child task per roadmap stage, a fixed-schema handoff file in the
parent, a per-model capability file, stage exit (handoff + next command).

Subcommands: confirm, create, merge (headless), path-start, seed-caps, summary, stage-exit, show, validate, validate-plan,
attach, prompts, context.
Run from inside the repo (cwd walks up to the nearest dir holding `.laiath/`).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

import gpu_target  # noqa: E402
import laiath_resolve  # noqa: E402

HANDOFF_SCHEMA_V1 = "laiath.epic-handoff/v1"
HANDOFF_SCHEMA = "laiath.epic-handoff/v2"
HANDOFF_SCHEMAS = (HANDOFF_SCHEMA_V1, HANDOFF_SCHEMA)
SESSIONS = ("quality", "perf")
CAPS_SCHEMA = "laiath.capabilities/v1"
DONE = ("completed", "done")
OPTIMIZE = ("run", "next", "declined", "waived", "none")
STATUSES = ("pending",) + DONE + ("skipped",)
STAGE_ID_RE = re.compile(r"^S\d+$")
SHARED_SECTIONS = ("Shared decisions", "Baseline inheritance", "Platform data")
PLAN_HEADINGS = ("Roadmap",) + SHARED_SECTIONS + ("Stage exit rule",)
FROZEN_HEADING = "## Parent shared decisions (frozen at create)"
PLAN_MAX_BYTES = 8192
ENTRY_KEYS = ("stage", "task", "status", "commit", "finished", "capability_rows_changed",
              "known_limits", "inherits", "smoke_rerun")


def repo_root() -> Path:
    p = Path.cwd().resolve()
    for d in (p, *p.parents):
        if (d / ".laiath").is_dir():
            return d
    raise SystemExit("epic: no .laiath/ found above cwd")


def tasks_dir(root: Path) -> Path:
    return root / ".laiath" / "tasks"


def resolve_task(arg: str, root: Path) -> Path:
    if os.path.isabs(arg):
        return Path(arg)
    if "/" in arg or arg.startswith(".laiath"):
        return root / arg
    return tasks_dir(root) / arg


def rel(root: Path, p: Path) -> str:
    return p.resolve().relative_to(root.resolve()).as_posix()


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def write_json(p: Path, data) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def load_scope(parent: Path) -> dict:
    sp = parent / "scope" / "scope.json"
    if not sp.is_file():
        raise SystemExit(f"epic: {sp} not found")
    return read_json(sp)


def roadmap_of(scope: dict) -> list:
    return [s for s in scope.get("roadmap") or [] if isinstance(s, dict)]


def _stage_caps(stages: list) -> list:
    return [c for s in stages for c in s.get("capabilities") or [] if isinstance(c, str)]


def prior_caps_of(scope: dict, stage_id, only=None) -> list:
    """Capabilities of the roadmap stages strictly before `stage_id` (`only`: keep just those stage ids); [] when absent."""
    road = roadmap_of(scope)
    for i, s in enumerate(road):
        if s.get("id") == stage_id:
            return _stage_caps([p for p in road[:i] if only is None or p.get("id") in only])
    return []


def later_caps_of(scope: dict, stage_id) -> list:
    """Capabilities of the roadmap stages strictly after `stage_id`; [] when absent."""
    road = roadmap_of(scope)
    for i, s in enumerate(road):
        if s.get("id") == stage_id:
            return _stage_caps(road[i + 1:])
    return []


def handoff_path(parent: Path) -> Path:
    return parent / "handoff.json"


def load_handoff(parent: Path) -> dict:
    hp = handoff_path(parent)
    if not hp.is_file():
        raise SystemExit(f"epic: {hp} not found (run confirm / create first)")
    return read_json(hp)


# --------------------------------------------------------------------------- shared decisions

def plan_sections(text: str) -> dict:
    """`## name` sections of a plan text: name -> body lines (line based, so CRLF == LF; headings
    inside ``` fences ignored; `###` stays inside; lines rstripped; leading/trailing blanks dropped)."""
    secs: dict = {}
    cur = None
    fence = False
    for line in text.splitlines():
        line = line.rstrip()
        if line.lstrip().startswith("```"):
            fence = not fence
        elif not fence and line.startswith("## "):
            cur = line[3:]
            secs.setdefault(cur, [])
            continue
        if cur is not None:
            secs[cur].append(line)
    out = {}
    for name, body in secs.items():
        while body and not body[-1]:
            body.pop()
        while body and not body[0]:
            body.pop(0)
        out[name] = body
    return out


def frozen_text(text: str) -> str:
    """The copied-down text: the three shared sections that exist, in fixed order ('' if none)."""
    secs = plan_sections(text)
    parts = ["\n".join([f"## {n}"] + secs[n]) for n in SHARED_SECTIONS if n in secs]
    return "\n\n".join(parts)


def sha12(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def read_plan(parent: Path):
    p = parent / "plan.md"
    return p.read_bytes().decode("utf-8", errors="replace") if p.is_file() else None


def plan_findings(text: str) -> list:
    out = []
    n = len(text.replace("\r\n", "\n").encode("utf-8"))
    if n > PLAN_MAX_BYTES:
        out.append(f"parent-plan-thick: plan.md is {n} bytes (max {PLAN_MAX_BYTES})")
    secs = plan_sections(text)
    for h in PLAN_HEADINGS:
        if h not in secs:
            out.append(f"parent-plan-heading: plan.md has no `## {h}` heading")
    return out


def frozen_block(text: str) -> str:
    return f"{FROZEN_HEADING}\n\n{text or '(none recorded)'}\n"


def child_frozen_sha(prd: str):
    """sha of the frozen section of a child prd (heading to EOF); None when the heading is absent."""
    lines = [l.rstrip() for l in prd.splitlines()]
    if FROZEN_HEADING not in lines:
        return None
    body = lines[lines.index(FROZEN_HEADING) + 1:]
    while body and not body[-1]:
        body.pop()
    while body and not body[0]:
        body.pop(0)
    return sha12("\n".join(body))


def shared_findings(parent: Path, h: dict, root: Path) -> list:
    out = []
    text = read_plan(parent)
    if text is not None:
        out += plan_findings(text)
    root_sha = h.get("shared_sha")
    if root_sha is not None and sha12(frozen_text(text or "")) != root_sha:
        out.append("shared-decisions-drift: parent plan.md shared sections no longer match shared_sha")
    for e in h.get("stages") or []:
        if not isinstance(e, dict) or not e.get("shared_sha"):
            continue
        prd = tasks_dir(root) / str(e.get("task")) / "prd.md"
        if prd.is_file() and child_frozen_sha(prd.read_text(encoding="utf-8")) != e["shared_sha"]:
            out.append(f"shared-decisions-child-drift {e.get('stage')}: frozen section of "
                       f"{e.get('task')}/prd.md differs from its shared_sha")
    return out


# --------------------------------------------------------------------------- validate

def _v2_findings(stages: list, scope, exempt=()) -> list:
    """Handoff v2 rules (C-22): session pairs, order, skip entries, perf shortfall, waiver. `exempt`: (stage, session)
    keys of a valid headless `not requested:` entry, which drop only the pair / perf-skip-drift findings."""
    out: list = []
    seen: set = set()
    finished_flags = []
    for i, e in enumerate(stages):
        if not isinstance(e, dict):
            continue
        w = f"stages[{i}]"
        sess = e.get("session")
        if sess not in SESSIONS:
            out.append(f"{w}: session must be one of {SESSIONS}")
        key = (e.get("stage"), sess)
        if key in seen:
            out.append(f"{w}: duplicate (stage, session) {key}")
        seen.add(key)
        skip = e.get("skip")
        if e.get("task") is None and not isinstance(skip, dict):
            out.append(f"{w}: task may be null only on an entry with a skip block")
        if e.get("status") == "skipped" and not (isinstance(skip, dict) and e.get("task") is None):
            out.append(f"{w}: skipped status only on a null-task entry with a skip block")
        if isinstance(skip, dict) and not (isinstance(skip.get("reason"), str) and isinstance(skip.get("flags"), dict)):
            out.append(f"{w}: skip needs reason and flags")
        finished_flags.append(e.get("status") in DONE + ("skipped",) or (
            isinstance(skip, dict) and e.get("status") == "pending" and any(
                isinstance(q, dict) and q.get("stage") == e.get("stage") and q.get("session") == "quality"
                and q.get("status") in DONE for q in stages)))
        perf = e.get("perf")
        if isinstance(perf, dict):
            if perf.get("met") is False and not any(
                    isinstance(x, str) and x.startswith("perf shortfall") for x in e.get("known_limits") or []):
                out.append(f"{w}: perf.met is false but known_limits has no 'perf shortfall' line")
            wv = perf.get("waiver")
            if wv is not None and not (isinstance(wv, dict) and all(
                    isinstance(wv.get(k), str) and wv.get(k) for k in ("by", "at", "user_quote"))):
                out.append(f"{w}: waiver needs non-empty by, at, user_quote")
            fu = perf.get("followup")
            if fu is not None:
                def bad(what):
                    out.append(f"{w}: perf.followup {what}")
                if not isinstance(fu, dict):
                    bad("must be an object")
                elif not (isinstance(fu.get("rounds"), list) and fu["rounds"]):
                    bad("needs a non-empty rounds list")
                else:
                    for ph in PERF_PHASE_ROUNDS:
                        cap = _phase_cap(ph, _ext_of(fu))
                        n = sum(1 for r in fu["rounds"] if isinstance(r, dict) and _phase(r.get("metric")) == ph)
                        if n > cap:
                            bad(f"has {n} {ph} rounds, over the cap {cap}")
                    mseen = {}  # metric -> optimize of its latest round (a `none` round may be followed by a repeat)
                    exts = fu.get("extensions", [])
                    if not isinstance(exts, list) or not all(
                            isinstance(x, dict) and isinstance(x.get("from_round"), int)
                            and 0 < x["from_round"] <= len(fu["rounds"]) and isinstance(x.get("at"), str)
                            and isinstance(x.get("user_quote"), str) and x["user_quote"].strip() for x in exts):
                        bad("extensions must be objects with from_round (1..rounds), at and a non-empty user_quote")
                        exts = []
                    ext_starts = {x.get("from_round") for x in exts if isinstance(x, dict)}
                    for i, fr in enumerate(fu["rounds"]):
                        last = i == len(fu["rounds"]) - 1
                        if i in ext_starts:
                            mseen = {}  # a user extension re-opens the loop: every point may be offered again
                        if not isinstance(fr, dict):
                            bad(f"round {i + 1} must be an object")
                            continue

                        def rbad(what, i=i):
                            bad(f"round {i + 1} {what}")
                        opt = fr.get("optimize")
                        mid = fr.get("metric")
                        if opt not in OPTIMIZE:
                            rbad(f"optimize must be one of {OPTIMIZE}")
                        if not (isinstance(mid, str) and mid):
                            rbad("needs a non-empty metric")
                        elif mid in mseen and mseen[mid] != "none" and fr.get("met") is not False:
                            rbad(f"repeats metric {mid}")  # a missed stage may revisit a point (perf loop cap)
                        if isinstance(mid, str):
                            mseen[mid] = opt
                        tbl = fr.get("table")
                        if opt in ("declined", "waived", "next"):
                            if not isinstance(fr.get("profiled"), bool) or (
                                    fr["profiled"] is not (isinstance(tbl, str) and bool(tbl))):
                                rbad("needs a bool profiled that matches whether a table is recorded")
                        elif fr.get("profiled") is not True or not (isinstance(tbl, str) and tbl):
                            rbad("needs profiled true and a non-empty table")
                        if opt in ("declined", "waived") and not last and not any(
                                isinstance(x, int) and x > i for x in ext_starts):
                            rbad("a declined or waived answer must be the last round")
                        has_dec = opt in ("run", "next") and isinstance(fr.get("decision"), str) and fr["decision"].strip()
                        if opt != "none" and not has_dec and not (
                                isinstance(fr.get("user_quote"), str) and fr["user_quote"].strip()):
                            rbad("needs a non-empty user_quote (or a decision d-id for run / next)")
                        if opt == "none" and not (isinstance(fr.get("reason"), str) and fr["reason"].strip()):
                            rbad("needs a non-empty reason for optimize none")
                        if not isinstance(fr.get("met"), bool):
                            rbad("met must be a bool")
                        if not isinstance(fr.get("at"), str):
                            rbad("at must be a string")
                        run = fr.get("run")
                        if (opt == "run") != isinstance(run, dict):
                            rbad("run must be an object exactly when optimize is run")
                        elif isinstance(run, dict):
                            if run.get("state") not in ("pending", "integrated", "not-integrated", "reverted"):
                                rbad("run.state invalid")
                            if run.get("state") == "pending" and not last:
                                rbad("run.state pending is allowed on the last round only")
                            if not isinstance(run.get("before"), list):
                                rbad("run.before must be a list")
                            if not last and not isinstance(run.get("after"), list):
                                rbad("run.after must be a list on a run round that is not the last")
                            if run.get("state") in ("integrated", "reverted") and not (
                                    isinstance(run.get("commit"), str) and run["commit"]):
                                rbad("run.commit must be a non-empty string")
    for i in range(1, len(finished_flags)):
        if finished_flags[i] and not all(finished_flags[:i]):
            out.append(f"stages[{i}]: out-of-order: finished entry after an unfinished one")
            break
    if scope is not None:
        import capabilities
        rows = scope.get("capabilities") or []
        by_key = {(e.get("stage"), e.get("session")): e for e in stages if isinstance(e, dict)}
        for s in roadmap_of(scope):
            sid = s.get("id")
            verdict = capabilities.stage_perf_session(s, rows)[0]
            q, p = by_key.get((sid, "quality")), by_key.get((sid, "perf"))
            if (q is None or p is None) and (sid, "quality") not in exempt and (sid, "perf") not in exempt:
                out.append(f"stage {sid}: needs a quality and a perf entry (pair incomplete)")
            if (p is not None and isinstance(p.get("skip"), dict) and verdict == "required"
                    and (sid, "perf") not in exempt):
                out.append(f"perf-skip-drift {sid}: skip entry but stage_perf_session is required")
    return out


def handoff_findings(h, scope=None) -> list:
    out: list = []
    if not isinstance(h, dict):
        return ["handoff is not an object"]
    if h.get("schema") not in HANDOFF_SCHEMAS:
        out.append(f"schema must be one of {HANDOFF_SCHEMAS}")
    v2 = h.get("schema") == HANDOFF_SCHEMA
    if not isinstance(h.get("epic"), str) or not h.get("epic"):
        out.append("epic must be a non-empty string")
    rc = h.get("roadmap_confirmed")
    if rc is not None and not (isinstance(rc, dict) and isinstance(rc.get("at"), str)
                               and isinstance(rc.get("by"), str)):
        out.append("roadmap_confirmed needs string at and by")
    stages = h.get("stages")
    if not isinstance(stages, list):
        return out + ["stages must be a list"]
    seen = set()
    for i, e in enumerate(stages):
        w = f"stages[{i}]"
        if not isinstance(e, dict):
            out.append(f"{w}: not an object")
            continue
        for k in ENTRY_KEYS:
            if k not in e:
                out.append(f"{w}: missing {k}")
        sid = e.get("stage")
        if not isinstance(sid, str) or not STAGE_ID_RE.match(sid):
            out.append(f"{w}: bad stage id {sid!r}")
        if sid in seen and not v2:
            out.append(f"{w}: duplicate stage {sid}")
        seen.add(sid)
        if not v2 and "session" in e:
            out.append(f"{w}: session key not allowed in a v1 handoff")
        if "status" in e and e["status"] not in STATUSES:
            out.append(f"{w}: status {e['status']!r} not in {STATUSES}")
        if "task" in e and not isinstance(e["task"], str) and not (v2 and e["task"] is None):
            out.append(f"{w}: task must be a string")
        for k in ("commit", "finished"):
            if k in e and e[k] is not None and not isinstance(e[k], str):
                out.append(f"{w}: {k} must be string or null")
        rows = e.get("capability_rows_changed", [])
        if not isinstance(rows, list) or not all(
                isinstance(r, dict) and {"id", "from", "to"} <= set(r) for r in rows):
            out.append(f"{w}: capability_rows_changed needs a list of {{id, from, to}}")
        kl = e.get("known_limits", [])
        if not isinstance(kl, list) or not all(isinstance(x, str) for x in kl):
            out.append(f"{w}: known_limits must be a list of strings")
        inh = e.get("inherits", {})
        if not (isinstance(inh, dict) and {"testset", "smoke_cases"} <= set(inh)
                and isinstance(inh["smoke_cases"], list)):
            out.append(f"{w}: inherits needs testset, smoke_cases[]")
        sr = e.get("smoke_rerun", {})
        if not (isinstance(sr, dict) and sr.get("result") in ("pass", "fail", "skipped")
                and isinstance(sr.get("cases"), list)):
            out.append(f"{w}: smoke_rerun needs result pass|fail|skipped and cases[]")
    if v2:
        out += _v2_findings(stages, scope)
    return out


def stage_row_findings(parent: Path, h: dict, root: Path) -> list:
    """stage-row-drift (E-9): a child scope.json that disagrees with the sealed parent rows."""
    sp = parent / "scope" / "scope.json"
    if not sp.is_file():
        return []
    scope = read_json(sp)
    prows = {c.get("id"): c for c in scope.get("capabilities") or [] if isinstance(c, dict)}
    stages = {s.get("id"): s for s in roadmap_of(scope)}
    out = []
    for e in h.get("stages") or []:
        if not isinstance(e, dict) or e.get("stage") not in stages:
            continue
        if e.get("task") is None:
            continue
        cs = tasks_dir(root) / str(e.get("task")) / "scope" / "scope.json"
        if not cs.is_file():
            continue
        try:
            child = read_json(cs)
        except ValueError:
            continue
        sid = e["stage"]
        want = list(stages[sid].get("capabilities") or [])
        if e.get("session") == "perf":
            extra = [c.get("id") for c in child.get("capabilities") or []
                     if isinstance(c, dict) and c.get("id") not in want]
            if extra:
                out.append(f"stage-row-drift {sid}: perf child holds capabilities {extra} not in the stage")
            continue
        if "capabilities" in child:
            crows = {c.get("id"): c.get("state") for c in child.get("capabilities") or []
                     if isinstance(c, dict)}
            if set(crows) != set(want):
                out.append(f"stage-row-drift {sid}: child capabilities {sorted(crows)} differ from "
                           f"stage capabilities {sorted(want)}")
            for cid, st in crows.items():
                if cid in prows and prows[cid].get("state") != st:
                    out.append(f"stage-row-drift {sid}: {cid} state {st!r} differs from parent row "
                               f"{prows[cid].get('state')!r}")
        if "components" in child:
            comps = [c for c in child.get("components") or [] if isinstance(c, dict)]
            if stages[sid].get("path"):
                nmod = len(scope.get("feature_modules") or [])
                if len(comps) != nmod:
                    out.append(f"stage-row-drift {sid}: {len(comps)} components for {nmod} feature modules")
            elif len(comps) != len(want):
                out.append(f"stage-row-drift {sid}: {len(comps)} components for {len(want)} stage capabilities")
            for c in comps:
                if c.get("decision") != "include":
                    out.append(f"stage-row-drift {sid}: component {c.get('id')} is {c.get('decision')!r}, not include")
    return out


EPIC_PLAN_NAME = "epic-plan.json"
EPIC_SESSIONS_NAME = "epic-sessions.json"
EPIC_TESTS_NAME = "epic-tests.json"


def _roadmap_entries(h: dict, scope):
    """[(stage, session, caps)] over the non-skip handoff entries; None without a handoff."""
    if not isinstance(h, dict):
        return None
    stages = {s.get("id"): s for s in roadmap_of(scope)} if isinstance(scope, dict) else {}
    return [(e.get("stage"), e.get("session") or "quality",
             list((stages.get(e.get("stage")) or {}).get("capabilities") or [])) for e in _prompt_entries(h)]


def _scope_roadmap_entries(scope):
    """[(stage, session, stage caps)] over the non-skipped `capabilities.roadmap_sessions(scope)` entries."""
    import capabilities
    stages = {s.get("id"): s for s in roadmap_of(scope)}
    return [(e.get("stage"), e.get("session") or "quality",
             list((stages.get(e.get("stage")) or {}).get("capabilities") or []))
            for e in capabilities.roadmap_sessions(scope) if e.get("skip_reason") is None]


def epic_plan_findings(parent: Path, h: dict, root: Path, scope) -> list:
    """validate_plan findings + stage-tests-drift; no-op without `<parent>/epic-plan.json`."""
    pp = parent / EPIC_PLAN_NAME
    if not pp.is_file():
        return []
    if h.get("schema") == HANDOFF_SCHEMA_V1:
        return ["plan-schema: epic-plan.json needs a v2 handoff"]
    import epic_tests
    plan = epic_tests.load_plan(pp)
    out = epic_tests.validate_plan(plan, _roadmap_entries(h, scope), None, True,
                                   _scope_task_type(scope or {}, parent), scope)
    nsess = len(plan.get("sessions") or []) if isinstance(plan.get("sessions"), list) else 0
    for k, e in enumerate(_prompt_entries(h), 1):
        tp = tasks_dir(root) / str(e.get("task")) / "task.json"
        if not tp.is_file() or k > nsess:
            continue
        try:
            have = (read_json(tp).get("meta") or {}).get("epic_tests")
            if not isinstance(have, dict):
                continue
            want = epic_tests.entry_meta(plan, k, have.get("plan_file"), have.get("tests_file"))
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            continue
        if "bound" not in have:
            want.pop("bound", None)  # a child frozen before `bound` existed validates as before
        if have != want:
            out.append(f"stage-tests-drift {e.get('stage')}/{e.get('session')}: {e.get('task')} meta.epic_tests "
                       f"differs from epic-plan.json entry {k}")
    return out


def cmd_validate(args) -> int:
    root = repo_root()
    parent = resolve_task(args.parent, root)
    hp = handoff_path(parent)
    if not hp.is_file():
        print(f"epic validate: {hp} not found", file=sys.stderr)
        return 1
    try:
        h = read_json(hp)
        scope = load_scope(parent) if (parent / "scope" / "scope.json").is_file() else None
        found = handoff_findings(h, scope)
        if isinstance(h, dict):
            found += shared_findings(parent, h, root)
            found += stage_row_findings(parent, h, root)
            found += epic_plan_findings(parent, h, root, scope)
    except ValueError as e:
        found = [f"not valid JSON: {e}"]
    for f in found:
        print(f"epic validate: {f}", file=sys.stderr)
    if not found:
        print("epic validate: ok")
    return 1 if found else 0


def _try_root():
    try:
        return repo_root()
    except SystemExit:
        return None


def _plan_context(arg: str, root):
    """(plan file, parent dir or None, scope or None, task_type) of a `validate-plan` argument (file or parent)."""
    p = Path(arg)
    if not p.exists() and root is not None:
        p = resolve_task(arg, root)
    pf = p / EPIC_PLAN_NAME if p.is_dir() else p
    parent = p if p.is_dir() else None
    if parent is None and pf.is_file():
        try:
            pr = read_json(pf).get("parent")
        except (ValueError, AttributeError):
            pr = None
        if isinstance(pr, str) and root is not None and (root / pr).is_dir():
            parent = root / pr
        elif (pf.parent / "handoff.json").is_file():
            parent = pf.parent
    scope = None
    if parent is not None and (parent / "scope" / "scope.json").is_file():
        try:
            scope = read_json(parent / "scope" / "scope.json")
        except ValueError:
            scope = None
    return pf, parent, scope


def _graph_lint_lines(parent):
    """(lines, has_error) of `feature_graph.lint` for `<parent>/feature-graph.json`; None when no graph exists."""
    if parent is None or not (parent / "feature-graph.json").is_file():
        return None
    import feature_graph  # lazy: the no-graph path imports nothing new
    try:
        findings = feature_graph.lint(parent / "feature-graph.json")
    except SystemExit as e:  # feature_graph.load dies on unreadable JSON
        return [f"fg-load: {e}"], True
    return ([f"{rule}: {fid}: {msg}" if level == "error" else f"{rule}: {fid}: {msg} (warning)"
             for level, rule, fid, msg in findings],
            any(f[0] == "error" for f in findings))


def cmd_validate_plan(args) -> int:
    import epic_tests
    root = _try_root()
    pf, parent, scope = _plan_context(args.plan, root)
    if not pf.is_file():
        g = _graph_lint_lines(parent)
        if g is not None:  # graph present, epic plan missing: lint the graph only
            for line in g[0]:
                print(line)
            if not g[1]:
                print("epic validate-plan: feature graph ok (no epic plan)")
            return 1 if g[1] else 0
        print(f"epic validate-plan: {pf} not found", file=sys.stderr)
        return 1
    try:
        plan = epic_tests.load_plan(pf)
    except ValueError as e:
        print(f"plan-schema: not valid JSON: {e}")
        return 1
    tt = None
    if parent is not None:
        tt = _scope_task_type(scope or {}, parent)
    if tt is None:
        tt = plan.get("task_type")
    h = None
    if parent is not None and handoff_path(parent).is_file():
        try:
            h = read_json(handoff_path(parent))
        except ValueError:
            h = None
    entries = _roadmap_entries(h, scope) if isinstance(h, dict) and h.get("stages") else None
    full = False
    if entries is None and isinstance(scope, dict) and roadmap_of(scope):
        entries = _scope_roadmap_entries(scope)
        full = True
    found = epic_tests.validate_plan(plan, entries, args.max_sessions, enriched=not args.enrich,
                                     task_type=tt, scope=scope, full_roadmap=full)
    for f in found:
        print(f)
    g = _graph_lint_lines(parent)
    if g is not None:
        for line in g[0]:
            print(line)
    if found or (g is not None and g[1]):
        return 1
    if args.enrich:
        if parent is not None and root is not None:
            parent_rel = rel(root, parent)
        else:
            parent_rel = plan.get("parent") or pf.parent.as_posix()
        write_json(pf, epic_tests.enrich(plan, parent_rel, tt, scope))
        print(f"epic validate-plan: enriched {pf}")
    else:
        print("epic validate-plan: ok")
    return 0


def _test_scope_text(m: dict) -> str:
    deferred = ", ".join(f"{d.get('item')}->{d.get('to')}" for d in m.get("defer") or []) or "none"
    return (f"Test scope: tiers={','.join(m.get('tiers') or []) or 'none'}; "
            f"run={','.join(m.get('run') or []) or 'none'}; deferred={deferred}")


def _test_scope_prd(m: dict, parent_name: str) -> list:
    lines = ["", "## Test scope", "", f"- tiers: {', '.join(m.get('tiers') or []) or 'none'}",
             f"- run: {', '.join(m.get('run') or []) or 'none'}"]
    if m.get("defer"):
        lines.append("- deferred:")
        lines += [f"  - {d.get('item')} -> {d.get('to')} (light: {d.get('light') or 'none'})" for d in m["defer"]]
    else:
        lines.append("- deferred: none")
    if m.get("final"):
        lines.append(f"- final stage: run `python ./.laiath/scripts/epic.py tests {parent_name} --final --write` "
                     "before the result gate")
    return lines


def cmd_attach(args) -> int:
    import epic_tests
    root = repo_root()
    task = resolve_task(args.task, root)
    tp = task / "task.json"
    if not tp.is_file():
        print(f"epic attach: {tp} not found", file=sys.stderr)
        return 1
    try:
        plan = epic_tests.load_plan(args.plan)
        n = len(plan.get("sessions") or [])
        if not 1 <= args.k <= n:
            print(f"epic attach: --k {args.k} is not an entry of the plan (1..{n})", file=sys.stderr)
            return 1
        found = [x for x in epic_tests.validate_plan(plan, None, None, True) if x.startswith("bound-deferred")]
        for x in found:
            print(f"epic attach: {x}", file=sys.stderr)
        if found:
            return 1
        pr = plan.get("parent")
        parent = root / pr if isinstance(pr, str) and pr and (root / pr).is_dir() else None
        tests_file = rel(root, (parent or task) / EPIC_TESTS_NAME)
        meta = epic_tests.entry_meta(plan, args.k, plan_file=args.plan, tests_file=tests_file)
    except (OSError, ValueError, TypeError, AttributeError) as e:
        print(f"epic attach: {e}", file=sys.stderr)
        return 1
    td = read_json(tp)
    td.setdefault("meta", {})["epic_tests"] = meta
    write_json(tp, td)
    if parent is not None:
        sp = parent / EPIC_SESSIONS_NAME
        sessions = read_json(sp) if sp.is_file() else {}
        sessions[str(args.k)] = rel(root, task)
        write_json(sp, sessions)
    print(f"epic attach: {rel(root, task)} <- entry {args.k} of {args.plan}")
    return 0


def _git_head(root) -> str:
    try:
        cp = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=60)
        return cp.stdout.strip() if cp.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _holder_arg(root, d) -> str:
    """The task path handed to validation_status.py: repo-relative when under the repo root."""
    try:
        return Path(d).resolve().relative_to(Path(root).resolve()).as_posix()
    except (ValueError, OSError):
        return str(d)


def _vs_call(root, *argv) -> int:
    cp = subprocess.run([sys.executable, str(SCRIPTS_DIR / "validation_status.py"), *argv], cwd=root)
    return cp.returncode


def _final_check(root, plan: dict, holders: dict, head) -> tuple:
    """`tests --final` (plan.md §5): build every holder, run the selected cases one by one (never `--stale`), rebuild,
    re-select. Returns (tests state, remaining selection {k: [case]}, k set whose build failed)."""
    import epic_tests
    failed = set()
    for k, d in sorted(holders.items()):
        if _vs_call(root, "build", _holder_arg(root, d)) != 0:
            failed.add(k)
    statuses = {k: epic_tests.read_status(d) for k, d in holders.items()}
    sel = epic_tests.final_selection(plan, holders, statuses, head=head or None)
    ran = set()
    for k, cases in sorted(sel.items()):
        if k in failed:
            continue
        for c in cases:
            _vs_call(root, "run", _holder_arg(root, holders[k]), c)
            ran.add(k)
    for k in sorted(ran):
        if _vs_call(root, "build", _holder_arg(root, holders[k])) != 0:
            failed.add(k)
    statuses = {k: epic_tests.read_status(d) for k, d in holders.items()}
    sel = epic_tests.final_selection(plan, holders, statuses, head=head or None)
    state = epic_tests.tests_state(plan, holders, head or None)
    if failed:
        state["accepted"] = False
        for s in state["stages"]:
            if s["k"] in failed:
                s["status"] = "fail"
        for m in state["mandatory"]:
            if m.get("placed") in failed:
                m["state"] = "fail"
    return state, sel, failed


def _tests_refusal(state: dict, sel: dict, failed: set) -> str:
    bad = [m["item"] for m in state["mandatory"] if m["state"] == "fail"]
    bad += [f"stage-{k}-build" for k in sorted(failed)]
    left = [f"k{k}:{','.join(cs)}" for k, cs in sorted(sel.items())]
    return (f"epic tests: not accepted: failed={','.join(bad) or 'none'}; unrun={','.join(state['unrun']) or 'none'}; "
            f"selected={' '.join(left) or 'none'}")


def _write_final(root, plan: dict, holders: dict, tests_file: Path, final_k) -> tuple:
    """Run `_final_check`, write `tests_file`, then rebuild the final child so its gate_clear sees the file."""
    head = _git_head(root)
    state, sel, failed = _final_check(root, plan, holders, head)
    write_json(tests_file, state)
    if final_k in holders:
        _vs_call(root, "build", _holder_arg(root, holders[final_k]))
    return state, sel, failed


def cmd_tests(args) -> int:
    import epic_tests
    root = _try_root()
    if args.plan:
        pf, parent = Path(args.plan), None
        if args.parent and root is not None:
            parent = resolve_task(args.parent, root)
    else:
        if not args.parent or root is None:
            print("epic tests: give <parent> or --plan", file=sys.stderr)
            return 1
        parent = resolve_task(args.parent, root)
        pf = parent / EPIC_PLAN_NAME
    if not pf.is_file():
        print(f"epic tests: {pf} not found (no epic plan: nothing to check)")
        return 0
    try:
        plan = epic_tests.load_plan(pf)
    except ValueError as e:
        print(f"epic tests: {pf}: {e}", file=sys.stderr)
        return 1
    holders = epic_tests.holders_of(parent if args.sessions is None else None, args.sessions)
    if args.write:
        if args.out:
            out = Path(args.out)
        elif parent is not None:
            out = parent / EPIC_TESTS_NAME
        else:
            print("epic tests: --write without a parent needs --out", file=sys.stderr)
            return 1
    base = root if root is not None else Path.cwd()
    if args.final:
        if args.write:
            state, sel, failed = _write_final(base, plan, holders, out, len(plan.get("sessions") or []))
        else:
            state, sel, failed = _final_check(base, plan, holders, _git_head(base))
    else:
        state, sel, failed = epic_tests.tests_state(plan, holders, _git_head(base) or None), {}, set()
        if args.write:
            write_json(out, state)
    if args.json:
        print(json.dumps(state, indent=2))
    elif args.final and not state["accepted"]:
        print(_tests_refusal(state, sel, failed), file=sys.stderr)
    else:
        print(f"epic tests: accepted={state['accepted']} unrun={','.join(state['unrun']) or 'none'}")
    return 0 if (not args.final or state["accepted"]) else 1


# --------------------------------------------------------------------------- confirm / create

def cmd_confirm(args) -> int:
    root = repo_root()
    parent = resolve_task(args.parent, root)
    scope = load_scope(parent)
    if not roadmap_of(scope):
        print("epic confirm: scope.json has no roadmap", file=sys.stderr)
        return 1
    hp = handoff_path(parent)
    h = read_json(hp) if hp.is_file() else {"schema": HANDOFF_SCHEMA, "epic": parent.name, "stages": []}
    h["roadmap_confirmed"] = {"at": now(), "by": args.by}
    if getattr(args, "mode", None):
        h["roadmap_confirmed"]["mode"] = args.mode  # stored only when given (chosen_mode falls back to default_mode)
    if h.get("stages"):
        h["roadmap_confirmed"]["after_stages"] = True  # a re-confirmation made with stages present: `create --supersede` may use it
    write_json(hp, h)
    print(f"epic confirm: roadmap confirmed by {args.by}")
    return 0


def _developer() -> str:
    try:
        from common.paths import get_developer
        return get_developer(repo_root()) or "epic"
    except Exception:
        return "epic"


PERF_POINTER = "platform-derived.json"
# Perf optimization loop early exit (user decision 2026-12-03): at most PERF_MAX_ROUNDS rounds, or stop after
# PERF_PLATEAU_ROUNDS consecutive rounds without an end-to-end gain on the round's point (a gain is a measured
# value at least PERF_MIN_GAIN above the round's `before`; a `next` round is a round without a gain).
# User decision 2026-12-03: the outer loop runs at most 5 prefill rounds and 5 decode rounds (a round is one perf
# point; the kernel_optimizer attempt budget inside a round is separate), and every perf point is measured at the
# 4k and 8k perf-sweep cases (ctx 4096 / 8192).
PERF_PHASE_ROUNDS = {"prefill": 5, "decode": 5}
PERF_MAX_ROUNDS = sum(PERF_PHASE_ROUNDS.values())
PERF_SWEEP_CTXS = (4096, 8192)
PERF_PLATEAU_ROUNDS = 3


def _phase(mid) -> str:
    """`prefill` or `decode` for a perf metric id (`prefill`, `decode`, `decode-4k`, ...)."""
    return "prefill" if str(mid).startswith("prefill") else "decode"


def _ext_of(fu) -> dict:
    """User extensions of a finished loop (`perf-followup --extend`): n = how many, start = the round index the
    latest one re-opened the loop at (points visited / plateau are judged from there)."""
    ex = [x for x in (fu.get("extensions") or []) if isinstance(x, dict)] if isinstance(fu, dict) else []
    return {"n": len(ex), "start": int(ex[-1].get("from_round") or 0) if ex else 0}


def _phase_cap(ph: str, ext: dict | None = None) -> int:
    """Rounds allowed for a phase: the base cap plus one per user extension."""
    return PERF_PHASE_ROUNDS[ph] + (ext or {}).get("n", 0)


def _phase_full(rounds: list, ph: str, ext: dict | None = None) -> bool:
    return sum(1 for r in rounds if _phase(r.get("metric")) == ph) >= _phase_cap(ph, ext)
PERF_MIN_GAIN = 0.005
# WP-HARNESS-STAB-2 T2 (HG-016): a round side is trusted only as the median of >= PERF_TRUST_MIN_RUNS eligible PASS
# records at one commit, none flagged heatsoak / invalid / low-n. Tunable default (source: HG-016 proposal, N>=3
# interleaved runs); override with env LAIATH_PERF_TRUST_MIN_RUNS (integer >= 1; read at call time).
PERF_TRUST_MIN_RUNS = 3
# Round keep rule (user, d-t155), judged in _round_close on the medians of the runs in the round window:
# the round's point >= KEEP_GAIN x last kept keeps, [KEEP_GAIN_DOUBT, KEEP_GAIN) is a doubt, below fails; every
# other point >= KEEP_OTHER x last kept and x S0 keeps, [KEEP_FLOOR, KEEP_OTHER) is a doubt, below fails; a point
# at its target before must stay at it. Run 1: a fail drops, a doubt reruns; from run 2 the median must keep,
# else rerun up to KEEP_MAX_RUNS runs (1 + 2 reruns, odd so the median is one run), then drop.
KEEP_GAIN, KEEP_GAIN_DOUBT = 1.12, 1.00
KEEP_OTHER, KEEP_FLOOR = 0.95, 0.88
KEEP_MAX_RUNS = 3
# One place for the reasons a round is inconclusive (used by _round_gain, _round_close and the ROUND-INCONCLUSIVE
# print); STAB-3c adds `wall` here.
_TRUST_REASONS = ("single-run", "heatsoak", "invalid", "low-n", "overlap", "wall")
SUMMARY_NAME = "analysis-summary.md"
SUMMARY_SCHEMA = "laiath.analysis-summary/v1"
SUMMARY_MAX_BYTES = 12288
CONTEXT_MAX_BYTES = 2048
SUMMARY_FENCE_RE = re.compile(r"```[^\n]*analysis-summary[^\n]*\n(.*?)```", re.S)


def derived_decode_min(stage_dir):
    """decode_min_tok_s from the stage task's platform-derived.json (top-level value, else the lowest
    points[] value); None while the file is absent or has none."""
    try:
        d = read_json(Path(stage_dir) / PERF_POINTER)
        if isinstance(d.get("decode_min_tok_s"), (int, float)):
            return d["decode_min_tok_s"]
        vals = [p["decode_min_tok_s"] for p in d.get("points") or []
                if isinstance(p, dict) and isinstance(p.get("decode_min_tok_s"), (int, float))]
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    return min(vals) if vals else None


def _arch_of(scope: dict):
    subj = subject_of(scope)
    return subj.get("id") if subj.get("kind") == "model" and isinstance(subj.get("id"), str) and subj.get("id") else None


def acceptance_entries(scope: dict, cap_ids: list, task_type, parts=None, prior_caps=None, later_caps=None) -> list:
    import acceptance_catalog
    import epic_tests
    return acceptance_catalog.select(epic_tests._LONG_TYPE.get(task_type, task_type), cap_ids,
                                     scope.get("platforms") or [], scope.get("user_tests"),
                                     parts=parts, arch=_arch_of(scope), prior_caps=prior_caps, later_caps=later_caps)


def _entry_rows(e: dict, cap_ids: list, task_type, prior_caps, later_caps):
    """Row ids of an entry with a `rows` selector under the epic rule; None for an entry without one."""
    if not e.get("rows"):
        return None
    import acceptance_catalog
    import epic_tests
    tt = epic_tests._LONG_TYPE.get(task_type, task_type)
    return [r.get("id") for r in acceptance_catalog.pool_rows(e, cap_ids, tt, prior_caps=prior_caps,
                                                              later_caps=later_caps)]


def _unenabled_line(scope: dict, task_type, cap_ids: list, label: str) -> list:
    """R8: one `not enabled by ...` line for entries/rows no given capability enables; [] when none."""
    import acceptance_catalog
    import epic_tests
    miss = acceptance_catalog.unenabled_rows(epic_tests._LONG_TYPE.get(task_type, task_type), cap_ids,
                                             scope.get("platforms") or [], scope.get("user_tests"),
                                             arch=_arch_of(scope))
    if not miss:
        return []
    return [f"- not enabled by {label}: " + "; ".join(f"{eid} ({', '.join(rows)})" if rows else eid
                                                       for eid, rows in miss)]


def _scope_task_type(scope: dict, parent: Path):
    if scope.get("task_type"):
        return scope["task_type"]
    try:
        import task_types
        return task_types.task_type(parent)
    except Exception:
        return None


def acceptance_line(e: dict, decode_min, rows=None) -> str:
    line = f"- {e.get('id')} ({e.get('kind')}, {e.get('pool')}): {e.get('rule', '')}"
    if e.get("kind") == "perf" and e.get("basis") == "ratio":
        line += "; ratio pass rule (> 1), not a roofline metric"
    elif e.get("kind") == "perf":
        import roofline_basis
        val = PERF_POINTER if decode_min is None else f"{decode_min:g}"
        line += (f"; decode at least {roofline_basis.AR_PCT}% (AR) / {roofline_basis.SPEC_PCT}% (speculative) of roofline "
                 f"(tier-penalized) minus {roofline_basis.BATCH_STEP_PCT} per extra batch (at most "
                 f"{roofline_basis.BATCH_MAX_DROP}), prefill at least {roofline_basis.PREFILL_PCT}% of the roofline "
                 f"scaled to the measured prefill clock and penalized by the prefill chunk; decode_min_tok_s: {val}")
    if rows:
        line += "; rows: " + ", ".join(rows)
    return line


QUALITY_KINDS = ("quality", "e2e", "feature")


def _ar_dropped(stage: dict, scope) -> bool:
    """True for the spec_solo stage of a scope whose `paths_dropped` names `ar` (C7)."""
    return stage.get("path") == "spec_solo" and any(
        isinstance(d, dict) and d.get("path") == "ar" for d in (scope or {}).get("paths_dropped") or [])


def _session_entries(entries: list, session: str, perf_skipped: bool = False, ar_dropped: bool = False) -> list:
    """Acceptance entries of one session. Quality: the quality kinds, plus the `basis: ratio` perf entries when the
    stage's perf session is skipped (still passes: 2, not waivable) and, when `ar` is dropped, the `parts: [ar]`
    catalog entries (`fe-path-ar`: feature-ON AR vs the reference engine / HF). Perf: the perf kind."""
    if session != "quality":
        return [e for e in entries if e.get("kind") == "perf"]
    out = [e for e in entries if e.get("kind") in QUALITY_KINDS
           or (perf_skipped and e.get("kind") == "perf" and e.get("basis") == "ratio")]
    if ar_dropped:
        import acceptance_catalog
        have = {e.get("id") for e in out}
        out += [e for e in acceptance_catalog.load_catalog()
                if (e.get("applies_to") or {}).get("parts") == ["ar"] and e.get("kind") in QUALITY_KINDS
                and "feature-enable" in ((e.get("applies_to") or {}).get("types") or [])
                and e.get("id") not in have]
    return out


def _path_section(stage: dict, scope) -> list:
    """C4 `## Path` section lines of a path stage (empty list for a stage without `path`)."""
    import capabilities
    path = stage.get("path")
    if not path:
        return []
    parts = list(stage.get("path_parts") or [])
    mods = list((scope or {}).get("feature_modules") or [])
    tot = capabilities.score_totals(stage.get("score"))
    lines = ["## Path", "",
             f"- path: {path} ({capabilities.PATH_TITLES.get(path, path)}) parts: {', '.join(parts)}",
             f"- modules (all land in this stage, never split by module): {', '.join(mods)}"]
    if _ar_dropped(stage, scope):
        why = " ".join(str(d.get("reason") or "") for d in (scope or {}).get("paths_dropped") or []
                       if isinstance(d, dict) and d.get("path") == "ar").strip()
        lines.append(f"- AR path dropped ({why}): the AR guarantee is the `fe-path-ar` checkpoint, feature-ON greedy AR "
                     "output compared with the reference engine or HF output (not the same build)")
    lines += [f"- checkpoints: docs/architecture/feature-enable-paths.md#{p}" for p in parts]
    lines += ["", "| row | engine | kernel | subtotal |", "|---|---|---|---|"]
    by_row = {r.get("row"): r for r in (stage.get("score") or {}).get("rows") or [] if isinstance(r, dict)}
    for name in capabilities.SCORE_ROWS:
        r = by_row.get(name, {})
        lines.append(f"| {name} | {r.get('engine', 0)} | {r.get('kernel', 0)} | {tot['rows'][name]} |")
    lines += [f"| subtotal | {tot['engine']} | {tot['kernel']} | {tot['total']} |", "",
              f"- score total: {tot['total']}", ""]
    return lines


def _session_prd(stage: dict, caps: list, parent: Path, scope, stage_dir, session: str, other: str,
                 tests_meta=None, path_mode: bool = False) -> str:
    """v2 stage prd of one session. `other` = perf child name / skip reason (quality), quality child name (perf)."""
    import roofline_basis
    rows = {c.get("id"): c for c in caps if isinstance(c, dict)}
    sid = stage["id"]
    ids = list(stage.get("capabilities") or [])
    lines = [f"# {sid} {session}: {stage.get('title', '')}", "",
             (f"Path mode: {parent.name} (handoff: `.laiath/tasks/{parent.name}/{PATH_HANDOFF}`)" if path_mode
              else f"Epic: {parent.name} (handoff: `.laiath/tasks/{parent.name}/handoff.json`)"), "",
             f"Depends on: {', '.join(stage.get('depends_on') or []) or 'none'}", ""]
    tt = _scope_task_type(scope, parent) if scope is not None else None
    pc = prior_caps_of(scope, sid) if scope is not None else None
    lc = later_caps_of(scope, sid) if scope is not None else None
    entries = (acceptance_entries(scope, ids, tt, stage.get("path_parts") or None, prior_caps=pc, later_caps=lc)
               if scope is not None else [])
    import capabilities
    entries = _session_entries(entries, session,
                               capabilities.stage_perf_session(stage, (scope or {}).get("capabilities") or [])[0] == "skipped",
                               _ar_dropped(stage, scope))
    if session == "quality":
        lines += [f"Session: quality ({other})", ""]
        shown = ids
    else:
        import capabilities
        flags = capabilities.stage_perf_session(stage, (scope or {}).get("capabilities") or [])[1]
        shown = [c for c in ids if flags.get(c) == "required"]
        lines += [f"Session: perf (after {other})", ""]
    lines += _path_section(stage, scope)
    lines += ["## Capabilities", ""]
    for cid in shown:
        r = rows.get(cid, {})
        lines.append(f"- {cid}: {r.get('state', '?')} - {r.get('evidence', '')}")
    if session == "quality":
        if stage.get("path"):
            enable = (f"- Enable in this stage: feature {subject_of(scope or {}).get('id')} on path "
                      f"{stage['path']} (parts: {', '.join(stage.get('path_parts') or [])})")
        else:
            enable = (f"- Enable in this stage: {', '.join(ids) or 'none'} (directions: "
                      f"{', '.join(stage_directions(stage)) or 'none'})")
        lines += ["", "## Enable", "", enable, "", "## Acceptance (quality)", ""]
        lines += [acceptance_line(e, None, _entry_rows(e, ids, tt, pc, lc)) for e in entries]
        road = roadmap_of(scope) if scope is not None else []
        if road and road[-1].get("id") == sid:
            lines += _unenabled_line(scope, tt, _stage_caps(road), "any stage")
        lines += ["", "## Exit criteria", ""] + [f"- {c}" for c in stage.get("exit_criteria") or []]
    else:
        dm = derived_decode_min(stage_dir) if stage_dir is not None else None
        lines += ["", "## Quality handoff", "",
                  f"- Handoff entry {sid}/quality in the epic handoff; this session's base commit is its exit commit.",
                  "- No base-commit run: this session runs no `validation_status.py run --at-base`; its perf baseline "
                  "is the first perf measurement before the first optimization round (round 1 `before`).",
                  "", "## Acceptance (perf)", ""]
        lines += [acceptance_line(e, dm, _entry_rows(e, ids, tt, pc, lc)) for e in entries]
        lines += [f"- A miss under the target (decode {roofline_basis.AR_PCT}% AR / {roofline_basis.SPEC_PCT}% speculative "
                  f"of the tier-penalized roofline, -{roofline_basis.BATCH_STEP_PCT} per extra batch; prefill "
                  f"{roofline_basis.PREFILL_PCT}% of the clock-scaled, chunk-penalized roofline) closes the stage with the shortfall "
                  f"recorded once the user's offer answer is recorded; the user may waive it (`epic.py waive`).",
                  "- The measured value is the recorded `PERF_RATIO roofline.<id>` line of this session's perf case "
                  "(prefill: normalized to the platform profile clock with the `PERF_CLOCK` factor measured in the "
                  "prefill windows of the same run, every run and the acceptance run included; no valid clock for any "
                  "reason -> `PERF_CLOCK_WARN`, assumed factor 0.75, still graded; never reuse an earlier run's clock).",
                  "- The prefill roofline is the per-chunk model (`roofline_basis.py` v3: GEMM + causal attention with "
                  "the prefix + glue at its fused floor by M + lm_head once, chunk penalty; dense models keep 20% of "
                  "the MoE chunk loss). Prefill target: 60% of that clock- and chunk-penalized per-chunk roofline.",
                  f"- Loop end: at most {PERF_PHASE_ROUNDS['prefill']} prefill and {PERF_PHASE_ROUNDS['decode']} decode rounds, or {PERF_PLATEAU_ROUNDS} consecutive rounds without "
                  "an end-to-end gain; perf points are the 4k and 8k sweep cases; on a miss a point may be offered again.",
                  "- Exit report: when the loop ends, `epic.py perf-followup <this task>` (and `stage-exit`) prints "
                  "`EXIT-REPORT` lines: per point the % of roofline, the measured value, the roofline value with "
                  "penalty and the target %, then how to continue, and a warning for every point already at its "
                  "target (further rounds bring small gains). Relay them to the user verbatim. Give the penalty "
                  "formula (tier / chunk / clock, `roofline_basis.py` header) only when the user asks. On the "
                  "user's request to continue: `epic.py perf-followup <this task> --extend --quote \"<their words>\"` "
                  "(one more round per phase each time).",
                  "", "## Perf optimization offer", "",
                  "- One perf point (metric) per round, never the whole sweep at once. On every perf session, met or "
                  "missed, after the perf sweep and the check gate: run "
                  "`python ./.laiath/scripts/epic.py perf-followup <this task>`; it names the round and the "
                  "PROFILE-TARGET point. Dispatch `profiling` for that point only (HOTSPOT-TABLE line), decide its "
                  "OFFER with `/laiath:auto-decide` (option pipeline for T1+, record with `decide.py record`), "
                  "then record the answer with `epic.py perf-followup <this task> "
                  "--optimize run|next|declined|waived|none` (handoff `perf.followup`): `run` optimizes the point, "
                  "a `(next)` answer moves on without optimizing it, `declined`/`waived` end the loop. A missed "
                  "target: `stage-exit` refuses until the loop is finished; a `waive` answer records the waiver.",
                  "- A `run` answer: kernel-perf-optimization in this session through the AGENTS.md hand-off duty "
                  "(`Workflow()` is launched by main in a perf session once the `run` answer is recorded; the perf-session goal is the standing request), `kernel-design-impl` diff review and R2R >= 2x, "
                  "commit, `epic.py perf-followup <this task> --run-result integrated --commit <sha>` (or "
                  "`not-integrated` on a clean `laiath/` tree), the Build+ULT stage, `validation_status.py run "
                  "<this task> --stale` (this task's cases only: perf points, driver smoke, guards; the quality child is not re-run), then the next "
                  "round on the updated tree: `epic.py perf-followup <this task>` names the next point. A regression "
                  "against the round's `before` is decided per round (`--run-result reverted` or "
                  "`--accept-regression --decision <d-id> --why-class <noise|off-path|trade-off> --why-evidence \"<plain sentence> [src: <d-id|path>]\"`).",
                  "- After the last optimization: the result gate of this task on the optimization commit, then "
                  "`stage-exit`. A perf session runs no quality workload: correctness of each round is held by the "
                  "kernel-design-impl review, R2R >= 2x, the full-domain check and the perf points' reply coherence "
                  "check; a FAIL goes to `debug`."]
    if tests_meta:
        lines += _test_scope_prd(tests_meta, parent.name)
    lines += ["", "On exit run `python ./.laiath/scripts/epic.py stage-exit <this task> --commit <sha>`.", ""]
    return "\n".join(lines)


def stage_prd(stage: dict, caps: list, parent: Path, scope=None, stage_dir=None, session=None, other="",
              tests_meta=None) -> str:
    if session in SESSIONS:
        return _session_prd(stage, caps, parent, scope, stage_dir, session, other, tests_meta)
    rows = {c.get("id"): c for c in caps if isinstance(c, dict)}
    lines = [f"# {stage['id']}: {stage.get('title', '')}", "",
             f"Epic: {parent.name} (handoff: `.laiath/tasks/{parent.name}/handoff.json`)", "",
             f"Depends on: {', '.join(stage.get('depends_on') or []) or 'none'}", "",
             "## Capabilities", ""]
    for cid in stage.get("capabilities") or []:
        r = rows.get(cid, {})
        lines.append(f"- {cid}: {r.get('state', '?')} - {r.get('evidence', '')}")
    lines += ["", "## Exit criteria", ""]
    lines += [f"- {c}" for c in stage.get("exit_criteria") or []]
    if scope is not None:
        ids = list(stage.get("capabilities") or [])
        lines += ["", "## Enable", "",
                  f"- Enable in this stage: {', '.join(ids) or 'none'} (directions: "
                  f"{', '.join(stage_directions(stage)) or 'none'})"]
        tt = _scope_task_type(scope, parent)
        pc, lc = prior_caps_of(scope, stage["id"]), later_caps_of(scope, stage["id"])
        entries = acceptance_entries(scope, ids, tt, prior_caps=pc, later_caps=lc)
        dm = derived_decode_min(stage_dir) if stage_dir is not None else None
        lines += ["", "## Acceptance", ""] + [acceptance_line(e, dm, _entry_rows(e, ids, tt, pc, lc)) for e in entries]
        road = roadmap_of(scope)
        if road and road[-1].get("id") == stage["id"]:
            lines += _unenabled_line(scope, tt, _stage_caps(road), "any stage")
    lines += ["", "On exit run `python ./.laiath/scripts/epic.py stage-exit <this task> --commit <sha>`.", ""]
    return "\n".join(lines)


# --------------------------------------------------------------------------- analysis summary (C-17)

def stage_directions(stage: dict) -> list:
    import capabilities
    g = capabilities.load_graph()
    out: list = []
    for cid in stage.get("capabilities") or []:
        d = capabilities.direction_of(cid, g)
        if d and d not in out:
            out.append(d)
    return out


def summary_data(scope: dict, parent: Path) -> dict:
    stages = []
    dirs: list = []
    import capabilities
    has_path = False
    for s in roadmap_of(scope):
        sd = stage_directions(s)
        dirs += [d for d in sd if d not in dirs]
        st = {"id": s.get("id"), "title": s.get("title", ""), "depends_on": list(s.get("depends_on") or []),
              "capabilities": list(s.get("capabilities") or []), "directions": sd,
              "exit_criteria": list(s.get("exit_criteria") or [])}
        if s.get("path"):
            has_path = True
            st["path"] = s["path"]
            st["path_parts"] = list(s.get("path_parts") or [])
            st["score_total"] = capabilities.score_totals(s.get("score"))["total"]
        stages.append(st)
    d = {"schema": SUMMARY_SCHEMA, "subject": subject_of(scope), "task_type": _scope_task_type(scope, parent),
         "directions": dirs, "stages": stages, "platforms": list(scope.get("platforms") or [])}
    if has_path or "paths_dropped" in scope:
        d["paths_dropped"] = list(scope.get("paths_dropped") or [])
    return d


def stage_row(st: dict) -> str:
    row = (f"- {st['id']}: {st['title']} | depends: {', '.join(st['depends_on']) or 'none'} | "
           f"capabilities: {', '.join(st['capabilities']) or 'none'} | directions: "
           f"{', '.join(st['directions']) or 'none'} | exit: {'; '.join(st['exit_criteria']) or 'none'}")
    if st.get("path"):
        row += f" | path: {st['path']} ({', '.join(st.get('path_parts') or [])}) | score: {st.get('score_total', 0)}"
    return row


def summary_text(scope: dict, parent: Path) -> str:
    d = summary_data(scope, parent)
    subj = d["subject"]
    cap_ids = [c for s in d["stages"] for c in s["capabilities"]]
    all_parts = [p for s in d["stages"] for p in s.get("path_parts") or []]
    acc = acceptance_entries(scope, cap_ids, d["task_type"], list(dict.fromkeys(all_parts)) or None)
    research = [f"- {f.get('id')} {f.get('repo')} {f.get('path_line')}: {f.get('what')} "
                f"(borrowable: {f.get('borrowable')})" for f in scope.get("reference_findings") or []
                if isinstance(f, dict)] or ["- (none: scope.json has no reference_findings)"]
    plats = [f"- {p.get('id')} os={p.get('os')} kind={p.get('kind')}" for p in d["platforms"] if isinstance(p, dict)]

    def build(res):
        parts = ["# Analysis summary", "", "## Subject", "", f"- {subj.get('kind')}: {subj.get('id')}",
                 f"- task_type: {d['task_type'] or 'untyped'}", "", "## Platforms", ""]
        parts += (plats or ["- (none declared)"]) + ["", "## Directions", ""]
        parts += [f"- {x}" for x in d["directions"]] or ["- (none)"]
        parts += ["", "## Stages", ""] + [stage_row(s) for s in d["stages"]]
        parts += ["", "## Acceptance", ""] + [acceptance_line(e, None) for e in acc]
        parts += ["", "## Research", ""] + res
        parts += ["", "```json analysis-summary", json.dumps(d, indent=1, ensure_ascii=False), "```", ""]
        return "\n".join(parts)
    text = build(research)
    while len(text.encode("utf-8")) > SUMMARY_MAX_BYTES and len(research) > 1:
        research = research[:-1]
        text = build(research)
    return text


def cmd_summary(args) -> int:
    root = repo_root()
    parent = resolve_task(args.parent, root)
    text = summary_text(load_scope(parent), parent)
    if len(text.encode("utf-8")) > SUMMARY_MAX_BYTES:
        print(f"epic summary: over {SUMMARY_MAX_BYTES} bytes", file=sys.stderr)
        return 1
    p = parent / SUMMARY_NAME
    if args.check:
        cur = p.read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n") if p.is_file() else None
        if cur != text:
            print(f"epic summary: {SUMMARY_NAME} " + ("missing" if cur is None else "drifted from scope.json"),
                  file=sys.stderr)
            return 1
        print("epic summary: drift=0")
        return 0
    p.write_text(text, encoding="utf-8", newline="\n")
    print(f"epic summary: wrote {SUMMARY_NAME} ({len(text.encode('utf-8'))} bytes)")
    return 0


def summary_context(parent: Path, sid: str, scope: dict) -> str:
    """This stage's summary row plus all stage titles (<= 2 KB); from the doc's json block, else scope."""
    data = None
    try:
        m = SUMMARY_FENCE_RE.search((parent / SUMMARY_NAME).read_text(encoding="utf-8"))
        data = json.loads(m.group(1)) if m else None
    except (OSError, ValueError):
        data = None
    if data is None:
        data = summary_data(scope, parent)
    stages = [s for s in data.get("stages") or [] if isinstance(s, dict)]
    row = next((stage_row(s) for s in stages if s.get("id") == sid), "(no row)")
    titles = [f"- {s.get('id')}: {s.get('title', '')}" for s in stages]
    out = "\n".join(["Analysis summary (this stage's row):", row, "", "Stages:"] + titles)
    return out if len(out.encode("utf-8")) <= CONTEXT_MAX_BYTES else out.encode("utf-8")[:CONTEXT_MAX_BYTES].decode("utf-8", "ignore")


def cmd_refresh_shared(args) -> int:
    root = repo_root()
    parent = resolve_task(args.parent, root)
    hp = handoff_path(parent)
    h = read_json(hp) if hp.is_file() else None
    if not h or not h.get("stages"):
        print("epic create --refresh-shared: no stages created yet", file=sys.stderr)
        return 1
    plan = read_plan(parent)
    if plan is not None:
        found = plan_findings(plan)
        for f in found:
            print(f"epic create: {f}", file=sys.stderr)
        if found:
            return 1
    text = frozen_text(plan or "")
    if not text:
        print("epic create --refresh-shared: no shared sections in parent plan.md; writing (none recorded)",
              file=sys.stderr)
    new_prds = []
    for e in h["stages"]:
        if e.get("status") in DONE or e.get("task") is None:
            continue
        pp = tasks_dir(root) / e["task"] / "prd.md"
        old = pp.read_text(encoding="utf-8") if pp.is_file() else ""
        i = old.find("\n" + FROZEN_HEADING + "\n")
        if i >= 0:
            keep = old[:i + 1]
        elif old.startswith(FROZEN_HEADING + "\n"):
            keep = ""
        else:
            keep = old + ("" if not old or old.endswith("\n\n") else "\n" if old.endswith("\n") else "\n\n")
        new_prds.append((e, pp, keep + frozen_block(text)))
    for e, pp, prd in new_prds:
        pp.write_text(prd, encoding="utf-8")
        if text:
            e["shared_sha"] = sha12(text)
        else:
            e.pop("shared_sha", None)
        print(f"epic create: refreshed shared decisions of {e['stage']}")
    if text:
        h["shared_sha"] = sha12(text)
    else:
        h.pop("shared_sha", None)
    write_json(hp, h)
    return 0


def parent_base_commit(parent: Path, root: Path):
    """Single writer of the parent base (E-11): existing meta.base_commit, else HEAD at create (written back)."""
    pt = parent / "task.json"
    try:
        ptd = read_json(pt)
    except (OSError, ValueError):
        ptd = None
    cur = ((ptd or {}).get("meta") or {}).get("base_commit")
    if isinstance(cur, str) and cur:
        return cur
    sha = ""
    try:
        cp = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True)
        sha = cp.stdout.strip() if cp.returncode == 0 else ""
    except OSError:
        pass
    if not sha or ptd is None:
        print("epic create: git rev-parse HEAD failed; no meta.base_commit written", file=sys.stderr)
        return None
    if not isinstance(ptd.get("meta"), dict):
        ptd["meta"] = {}
    ptd["meta"]["base_commit"] = sha
    write_json(pt, ptd)
    return sha


def _handoff_entry(sid, session, task, skip=None, shared_sha=None) -> dict:
    """One handoff entry (epic create and path-start); `shared_sha` only when truthy."""
    e = {"stage": sid, "session": session, "task": task, "status": "pending", "commit": None,
         "finished": None, "capability_rows_changed": [], "known_limits": [],
         "inherits": {"testset": None, "smoke_cases": []},
         "smoke_rerun": {"result": "skipped", "cases": []}}
    if skip is not None:
        e["skip"] = skip
    if shared_sha:
        e["shared_sha"] = shared_sha
    return e


def cmd_create(args) -> int:
    root = repo_root()
    parent = resolve_task(args.parent, root)
    if args.refresh_shared:
        return cmd_refresh_shared(args)
    import task_types
    if task_types.headless():
        print("epic create: headless runs use `epic.py merge <task>` (one combined session, no stage children)",
              file=sys.stderr)
        return 2
    if (parent / PATH_HANDOFF).exists():
        print(f"epic create: {PATH_HANDOFF} exists (path mode, one task carries every path session); "
              "no stage children are created", file=sys.stderr)
        return 1
    scope = load_scope(parent)
    stages = roadmap_of(scope)
    hp = handoff_path(parent)
    h = read_json(hp) if hp.is_file() else None
    if not h or "roadmap_confirmed" not in h:
        print("epic create: roadmap not confirmed; run `epic.py confirm <parent> --by user` first",
              file=sys.stderr)
        return 1
    if (h.get("roadmap_confirmed") or {}).get("mode") == "scope":
        print("epic create: the roadmap was confirmed with mode scope (no stage children); re-confirm with "
              f"`epic.py confirm {rel(root, parent)} --by user --mode epic` to create stages",
              file=sys.stderr)
        return 1
    superseded = []
    if h.get("stages"):
        if not getattr(args, "supersede", False):
            print("epic create: stages already created; after a scope or target change run "
                  f"`epic.py confirm {rel(root, parent)} --by user` then `epic.py create {rel(root, parent)} --supersede`",
                  file=sys.stderr)
            return 1
        if not (h.get("roadmap_confirmed") or {}).get("after_stages"):
            print("epic create --supersede: the roadmap was not re-confirmed after the stages were created; run "
                  f"`epic.py confirm {rel(root, parent)} --by user` first", file=sys.stderr)
            return 1
    if not stages:
        print("epic create: scope.json has no roadmap", file=sys.stderr)
        return 1
    sp = parent / SUMMARY_NAME
    if sp.is_file() and summary_text(scope, parent) != sp.read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n"):
        print(f"epic create: {SUMMARY_NAME} drifted from scope.json; run `epic.py summary {rel(root, parent)}` first "
              "(then review the stage rows)", file=sys.stderr)
        return 1
    if h.get("stages"):
        now_at = now()
        superseded = [dict(e, status="superseded", superseded_at=now_at) for e in h["stages"]]
    plan = read_plan(parent)
    if plan is not None:
        found = plan_findings(plan)
        for f in found:
            print(f"epic create: {f}", file=sys.stderr)
        if found:
            return 1
    text = frozen_text(plan or "")
    if not text:
        print("epic create: no plan.md shared sections in the parent; child prds get (none recorded)",
              file=sys.stderr)
    base = re.sub(r"^\d\d-\d\d-", "", parent.name)
    base_commit = parent_base_commit(parent, root)
    entries = []
    import capabilities
    caps_rows = scope.get("capabilities") or []
    eplan = None
    plan_rel = tests_rel = None
    kseq = [0]
    sessions_map = {}
    if (parent / EPIC_PLAN_NAME).is_file():
        import epic_tests
        eplan = epic_tests.load_plan(parent / EPIC_PLAN_NAME)
        plan_rel, tests_rel = rel(root, parent / EPIC_PLAN_NAME), rel(root, parent / EPIC_TESTS_NAME)
        want = []
        for s in stages:
            want.append((s["id"], "quality", list(s.get("capabilities") or [])))
            if capabilities.stage_perf_session(s, caps_rows)[0] == "required":
                want.append((s["id"], "perf", list(s.get("capabilities") or [])))
        found = epic_tests.validate_plan(eplan, want, None, True, _scope_task_type(scope, parent), scope)
        for f in found:
            print(f"epic create: {f}", file=sys.stderr)
        if found:
            return 1

    def make_child(s, session):
        sid = s["id"]
        cp = subprocess.run(
            [sys.executable, str(SCRIPTS_DIR / "task.py"), "create", f"{sid} {session}: {s.get('title', sid)}",
             "--slug", f"{base}-{sid.lower()}-{session}", "--assignee", args.assignee or _developer(),
             "--parent", rel(root, parent)],
            cwd=root, capture_output=True, text=True)
        if cp.returncode != 0 or not cp.stdout.strip():
            print(f"epic create: task.py create failed for {sid} {session}: {cp.stderr.strip()}", file=sys.stderr)
            return None
        return root / cp.stdout.strip().splitlines()[-1].strip()

    def finish_child(s, session, child, other):
        td = read_json(child / "task.json")
        td.setdefault("meta", {})["stage_id"] = s["id"]
        td["meta"]["session"] = session
        if base_commit and session == "quality" and not entries:
            td["meta"]["base_commit"] = base_commit
        tmeta = None
        if eplan is not None:
            kseq[0] += 1
            tmeta = epic_tests.entry_meta(eplan, kseq[0], plan_file=plan_rel, tests_file=tests_rel)
            td["meta"]["epic_tests"] = tmeta
            sessions_map[str(kseq[0])] = rel(root, child)
        write_json(child / "task.json", td)
        (child / "prd.md").write_text(
            stage_prd(s, caps_rows, parent, scope, child, session, other, tmeta) + "\n" + frozen_block(text),
            encoding="utf-8")

    def entry(sid, session, task, skip=None):
        return _handoff_entry(sid, session, task, skip, sha12(text) if text else None)

    for s in stages:
        sid = s["id"]
        verdict, flags = capabilities.stage_perf_session(s, caps_rows)
        qchild = make_child(s, "quality")
        if qchild is None:
            return 1
        pchild = None
        if verdict == "required":
            pchild = make_child(s, "perf")
            if pchild is None:
                return 1
        reason = ", ".join(f"{c}={f}" for c, f in flags.items())
        finish_child(s, "quality", qchild, f"perf child {pchild.name}" if pchild else f"perf skipped ({reason})")
        entries.append(entry(sid, "quality", qchild.name))
        if pchild is not None:
            finish_child(s, "perf", pchild, qchild.name)
            entries.append(entry(sid, "perf", pchild.name))
        else:
            entries.append(entry(sid, "perf", None, {"reason": reason, "flags": flags}))
    if text:
        h["shared_sha"] = sha12(text)
    h["schema"] = HANDOFF_SCHEMA
    if superseded:  # append-only: the old stage entries move, status superseded, never deleted
        h["superseded_stages"] = list(h.get("superseded_stages") or []) + superseded
        h["roadmap_confirmed"]["after_stages"] = False
    h["stages"] = entries
    write_json(hp, h)
    if eplan is not None:
        write_json(parent / EPIC_SESSIONS_NAME, sessions_map)
    for e in entries:
        if e["task"] is None:
            print(f"epic create: {e['stage']} perf: skipped ({e['skip']['reason']})")
        else:
            print(f"epic create: {e['stage']} {e['session']} -> .laiath/tasks/{e['task']}")
    n = _write_prompts(parent, h, stages)
    print(f"epic create: wrote session-prompts.md ({n} sessions)")
    return 0


# --------------------------------------------------------------------------- headless merge (combined session)

MERGE_SCHEMA = "laiath.session-merge/v1"
MERGE_RECORD = "session-merge.json"
MERGE_PRD = "merged-prd.md"


def _merge_parent(task: Path) -> Path:
    """The epic parent: a stage child (task.json `parent` + `meta.stage_id`) resolves to its parent."""
    try:
        td = read_json(task / "task.json")
    except (OSError, ValueError):
        return task
    if isinstance(td, dict) and td.get("parent") and (td.get("meta") or {}).get("stage_id"):
        return task.parent / td["parent"]
    return task


def _merge_selection(sessions: list, rmap: list, roadmap: list) -> dict:
    """{(stage, session): (why, reason)} for the requested sessions plus closure: a selected perf session selects
    its stage's quality session; a selected session selects the quality session of every transitive depends_on
    stage. Closure never selects a perf session."""
    deps = {s.get("id"): list(s.get("depends_on") or []) for s in roadmap}
    live = {(s["stage"], s["session"]) for s in sessions}
    asked = [(e.get("stage"), e.get("session")) for e in rmap
             if isinstance(e, dict) and e.get("requested") is True and (e.get("stage"), e.get("session")) in live]
    why = {k: ("request", None) for k in asked}
    seen: set = set()

    def need(stage, by):
        if stage in seen:
            return
        seen.add(stage)
        key = (stage, "quality")
        if key in live and key not in why:
            why[key] = ("dependency", f"needed by {by}")
        for d in deps.get(stage, []):
            need(d, by)

    for stage, session in asked:
        need(stage, f"{stage}/{session}")
    return why


def _merge_record(parent: Path, scope: dict, h, selection: dict, sessions: list) -> dict:
    by_req = {(e.get("stage"), e.get("session")): e for e in scope.get("request_map") or [] if isinstance(e, dict)}
    out = []
    for i, s in enumerate(sessions):
        key = (s["stage"], s["session"])
        why, reason = selection.get(key, (None, None))
        e = by_req.get(key) or {}
        quote = e.get("quote") if why == "request" else None
        if why is None and not s.get("skip_reason"):
            reason = e.get("reason")
        out.append({"i": i, "stage": s["stage"], "session": s["session"], "title": s.get("title") or "",
                    "capabilities": list(s.get("capabilities") or []), "selected": why is not None,
                    "why": why, "quote": quote, "reason": reason, "skip_reason": s.get("skip_reason")})
    return {"schema": MERGE_SCHEMA, "task": parent.name, "at": now(), "by": "headless",
            "epic_created": bool(isinstance(h, dict) and h.get("stages")), "sessions": out,
            "selected": [f"{r['stage']}/{r['session']}" for r in out if r["selected"]]}


def _cell(text) -> str:
    return " ".join(str(text or "").split()).replace("|", "\\|")


def _row_why(r: dict) -> str:
    if r["why"] == "request":
        return f'in request: "{_cell(r["quote"])}"'
    if r["why"] == "dependency":
        return _cell(r["reason"])
    if r.get("skip_reason"):
        return f"perf skipped ({_cell(r['skip_reason'])})"
    return f"not in request: {_cell(r['reason'])}"


def _merged_prd(parent: Path, scope: dict, rec: dict) -> str:
    """Plan input of the combined session, rendered from the record (never read back by a script)."""
    stages = {s.get("id"): s for s in roadmap_of(scope)}
    cap_rows = {c.get("id"): c for c in scope.get("capabilities") or [] if isinstance(c, dict)}
    task_type = _scope_task_type(scope, parent)
    rows = rec["sessions"]
    lines = [f"# Combined session (headless): {rec['task']}", "",
             f"Record: `.laiath/tasks/{rec['task']}/{MERGE_RECORD}` ({len(rec['selected'])} of {len(rows)} sessions "
             "are done in this session; no stage children are started).", "",
             "| session | selected | why / reason |", "|---|---|---|"]
    lines += [f"| {r['stage']}/{r['session']} | {'yes' if r['selected'] else 'no'} | {_row_why(r)} |" for r in rows]
    lines.append("")
    sel_ids = {r["stage"] for r in rows if r["selected"]}
    for r in (r for r in rows if r["selected"]):
        st = stages.get(r["stage"], {})
        ids = list(st.get("capabilities") or [])
        pc, lc = prior_caps_of(scope, r["stage"], only=sel_ids), later_caps_of(scope, r["stage"])
        entries = acceptance_entries(scope, ids, task_type, st.get("path_parts") or None, prior_caps=pc, later_caps=lc)
        import capabilities
        perf_skipped = capabilities.stage_perf_session(st, scope.get("capabilities") or [])[0] == "skipped"
        entries = _session_entries(entries, r["session"], perf_skipped, _ar_dropped(st, scope))
        lines += [f"## {r['stage']} {r['session']}: {r['title']}", "", "### Capabilities", ""]
        for cid in r["capabilities"]:
            c = cap_rows.get(cid, {})
            lines.append(f"- {cid}: {c.get('state', '?')} - {c.get('evidence', '')}")
        if r["session"] == "quality":
            enable = (f"- Enable in this stage: {', '.join(ids) or 'none'} (directions: "
                      f"{', '.join(stage_directions(st)) or 'none'})")
            lines += ["", "### Enable", "", enable]
            lines += [("#### Path" if x == "## Path" else x) for x in _path_section(st, scope)]
            lines += ["", "### Acceptance (quality)", ""]
            lines += [acceptance_line(e, None, _entry_rows(e, ids, task_type, pc, lc)) for e in entries]
        else:
            lines += ["", "### Acceptance (perf)", ""]
            lines += [acceptance_line(e, None, _entry_rows(e, ids, task_type, pc, lc)) for e in entries]
        lines.append("")
    miss = _unenabled_line(scope, task_type, _stage_caps([stages[s] for s in stages if s in sel_ids]),
                           "any selected stage")
    lines += miss + [""] if miss else []
    lines += ["## Not done in this run", ""]
    rest = [r for r in rows if not r["selected"]]
    lines += [f"- {r['stage']}/{r['session']}: {_row_why(r)}" for r in rest] or ["- none"]
    return "\n".join(lines) + "\n"


def cmd_merge(args) -> int:
    """Headless: select the requested sessions plus closure, write the record and its prd in the epic parent,
    switch the current task to the parent. An already created epic is left untouched (R9)."""
    import task_types
    if not task_types.headless():
        print("epic merge: headless only; interactive runs use `epic.py confirm <parent> --by user` then "
              "`epic.py create <parent>`", file=sys.stderr)
        return 2
    root = repo_root()
    parent = _merge_parent(resolve_task(args.task, root))
    if (parent / PATH_HANDOFF).exists():
        print(f"epic merge: {PATH_HANDOFF} exists (path mode already started); merge is not used", file=sys.stderr)
        return 1
    if not (parent / "scope" / "scope.json").is_file():
        print(f"epic merge: {parent}/scope/scope.json not found", file=sys.stderr)
        return 1
    scope = read_json(parent / "scope" / "scope.json")
    import capabilities
    import scope_validate
    src = parent / "prd.md"
    if not src.exists() and (parent / "scope" / "request.md").exists():
        src = parent / "scope" / "request.md"
    src_lines = src.read_text(encoding="utf-8", errors="replace").splitlines() if src.is_file() else []
    found = scope_validate.request_map_findings(scope, src_lines)
    for rule, msg in found:
        print(f"epic merge: {rule} {msg}", file=sys.stderr)
    if "request_map" not in scope:
        print(f"epic merge: NEXT scope {parent.name}: add request_map (scope.md headless rule), revision +1, "
              "--seal; then epic.py merge again", file=sys.stderr)
    if found:
        return 1
    sessions = capabilities.roadmap_sessions(scope)
    selection = _merge_selection(sessions, scope["request_map"], roadmap_of(scope))
    hp = handoff_path(parent)
    h = read_json(hp) if hp.is_file() else None
    rec = _merge_record(parent, scope, h, selection, sessions)
    prd_text = _merged_prd(parent, scope, rec)
    (parent / MERGE_PRD).write_text(prd_text, encoding="utf-8")
    write_json(parent / MERGE_RECORD, rec)
    from common.paths import set_current_task
    if not set_current_task(rel(root, parent), root):
        print(f"epic merge: could not set the current task to {rel(root, parent)}", file=sys.stderr)
        return 1
    print(f"epic merge: current task -> {rel(root, parent)}")
    for r in rec["sessions"]:
        state = "selected" if r["selected"] else "not selected"
        print(f"epic merge: {r['stage']}/{r['session']} {state} ({_row_why(r)})")
    return 0


# --------------------------------------------------------------------------- path mode (one task, gated sessions)

PATH_HANDOFF = "path-handoff.json"
PATH_HANDOFF_SCHEMA = "laiath.path-handoff/v1"
PATH_PRD = "path-prd.md"
PATH_SELECTIONS = ("roadmap", "request_map")
NOT_REQUESTED = "not requested:"


def _is_finished(e: dict) -> bool:
    """Finished entry: completed / done, or skipped with a commit."""
    return e.get("status") in DONE or (e.get("status") == "skipped" and bool(e.get("commit")))


def _path_entries(scope: dict, task_name: str, selection=None) -> list:
    """Entries of every roadmap session (R3-SKIP): live ones carry the task, a perf session skipped by the graph rule or the
    stage's quote gets `skip: {reason, flags}`, and (headless, `selection` = {(stage, session): ...}) a session the
    request_map does not select gets `skip.reason = "not requested: <reason>"`. Every skip entry is `pending` with
    `task: null` (the `_mark_skip_run` calls finish them)."""
    import capabilities
    stages = {s.get("id"): s for s in roadmap_of(scope)}
    rows = scope.get("capabilities") or []
    by_req = {(e.get("stage"), e.get("session")): e for e in scope.get("request_map") or [] if isinstance(e, dict)}
    out = []
    for s in capabilities.roadmap_sessions(scope):
        sid, session = s["stage"], s["session"]
        if s.get("skip_reason"):
            flags = capabilities.stage_perf_session(stages[sid], rows)[1]
            e = _handoff_entry(sid, session, None, {"reason": s["skip_reason"], "flags": flags})
        elif selection is not None and (sid, session) not in selection:
            why = str((by_req.get((sid, session)) or {}).get("reason") or "not selected").strip()
            e = _handoff_entry(sid, session, None, {"reason": f"{NOT_REQUESTED} {why}", "flags": {}})
        else:
            e = _handoff_entry(sid, session, task_name)
        e["perf_dir"] = f"paths/{sid}" if session == "perf" else None
        out.append(e)
    return out


def _mark_skip_run(entries: list, start: int, commit: str) -> int:
    """Mark the run of pending skip entries beginning at `start` as skipped with `commit`; returns how many."""
    n = 0
    for e in entries[start:]:
        if not isinstance(e.get("skip"), dict) or e.get("status") != "pending":
            break
        e.update(status="skipped", commit=commit, finished=now())
        n += 1
    return n


def path_handoff_findings(h, scope=None) -> list:
    """Validator of `path-handoff.json`: top keys, then the entry rules of `_v2_findings`; a `not requested:` skip is valid
    only in a headless request_map file (R3-SKIP, RT-51) and then exempts its entry from the pair / drift findings."""
    if not isinstance(h, dict):
        return ["path-handoff is not an object"]
    out: list = []
    if h.get("schema") != PATH_HANDOFF_SCHEMA:
        out.append(f"schema must be {PATH_HANDOFF_SCHEMA}")
    if not isinstance(h.get("task"), str) or not h.get("task"):
        out.append("task must be a non-empty string")
    if not isinstance(h.get("created_at"), str) or not h.get("created_at"):
        out.append("created_at must be a non-empty string")
    rc = h.get("roadmap_confirmed")
    if rc is not None and not (isinstance(rc, dict) and isinstance(rc.get("at"), str) and isinstance(rc.get("by"), str)
                               and rc.get("mode", "epic") in ("epic", "scope")):
        out.append("roadmap_confirmed needs string at and by (and mode epic|scope when present) or null")
    if h.get("selection") not in PATH_SELECTIONS:
        out.append(f"selection must be one of {PATH_SELECTIONS}")
    stages = h.get("stages")
    if not isinstance(stages, list):
        return out + ["stages must be a list"]
    for i, e in enumerate(stages):
        if not isinstance(e, dict):
            out.append(f"stages[{i}]: not an object")
            continue
        for k in ENTRY_KEYS + ("perf_dir",):
            if k not in e:
                out.append(f"stages[{i}]: missing {k}")
        st = e.get("start")
        if st is not None and not (isinstance(st, dict) and isinstance(st.get("head"), str)
                                   and isinstance(st.get("at"), str)):
            out.append(f"stages[{i}]: start needs string head and at")
    selected = None
    if isinstance(scope, dict) and isinstance(scope.get("request_map"), list):
        import capabilities
        try:
            selected = _merge_selection(capabilities.roadmap_sessions(scope), scope["request_map"], roadmap_of(scope))
        except (TypeError, AttributeError, KeyError):
            selected = None
    exempt = set()
    for i, e in enumerate(stages):
        if not isinstance(e, dict):
            continue
        skip = e.get("skip")
        if not (isinstance(skip, dict) and str(skip.get("reason") or "").startswith(NOT_REQUESTED)):
            continue
        key = (e.get("stage"), e.get("session"))
        if h.get("selection") == "request_map" and rc is None and selected is not None and key not in selected:
            exempt.add(key)
        else:
            out.append(f"path-skip-provenance stages[{i}]: {key[0]}/{key[1]} is marked `{NOT_REQUESTED}` but the file is "
                       "not a headless request_map file, or the request_map selects this session")
    return out + _v2_findings(stages, scope, exempt)


def _path_prd(task: Path, scope: dict, entries: list) -> str:
    """`path-prd.md`: the `_session_prd` text of every live entry under `## <sid> <session>` (R-PRD)."""
    stages = {s.get("id"): s for s in roadmap_of(scope)}
    caps = scope.get("capabilities") or []
    lines = [f"# Path sessions: {task.name}", "",
             f"One task carries every path session (handoff: `.laiath/tasks/{task.name}/{PATH_HANDOFF}`); the cursor entry "
             "is the session in progress and the next one starts only after its gate (`epic.py stage-exit`).", ""]
    for e in entries:
        tag = f"{e['stage']}/{e['session']}"
        if isinstance(e.get("skip"), dict):
            lines.append(f"- {tag}: skipped ({e['skip'].get('reason')})")
    lines.append("")
    for i, e in enumerate(entries):
        if e.get("task") is None:
            continue
        sid, session = e["stage"], e["session"]
        st = stages[sid]
        if session == "quality":
            perf = next((x for x in entries if x["stage"] == sid and x["session"] == "perf"), None)
            other = (f"perf skipped ({perf['skip']['reason']})" if perf and isinstance(perf.get("skip"), dict)
                     else f"perf session {sid}/perf follows")
            sdir = task
        else:
            other, sdir = f"{sid} quality", task / (e.get("perf_dir") or f"paths/{sid}")
        body = _session_prd(st, caps, task, scope, sdir, session, other, None, True)
        lines += [f"## {sid} {session}", "", body.split("\n", 1)[1].lstrip("\n"), ""]
    return "\n".join(lines).rstrip("\n") + "\n"


def cmd_path_start(args) -> int:
    """Start path mode (one task, gated sessions) or, with --rebuild, rebuild the unfinished entries after a scope revision."""
    import task_types
    root = repo_root()
    parent = resolve_task(args.task, root)

    def refuse(msg: str) -> int:
        print(f"epic path-start: {msg}", file=sys.stderr)
        return 1
    scope = load_scope(parent)
    stages = roadmap_of(scope)
    if not any("path" in s for s in stages):
        return refuse("the scope roadmap has no path stage (path mode is for a feature-enable path roadmap)")
    hp = handoff_path(parent)
    h = read_json(hp) if hp.is_file() else None
    if isinstance(h, dict) and h.get("stages"):
        return refuse("handoff.json has stages (sub-sessions were created); path mode and epic mode do not mix")
    rc = h.get("roadmap_confirmed") if isinstance(h, dict) else None
    if isinstance(rc, dict) and rc.get("mode") == "epic":
        return refuse("the roadmap was confirmed with mode epic; run `epic.py create`, or re-confirm with `--mode scope`")
    if (parent / MERGE_RECORD).exists():
        return refuse(f"{MERGE_RECORD} exists (headless merge already ran)")
    pp = parent / PATH_HANDOFF
    old = read_json(pp) if pp.is_file() else None
    if old is not None and not args.rebuild:
        return refuse(f"{PATH_HANDOFF} exists; after a scope revision run `epic.py path-start {rel(root, parent)} --rebuild`")
    if old is None and args.rebuild:
        return refuse(f"--rebuild needs an existing {PATH_HANDOFF}")
    headless = task_types.headless()
    rc_ok = isinstance(rc, dict) and isinstance(rc.get("at"), str) and isinstance(rc.get("by"), str)
    if not headless:
        if not rc_ok:
            return refuse(f"roadmap not confirmed; run `epic.py confirm {rel(root, parent)} --by user` first")
        if old is not None and not rc["at"] > str(old.get("created_at") or ""):
            return refuse("--rebuild needs a roadmap re-confirmed after the file was written; run "
                          f"`epic.py confirm {rel(root, parent)} --by user` first")
    sp = parent / SUMMARY_NAME
    if sp.is_file() and summary_text(scope, parent) != sp.read_bytes().decode("utf-8", errors="replace").replace("\r\n", "\n"):
        return refuse(f"{SUMMARY_NAME} drifted from scope.json; run `epic.py summary {rel(root, parent)}` first "
                      "(then review the stage rows)")
    use_rmap = headless if old is None else old.get("selection") == "request_map"
    selection = None
    if use_rmap:
        import capabilities
        import scope_validate
        src = parent / "prd.md"
        if not src.exists() and (parent / "scope" / "request.md").exists():
            src = parent / "scope" / "request.md"
        src_lines = src.read_text(encoding="utf-8", errors="replace").splitlines() if src.is_file() else []
        found = scope_validate.request_map_findings(scope, src_lines)
        for rule, msg in found:
            print(f"epic path-start: {rule} {msg}", file=sys.stderr)
        if "request_map" not in scope:
            print(f"epic path-start: NEXT scope {parent.name}: add request_map (scope.md headless rule), revision +1, "
                  "--seal; then epic.py path-start again", file=sys.stderr)
        if found:
            return 1
        selection = _merge_selection(capabilities.roadmap_sessions(scope), scope["request_map"], stages)
    head = _git_head(root)
    if not head:
        return refuse("git rev-parse HEAD failed; the first session needs a start commit")
    entries = _path_entries(scope, parent.name, selection)
    k, commit, old_cur = 0, head, None
    if old is not None:
        olds = [e for e in old.get("stages") or [] if isinstance(e, dict)]
        fin = [e for e in olds if _is_finished(e)]
        keys = [(e["stage"], e["session"]) for e in entries]
        if olds[:len(fin)] != fin or [(e.get("stage"), e.get("session")) for e in fin] != keys[:len(fin)]:
            return refuse("finished sessions changed (a finished entry was removed, reordered or is no longer a "
                          "prefix of the roadmap sessions); the revision cannot be rebuilt")
        k = len(fin)
        entries[:k] = fin
        commit = fin[-1].get("commit") or head if fin else head
        old_cur = next((e for e in olds if not _is_finished(e) and not e.get("skip")), None)
    _mark_skip_run(entries, k, commit)
    j = next((i for i in range(k, len(entries)) if not _is_finished(entries[i]) and not entries[i].get("skip")), None)
    if j is not None:
        same = old_cur is not None and (old_cur.get("stage"), old_cur.get("session")) == (entries[j]["stage"],
                                                                                         entries[j]["session"])
        if same and old_cur.get("start") and old_cur.get("task") is not None:
            entries[j] = old_cur  # the cursor session keeps its start (and any progress it recorded)
        else:
            entries[j]["start"] = {"head": head, "at": now()}
            if old_cur is not None and not same:
                print(f"CURSOR-DROPPED {old_cur.get('stage')}/{old_cur.get('session')}")
    elif old_cur is not None:
        print(f"CURSOR-DROPPED {old_cur.get('stage')}/{old_cur.get('session')}")
    if old is None:
        rc_out = None if headless else {k2: rc[k2] for k2 in ("at", "by", "mode") if k2 in rc}
    elif headless or old.get("selection") == "request_map":
        rc_out = old.get("roadmap_confirmed")
    else:
        rc_out = {k2: rc[k2] for k2 in ("at", "by", "mode") if k2 in rc}
    new = {"schema": PATH_HANDOFF_SCHEMA, "task": parent.name, "created_at": now(), "roadmap_confirmed": rc_out,
           "selection": "request_map" if use_rmap else "roadmap", "stages": entries}
    found = path_handoff_findings(new, scope)
    for f in found:
        print(f"epic path-start: {f}", file=sys.stderr)
    if found:
        return 1
    write_json(pp, new)
    (parent / PATH_PRD).write_text(_path_prd(parent, scope, entries), encoding="utf-8")
    from common.paths import set_current_task
    if not set_current_task(rel(root, parent), root):
        print(f"epic path-start: could not set the current task to {rel(root, parent)}", file=sys.stderr)
        return 1
    print(f"epic path-start: {'rebuilt' if old is not None else 'wrote'} {PATH_HANDOFF} and {PATH_PRD} "
          f"({len(entries)} entries); current task -> {rel(root, parent)}")
    for e in entries:
        state = f"skipped ({e['skip']['reason']})" if isinstance(e.get("skip"), dict) else e["status"]
        print(f"epic path-start: {e['stage']}/{e['session']} {state}")
    print(f"PATH-NEXT {entries[j]['stage']}/{entries[j]['session']}" if j is not None else "PATH-DONE")
    return 0


def _session_ctx(task_arg: str, root: Path, cmd: str = "stage-exit"):
    """Resolve a task argument to its session context: an epic stage child first (the entry of its stage and session in
    the parent's handoff.json), else a path-mode task (the cursor entry of its path-handoff.json; `idx`/`entry` are None
    after PATH-DONE). Prints the refusal and returns None when neither applies."""
    from types import SimpleNamespace
    import task_types
    child = resolve_task(task_arg, root)
    try:
        td = read_json(child / "task.json")
    except (OSError, ValueError):
        td = {}
    td = td if isinstance(td, dict) else {}
    parent = tasks_dir(root) / (td.get("parent") or "")
    sid = (td.get("meta") or {}).get("stage_id")
    if td.get("parent") and sid and handoff_path(parent).is_file():
        h = load_handoff(parent)
        # only stage-exit read the parent scope.json and refused an absent stage; the other commands kept their own outcome
        scope = load_scope(parent) if cmd == "stage-exit" else None
        v2 = str(h.get("schema", "")).endswith("/v2")
        session = (td.get("meta") or {}).get("session") or "quality"
        if v2:
            idx = next((i for i, e in enumerate(h["stages"]) if e["stage"] == sid and e.get("session") == session), None)
        else:
            idx = next((i for i, e in enumerate(h["stages"]) if e["stage"] == sid), None)
        if idx is None and cmd == "stage-exit":
            print(f"epic {cmd}: stage {sid} not in handoff", file=sys.stderr)
            return None
        return SimpleNamespace(mode="epic", task=child, parent=parent, hp=handoff_path(parent), h=h, scope=scope,
                               roadmap=roadmap_of(scope) if scope else [], v2=v2, sid=sid, session=session, idx=idx,
                               entry=h["stages"][idx] if idx is not None else None, perf_dir=child)
    if (child / PATH_HANDOFF).is_file():
        h = read_json(child / PATH_HANDOFF)
        scope = load_scope(child)
        cur = task_types.path_cursor(child)
        sid, session = cur if cur else (None, None)
        idx = next((i for i, e in enumerate(h.get("stages") or [])
                    if cur and e.get("stage") == sid and e.get("session") == session), None)
        entry = h["stages"][idx] if idx is not None else None
        pdir = child / entry["perf_dir"] if entry and entry.get("perf_dir") else child
        return SimpleNamespace(mode="path", task=child, parent=child, hp=child / PATH_HANDOFF, h=h, scope=scope,
                               roadmap=roadmap_of(scope), v2=True, sid=sid, session=session, idx=idx, entry=entry,
                               perf_dir=pdir)
    print(f"epic {cmd}: task is not an epic stage child", file=sys.stderr)
    return None


# --------------------------------------------------------------------------- per-arch file

def subject_of(scope: dict) -> dict:
    s = scope.get("capabilities_subject")
    return s if isinstance(s, dict) else {"kind": "model", "id": None}


def arch_file(root: Path, model: str) -> Path:
    return root / "docs" / "models" / model / "capabilities.json"


def check_caps_file(data: dict) -> list:
    import capabilities
    import scope_validate
    return scope_validate.capability_findings(
        data.get("capabilities"), data.get("platforms"), data.get("roadmap") or [], None,
        capabilities.load_graph())


def cmd_seed_caps(args) -> int:
    root = repo_root()
    parent = resolve_task(args.parent, root)
    scope = load_scope(parent)
    subj = subject_of(scope)
    if subj.get("kind") == "feature":
        print("epic seed-caps: not supported for kind feature (no per-feature state file)")
        return 0
    model = args.model or subj.get("id")
    if not model:
        print("epic seed-caps: no model id (scope capabilities_subject.id or --model)", file=sys.stderr)
        return 1
    data = {"schema": CAPS_SCHEMA, "arch": args.arch or model, "model": model,
            "capabilities": scope.get("capabilities") or [],
            "platforms": scope.get("platforms") or [],
            "roadmap": roadmap_of(scope)}
    found = check_caps_file(data)
    for rule, msg in found:
        print(f"epic seed-caps: {rule}: {msg}", file=sys.stderr)
    if found:
        return 1
    p = arch_file(root, model)
    write_json(p, data)
    print(f"epic seed-caps: wrote {rel(root, p)}")
    return 0


# --------------------------------------------------------------------------- stage exit

FINISHED = DONE + ("skipped",)


def next_stage(h: dict, roadmap: list):
    if str(h.get("schema", "")).endswith("/v2"):
        # v2: the first unfinished entry (every earlier one is finished by construction); a pending
        # skip entry (task null) is finished by its quality child's exit: passed over once quality is finished,
        # else the quality entry is named
        for e in h["stages"]:
            if e["status"] in FINISHED:
                continue
            if e.get("task") is None:
                qs = [q for q in h["stages"] if q["stage"] == e["stage"] and q.get("task") is not None
                      and q.get("session", "quality") == "quality"]
                if qs and all(q["status"] in FINISHED for q in qs):
                    continue
                return next((q for q in h["stages"] if q["stage"] == e["stage"] and q.get("task") is not None
                             and q.get("session", "quality") == "quality"), None)
            return e
        return None
    done = {e["stage"] for e in h["stages"] if e["status"] in DONE}
    deps = {s["id"]: s.get("depends_on") or [] for s in roadmap}
    for e in h["stages"]:
        if e["status"] in DONE or e.get("task") is None:
            continue
        if all(d in done for d in deps.get(e["stage"], [])):
            return e
    return None


def _prompt_entries(h: dict) -> list:
    return [e for e in (h.get("stages") or []) if e.get("task") is not None]


def _plan_entry_meta(parent: Path, k: int):
    """entry_meta of entry k of `<parent>/epic-plan.json`; None without a plan or on any read problem."""
    try:
        pp = parent / EPIC_PLAN_NAME
        if not pp.is_file():
            return None
        import epic_tests
        return epic_tests.entry_meta(epic_tests.load_plan(pp), k, "", "")
    except Exception:
        return None


def session_prompt(parent_name: str, entry: dict, k: int, n: int, stage: dict, tests_meta=None) -> str:
    child = f".laiath/tasks/{entry['task']}"
    session = entry.get("session") or "quality"
    head = f"Epic {parent_name} session {k}/{n}: {entry['stage']} {session} - {stage.get('title', entry['stage'])}"
    if stage.get("path"):
        import capabilities
        head += f" (path {stage['path']}, score {capabilities.score_totals(stage.get('score'))['total']})"
    return "\n".join([
        head] + ([_test_scope_text(tests_meta)] if tests_meta else []) + [
        f"1. Run `python ./.laiath/scripts/epic.py context {child}`. If it exits non-zero, stop here and "
        f"report its output (nothing has changed).",
        f"2. Run `python ./.laiath/scripts/task.py start {child}`.",
        "3. The `epic.py context` output is this session's stage context and flow; it replaces the startup "
        "<enable-flow> stage order and the task.py start \"Task Force\" line, which do not apply to a stage session.",
        f"4. Follow that flow for this {session} session, ending with "
        f"`python ./.laiath/scripts/epic.py stage-exit {child} --commit <sha>`; then stop: stage-exit prints "
        f"which prompt comes next.",
    ])


def prompts_text(parent: Path, h: dict, roadmap: list) -> str:
    ents = _prompt_entries(h)
    n = len(ents)
    by_id = {s.get("id"): s for s in roadmap}
    import capabilities
    lines = [f"# Session prompts: {parent.name}", "",
             "Paste each prompt in order into a new, empty Claude session (recommended for context budget), "
             "or continue stage-by-stage in the current conversation (`epic.py context` -> `task.py start` -> stage flow -> `epic.py stage-exit`); "
             "start session k only after session k-1's stage-exit succeeded.", "",
             "| # | stage | session | path | score | task |", "|---|---|---|---|---|---|"]
    blocks = []
    for k, e in enumerate(ents, 1):
        st = by_id.get(e["stage"], {})
        session = e.get("session") or "quality"
        path = st.get("path") or "-"
        score = capabilities.score_totals(st.get("score"))["total"] if st.get("path") else "-"
        lines.append(f"| {k} | {e['stage']} | {session} | {path} | {score} | {e['task']} |")
        blocks += ["", f"## Session {k}/{n}: {e['stage']} {session}", "", "```text",
                   session_prompt(parent.name, e, k, n, st, _plan_entry_meta(parent, k)), "```"]
    return "\n".join(lines + blocks) + "\n"


def _write_prompts(parent: Path, h: dict, roadmap: list) -> int:
    n = len(_prompt_entries(h))
    (parent / "session-prompts.md").write_text(prompts_text(parent, h, roadmap), encoding="utf-8", newline="\n")
    return n


def cmd_prompts(args) -> int:
    root = repo_root()
    parent = resolve_task(args.parent, root)
    hp = handoff_path(parent)
    h = read_json(hp) if hp.is_file() else None
    if not h or not _prompt_entries(h):
        print("epic prompts: handoff has no stages", file=sys.stderr)
        return 1
    n = _write_prompts(parent, h, roadmap_of(load_scope(parent)))
    print(f"epic prompts: wrote session-prompts.md ({n} sessions)")
    return 0


def next_command(h: dict, roadmap: list, parent_name: str = ""):
    e = next_stage(h, roadmap)
    if e is None:
        return None
    ents = _prompt_entries(h)
    k = next((i for i, x in enumerate(ents, 1) if x is e or x.get("task") == e.get("task")), 0)
    return (f"next: session {k}/{len(ents)} {e['stage']} {e.get('session') or 'quality'} - paste prompt {k} from "
            f".laiath/tasks/{parent_name}/session-prompts.md into a new, empty Claude session "
            f"(or continue in this conversation via epic.py context + task.py start)")


def _load_yaml_file(p: Path):
    try:
        import yaml
    except ImportError:
        print("epic: PyYAML is required to read perf-targets.yaml", file=sys.stderr)
        raise SystemExit(2)
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def _recorded_rows(child: Path) -> list:
    """(entry, perf row) pairs of the child's validation-status.json (empty when absent or unreadable)."""
    try:
        st = read_json(child / "validation-status.json")
        out = []
        for slugs in (st.get("taxonomy") or {}).values():
            for entries in slugs.values():
                for e in entries:
                    for r in e.get("perf") or []:
                        out.append((e, r))
        return out
    except (OSError, ValueError, AttributeError, TypeError):
        return []


HEADLESS_PERF_LIMIT = "perf target missed; optimization loop not run (headless: offer answers are user-only)"


def _perf_verdict(child: Path, root: Path, perf_dir: Path | None = None):
    """Decision 9 / C-25: the perf record of the exit from perf-targets.yaml plus the child's recorded
    validation-status.json PERF_RATIO rows. -> (perf dict, shortfall lines) or (None, error lines)."""
    import stage_io
    pdir = Path(perf_dir) if perf_dir else child
    ok, why = stage_io._perf_targets_ok(stage_io.Ctx(child, perf_dir=perf_dir), None)
    if not ok:
        return None, [f"perf-targets.yaml not usable: {why}"]
    targets = _load_yaml_file(pdir / "perf-targets.yaml")
    if pdir.resolve() != child.resolve():
        # path mode: a metric id is unique across the task's paths/*/perf-targets.yaml (one validation-status.json)
        mine = {m.get("id") for m in targets.get("metrics") or [] if isinstance(m, dict)}
        for other in sorted((child / "paths").glob("*/perf-targets.yaml")):
            if other.parent.resolve() == pdir.resolve():
                continue
            ot = _load_yaml_file(other)
            for m in (ot.get("metrics") or []) if isinstance(ot, dict) else []:
                if isinstance(m, dict) and m.get("id") in mine:
                    return None, [f"metric {m.get('id')} also in paths/{other.parent.name}"]
    rows = _recorded_rows(child)
    runs = _read_runs_file(child)
    try:
        primary = gpu_target.boxes(child).get(gpu_target.PRIMARY)
    except Exception:
        primary = None
    metrics, evidence, errs = [], [], []
    for m in [m for m in targets.get("metrics") or [] if isinstance(m, dict)]:
        mid = m.get("id")
        hits = [(e, r) for e, r in rows if r.get("metric") == f"roofline.{mid}" and e.get("machine") != "local"]
        if not hits:
            errs.append(f"no recorded measurement for {mid}")
            continue
        e, r = max(hits, key=lambda h: str(h[0].get("last_run_at") or ""))
        bound, mn = float(m["bound"]), float(m["min"])
        if e.get("state") != "fresh" or e.get("last_outcome") != "PASS":
            errs.append(f"invalid measurement for {mid}: case {e.get('id')} state {e.get('state')} "
                        f"outcome {e.get('last_outcome')}")
            continue
        try:
            val, base = float(r["value"]), float(r["base"])
        except (KeyError, TypeError, ValueError):
            errs.append(f"invalid measurement for {mid}: row lacks value/base")
            continue
        if abs(base - bound) > abs(bound) * 0.001:
            errs.append(f"bound differs for {mid}: recorded base {base:g} vs perf-targets bound {bound:g}")
            continue
        up = m.get("higher_is_better", True)
        met = val >= mn if up else val <= mn
        pct = round((val / bound if up else bound / val) * 100, 1) if val else 0.0
        cands = [(x, _run_perf_row(x, mid, bound)) for x in runs if not _run_unfit(x, primary)]
        trust = _trust_fields(_newest_commit_group([c for c in cands if c[1] is not None]), bound, up, val)
        metrics.append({"id": mid, "cap": m.get("cap"), "ctx": m.get("ctx"), "unit": m.get("unit"), "bound": bound,
                        "min": mn, "measured": val, "pct": pct, "met": met,
                        "priority": m.get("priority"), "clock": r.get("clock"), "wall": r.get("wall"), **trust,
                        **{k: m[k] for k in ("nominal_caps", "nominal_basis") if k in m}})
        evidence.append({"case": e.get("id"), "last_run_at": e.get("last_run_at"),
                         "last_commit": e.get("last_commit")})
    if errs:
        return None, errs
    perf = {"targets": rel(root, pdir / "perf-targets.yaml"), "evidence": evidence,
            "metrics": metrics, "met": all(x["met"] for x in metrics), "waiver": None}
    short = [f"perf shortfall {x['id']} {x['measured']:g} vs min {x['min']:g} ({x['pct']:.1f}% of bound)"
             for x in metrics if not x["met"]]
    return perf, short


def _git_cp(root: Path, *a):
    try:
        return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True)
    except OSError:
        return None


def _contains(root: Path, a, b) -> bool:
    """`a` is an ancestor of (or equal to) `b`; string equality when either sha does not resolve."""
    if not (isinstance(a, str) and a and isinstance(b, str) and b):
        return False

    def resolves(s):
        cp = _git_cp(root, "rev-parse", "--verify", "--quiet", s + "^{commit}")
        return cp is not None and cp.returncode == 0

    if not (resolves(a) and resolves(b)):
        return a == b
    cp = _git_cp(root, "merge-base", "--is-ancestor", a, b)
    return cp is not None and cp.returncode == 0


def _child_gate(child: Path):
    try:
        d = read_json(child / "validation-status.json")
        summ = d.get("summary")
        return (summ if isinstance(summ, dict) else {}), d.get("head_commit")
    except (OSError, ValueError, AttributeError):
        return {}, None


RUNS_FILE_NAME = "validation-runs.jsonl"   # validation_status.RUNS_FILE (never the pending file)
UNMEASURED_MIN_REASON = 15


def _read_runs_file(child: Path) -> list:
    out = []
    try:
        text = (child / RUNS_FILE_NAME).read_text(encoding="utf-8")
    except OSError:
        return out
    for ln in text.splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if isinstance(r, dict):
            out.append(r)
    return out


def _log_base(r: dict) -> str:
    return re.split(r"[\\/]", str(r.get("artifact") or ""))[-1]


def _run_perf_row(r: dict, mid, bound: float):
    """The perf row `roofline.<mid>` of a run record whose base equals the perf-targets bound within 0.1%."""
    for x in r.get("perf") or []:
        if isinstance(x, dict) and x.get("metric") == f"roofline.{mid}":
            try:
                float(x["value"])
                base = float(x["base"])
            except (KeyError, TypeError, ValueError):
                continue
            if abs(base - bound) <= abs(bound) * 0.001:
                return x
    return None


def _run_unfit(r: dict, primary=None):
    """Reason a run record cannot be a measurement, else None (C-WINDOW). `primary` is the task's primary box entry
    (gpu_target.boxes(child)[PRIMARY]); a record from another box is not a measurement."""
    if r.get("outcome") != "PASS":
        return f"outcome {r.get('outcome')}"
    if r.get("machine") == "local":
        return "machine local"
    if r.get("at_base"):
        return "an at-base record"
    rc = r.get("remote_commit")
    if rc and not r.get("sync_commit") and rc != r.get("commit"):
        return "remote_commit differs from commit"
    if primary and isinstance(r.get("box"), dict) and not gpu_target.record_matches(r["box"], primary):
        return f"box {gpu_target.box_label(r['box'])} is not the primary box"
    return None


def _run_outside(root: Path, r: dict, lo, hi):
    """Reason the record is outside the window [lo, hi), else None (C-WINDOW, C-SYNC)."""
    pos = r.get("commit")
    if not _contains(root, lo, pos):
        return f"commit {str(pos)[:9]} is not at or after the round commit {str(lo)[:9]}"
    if hi and _contains(root, hi, pos):
        return f"commit {str(pos)[:9]} is at or after the next round commit {str(hi)[:9]}"
    if r.get("sync_commit") and hi:
        return "a sync (dirty-tree snapshot) record is admitted only for the newest round"
    return None


def _round_window_measure(root: Path, child: Path, pdir: Path, lo, hi, run_logs=(), allow_unmeasured=""):
    """C-WINDOW / C-RUNLOG / C-UNMEASURED: measure each perf metric from the newest eligible PASS record of the
    child's validation-runs.jsonl inside [lo, hi) -> (points list, None) or (None, refusal text)."""
    rc_child = rel(root, child)
    try:
        targets = _load_yaml_file(Path(pdir) / "perf-targets.yaml")
    except (OSError, ValueError, AttributeError) as ex:
        return None, f"perf-targets.yaml unreadable: {ex}\nNEXT: fix {rel(root, Path(pdir))}/perf-targets.yaml"
    mets = [m for m in (targets or {}).get("metrics") or [] if isinstance(m, dict)]
    runs = _read_runs_file(child)
    try:
        primary = gpu_target.boxes(child).get(gpu_target.PRIMARY)
    except Exception:
        primary = None
    hi_txt = str(hi)[:9] if hi else "open"
    picks = {}   # mid -> (record, row)
    for name in run_logs or ():
        recs = [r for r in runs if _log_base(r) == name]
        if not recs:
            return None, (f"--run-log {name}: no record of {RUNS_FILE_NAME} has that artifact name\n"
                          f"NEXT: pick an artifact basename from {rc_child}/{RUNS_FILE_NAME} (field artifact)")
        r = max(recs, key=lambda x: str(x.get("timestamp") or ""))
        why = _run_unfit(r, primary) or _run_outside(root, r, lo, hi)
        if why:
            return None, (f"--run-log {name}: refused, {why}\n"
                          f"NEXT: name a PASS record at a commit in [{str(lo)[:9]}, {hi_txt}) "
                          f"or run the case at such a commit")
        got = False
        for m in mets:
            row = _run_perf_row(r, m.get("id"), float(m["bound"]))
            if row is not None:
                picks[m.get("id")] = (r, row)
                got = True
        if not got:
            return None, (f"--run-log {name}: the record carries no perf row of this loop's metrics "
                          f"(bound within 0.1%)\nNEXT: name the perf case's record")
    points = []
    for m in mets:
        mid, bound = m.get("id"), float(m["bound"])
        hit = picks.get(mid)
        group = [hit] if hit is not None else None
        if hit is None:
            cands = []
            for r in runs:
                if _run_unfit(r, primary) or _run_outside(root, r, lo, hi):
                    continue
                row = _run_perf_row(r, mid, bound)
                if row is not None:
                    cands.append((r, row))
            if cands:
                group = _newest_commit_group(cands)
                hit = group[-1]
        if hit is None:
            cases = sorted({str(r.get("case")) for r in runs for x in r.get("perf") or []
                            if isinstance(x, dict) and x.get("metric") == f"roofline.{mid}"}) or ["<case>"]
            if not allow_unmeasured:
                return None, (f"no PASS record of {mid} in the round window [{str(lo)[:9]}, {hi_txt}) "
                              f"(cases carrying it: {', '.join(cases)})\n"
                              f"NEXT: run {cases[0]} at a commit in that window or pass "
                              f"--allow-unmeasured \"<reason of at least {UNMEASURED_MIN_REASON} characters>\"")
            if len(allow_unmeasured) < UNMEASURED_MIN_REASON:
                return None, (f"--allow-unmeasured needs a reason of at least {UNMEASURED_MIN_REASON} characters\n"
                              f"NEXT: repeat with a reason that says why {mid} cannot be measured")
            points.append({"id": mid, "measured": None, "pct": None, "unmeasured": allow_unmeasured})
            continue
        r, row = hit
        up = m.get("higher_is_better", True)
        trust = _trust_fields(group, bound, up, None)
        mcases = {str(r.get("case")) for r in runs for x in r.get("perf") or []
                  if isinstance(x, dict) and x.get("metric") == f"roofline.{mid}"}
        trust["wall_inc"] = sum(1 for r in runs if r.get("outcome") == "INCONCLUSIVE"
                                and r.get("inconclusive_reason") == "perf-wall" and str(r.get("case")) in mcases
                                and not _run_outside(root, r, lo, hi))
        points.append({"id": mid, "measured": trust["median"], "pct": trust["median_pct"], "run_log": _log_base(r),
                       **trust})
    return points, None


def _s0_before(rounds: list) -> list:
    """`before` of the first run round: the perf points before any optimization (S0)."""
    for r in rounds or []:
        run = r.get("run") if isinstance(r, dict) else None
        if isinstance(run, dict) and isinstance(run.get("before"), list) and run["before"]:
            return run["before"]
    return []


def _keep_check(perf: dict, metric, bi: dict, ai: dict, s0: list):
    """Keep rule (KEEP_* constants) -> (keep | doubt | fail, ROUND-KEEP lines, non-keep points)."""
    tgt = {x.get("id"): (x["min"] / x["bound"] * 100 if x.get("bound") and x.get("min") is not None else None)
           for x in perf.get("metrics") or [] if isinstance(x, dict)}
    s0i = {x.get("id"): x for x in s0 if isinstance(x, dict)}
    cls, lines, ns, fails = [], [], [], []
    for mid, b in bi.items():
        a = ai[mid]
        ap, bp = _side_pct(a), _side_pct(b)
        if not ap or not bp:
            continue   # an unmeasured point on either side is no regression (C-UNMEASURED)
        sp = _side_pct(s0i.get(mid) or b) or bp
        rl, rs = ap / bp, ap / sp
        if mid == metric:
            c = "keep" if rl >= KEEP_GAIN else "doubt" if rl >= KEEP_GAIN_DOUBT else "fail"
        else:
            lo = min(rl, rs)
            c = "keep" if lo >= KEEP_OTHER else "doubt" if lo >= KEEP_FLOOR else "fail"
        t = tgt.get(mid)
        if c == "keep" and t and bp >= t > ap:
            c = "doubt"
        cls.append(c)
        ns.append(_side_n(a))
        if c != "keep":
            fails.append((mid, bp, ap, c))
        lines.append(f"ROUND-KEEP {mid} {bp:g}% -> {ap:g}% x_last={rl:.3f} x_s0={rs:.3f} n={_side_n(a)} {c}"
                     f"{' (round point)' if mid == metric else ''}")
    if all(c == "keep" for c in cls):
        return "keep", lines, fails
    n = min(ns)
    fails.sort(key=lambda f: f[3] != "fail")   # a failing point first in the refusal
    if n <= 1 and "fail" in cls:
        return "fail", lines, fails
    return ("fail" if n >= KEEP_MAX_RUNS else "doubt"), lines, fails


def _round_close(root: Path, child: Path, perf: dict, rnd: dict, nc=None, run_logs=(), allow_unmeasured="", s0=(),
                 metric=None):
    """C2: close one `run` round -> (refusal text or None, run.after list or None).
    `rnd` is the round's `run` dict, which carries no metric: callers pass the round's point as `metric`.
    Pending refuses; not-integrated keeps `before`; integrated/reverted measure every point from the runs inside
    the round window [round commit, nc) (nc = the next round commit, None = open) and (integrated, not accepted)
    allow no per-metric drop."""
    rc_child = rel(root, child)
    st = rnd.get("state")
    before = rnd.get("before") if isinstance(rnd.get("before"), list) else []
    if st == "pending":
        return ("perf optimization not finished: record epic.py perf-followup "
                f"{rc_child} --run-result integrated|not-integrated"), None
    if st == "not-integrated":
        return None, [dict(x) for x in before if isinstance(x, dict)]
    oc = rnd.get("commit")
    pdir = (root / perf["targets"]).parent if perf.get("targets") else child
    after, why = _round_window_measure(root, child, pdir, oc, nc, run_logs, allow_unmeasured)
    if why:
        return why, None
    if rnd.get("metrics_rebased"):
        return None, after
    bi = {x.get("id"): x for x in before if isinstance(x, dict)}
    ai = {x["id"]: x for x in after}
    if set(bi) != set(ai):
        return ("perf metrics changed since the offer answer: before "
                f"{','.join(sorted(map(str, bi)))} after {','.join(sorted(ai))}\n"
                f"NEXT: epic.py perf-followup {rc_child} --accept-rebase --quote \"<the user's words>\""), None
    if st == "integrated" and rnd.get("regression_accepted") is None:
        flagged = {m for m in bi if bi[m].get("flagged") in _TRUST_REASONS or ai[m].get("flagged") in _TRUST_REASONS}
        for mid in sorted(flagged):   # heatsoak / invalid / wall: no verdict on that point
            _say_inconclusive(mid, bi[mid].get("flagged") or ai[mid].get("flagged"), _side_n(bi[mid]),
                              _side_n(ai[mid]), (bi[mid], ai[mid]))
        point = metric if metric is not None else rnd.get("metric")
        verdict, lines, fails = _keep_check(perf, point, {m: v for m, v in bi.items() if m not in flagged},
                                     ai, list(s0) or before)
        for ln in lines:
            print(ln)
        if verdict == "doubt":
            return (f"ROUND-DOUBT: a point is in the doubt band of the keep rule; run the round's perf case(s) again "
                    f"at this commit (at most {KEEP_MAX_RUNS} runs in all), the median decides\n"
                    f"NEXT: run the perf case again, then epic.py perf-followup {rc_child}"), None
        if verdict == "fail":
            mid, bp, ap = next((m, b, a) for m, b, a, c in fails)
            return (f"optimization regressed {mid} {bp:g}% -> {ap:g}% (keep rule): ask the user to "
                    "revert (--run-result reverted) or keep it (--accept-regression --decision <d-id> --why-class <noise|off-path|trade-off> --why-evidence \"<sentence> [src: <d-id|path>]\", or --quote)\n"
                    f"NEXT: epic.py perf-followup {rc_child} --accept-regression --decision <d-id> "
                    "--why-class <class> --why-evidence \"<sentence> [src: <d-id>]\""), None
    return None, after


def _final_gate(root: Path, child: Path, rounds: list, commit: str):
    """C2: exit-time gate on the newest optimization commit (last round with run.state integrated/reverted):
    the perf child's own gate_clear must hold there; the quality child is not re-run -> refusal text or None."""
    oc = None
    for r in rounds:
        run = r.get("run") if isinstance(r, dict) else None
        if isinstance(run, dict) and run.get("state") in ("integrated", "reverted"):
            oc = run.get("commit")
    if oc is None:
        return None
    if not _contains(root, oc, commit):
        return f"exit commit does not contain the optimization commit {oc}"
    summ, head = _child_gate(child)
    if summ.get("gate_clear") is not True or not _contains(root, oc, head):
        return ("perf child gate not re-established on the optimization commit: run validation_status.py "
                f"run {rel(root, child)} --stale, then the result gate")
    return None


FINISH_PAGE_TIMEOUT_S = 300


def _render_finish_page(root: Path, parent: Path, child: Path) -> Path | None:
    """Render the single-file harness monitor page of the epic into <child>/monitor-final, the exiting session's own
    folder (warning-only, stderr only); returns the page path or None."""
    def warn(reason: str) -> None:
        print(f"epic stage-exit: warning: finish page not rendered: {reason}", file=sys.stderr)

    script = root / "skills" / "governance" / "harness-monitor" / "scripts" / "local_monitor.py"
    if not script.is_file():
        warn(f"script missing: {rel(root, script)}")
        return
    try:
        out = child / "monitor-final"
        out.mkdir(parents=True, exist_ok=True)
        html = out / "index.html"
        cp = subprocess.run([sys.executable, str(script), "--repo", str(root), "--task", rel(root, parent),
                             "--once", "--single-file", "--out", str(html)], cwd=root, capture_output=True,
                            text=True, encoding="utf-8", errors="replace", timeout=FINISH_PAGE_TIMEOUT_S,
                            env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        if cp.returncode != 0 or not html.is_file():
            last = next((ln for ln in reversed((cp.stderr or "").splitlines()) if ln.strip()), "no output")
            warn(f"local_monitor exit {cp.returncode}: {last.strip()}")
            return
        zp = out / "monitor-final.zip"
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(html, "index.html")
        print(f"epic stage-exit: note: finish page {rel(root, html)} ({html.stat().st_size} bytes), "
              f"zip {rel(root, zp)}", file=sys.stderr)
        return html
    except (OSError, subprocess.SubprocessError, ValueError) as ex:
        warn(f"{type(ex).__name__}: {ex}")
    return None


def _session_numbers(root: Path, child: Path) -> str:
    """Cost and time of the claude sessions that worked on this stage task, read straight from the transcripts and
    the local OTEL events file (no monitor, no epic window: a reordered epic has no window for the row).
    A session counts from the task's first subtask (`subtasks.json` items[].created_at) on. '' when unknown."""
    try:
        home = Path.home()
        t0s = [i.get("created_at") for i in (json.loads((child / "subtasks.json").read_text(encoding="utf-8"))
                                              .get("items") or {}).values() if isinstance(i, dict) and i.get("created_at")]
        if not t0s:
            return ""
        t0 = datetime.fromisoformat(min(t0s)).timestamp()
        proj = home / ".claude" / "projects" / re.sub(r"[^A-Za-z0-9]", "-", str(root))
        sess = {}
        for f in proj.glob("*.jsonl"):
            if f.stat().st_mtime < t0:
                continue
            first = None
            with open(f, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    try:
                        ts = json.loads(line).get("timestamp")
                    except ValueError:
                        continue
                    if ts:
                        first = datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
                        break
            if first is not None:
                sess[f.stem] = (max(first, t0), f.stat().st_mtime)
        if not sess:
            return ""
        data_dirs = [home / ".claude" / "telemetry_local"]
        try:
            m = re.search(r"^DATA_DIR\s*=\s*Path\([\"']([^\"']+)[\"']\)",
                          (home / ".claude" / "scripts" / "local_otel_collector.py").read_text(encoding="utf-8"), re.M)
            if m:
                data_dirs.append(Path(m.group(1)).expanduser())
        except OSError:
            pass
        ev = next((d / "events.ndjson" for d in data_dirs if (d / "events.ndjson").is_file()), None)
        cost = {k: [0.0, 0.0] for k in sess}
        if ev is not None:
            with open(ev, encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if '"api_request"' not in line:
                        continue
                    sid = next((k for k in sess if k in line), None)
                    if sid is None:
                        continue
                    try:
                        a = json.loads(line).get("attributes") or {}
                        c = float(a.get("cost_usd") or 0)
                        ets = datetime.fromisoformat(str(a.get("event.timestamp")).replace("Z", "+00:00")).timestamp()
                    except (ValueError, TypeError):
                        continue
                    if ets < t0:
                        continue
                    cost[sid][1] += c
                    if a.get("query_source") not in ("generate_session_title", "quota", "haiku_summary"):  # = harness-monitor AUX_SOURCES
                        cost[sid][0] += c
        dur = sum(e - s0 for s0, e in sess.values())
        real = sum(c[0] for c in cost.values())
        tot = sum(c[1] for c in cost.values())
        have = "" if ev is not None else " (no OTEL events file: cost unknown)"
        return (f"Session cost_usd {real:.2f} (incl. auxiliary {tot:.2f}), duration {dur / 3600:.1f} h wall "
                f"({int(dur)} s, first subtask to last transcript write), {len(sess)} claude session(s): "
                f"{', '.join(k[:8] for k in sess)}{have}. Computed by stage-exit from transcripts and OTEL events, {now()}.")
    except (OSError, ValueError, TypeError, KeyError):
        return ""


def _pr_base(root: Path) -> tuple[str, str]:
    """(remote, base branch) for the stage PR, resolved by `laiath_resolve.base_ref` (env, `base:` of
    .laiath/worktree.yaml, git fallbacks; documented default ('origin', 'main'))."""
    remote, branch, _src = laiath_resolve.base_ref(root)
    return remote, branch


def _open_stage_pr(root: Path, child: Path, sid: str, session: str, commit: str, page: Path | None) -> None:
    """After a successful stage-exit push the branch and open the PR (an epic session PR is pre-authorized).
    Warning-only: no origin, no gh, main/master branch or an already open PR skips it."""
    def note(m: str) -> None:
        print(f"epic stage-exit: PR: {m}", file=sys.stderr)

    def run(*a):
        return subprocess.run(list(a), cwd=root, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=300)
    try:
        if os.environ.get("LAIATH_NO_AUTO_PR") == "1":
            return note("skipped (LAIATH_NO_AUTO_PR=1)")
        remote, base = _pr_base(root)
        if run("git", "remote", "get-url", remote).returncode != 0:
            return note(f"skipped, no {remote} remote")
        import shutil
        if shutil.which("gh") is None:
            return note("skipped, gh not on PATH")
        br = run("git", "rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        if br in ("", "HEAD", "main", "master"):
            return note(f"skipped, branch {br or 'unknown'} is not a session branch")
        ex = run("gh", "pr", "list", "--head", br, "--state", "open", "--json", "url")
        if ex.returncode == 0 and json.loads(ex.stdout or "[]"):
            return note(f"already open: {json.loads(ex.stdout)[0]['url']}")
        pu = run("git", "push", "-u", remote, br)
        if pu.returncode != 0:
            return note(f"push failed: {(pu.stderr or '').strip().splitlines()[-1:]}")
        log = run("git", "log", "--oneline", f"{remote}/{base}..HEAD").stdout.strip()
        size = f" ({page.stat().st_size} bytes)" if page and page.is_file() else ""
        body = "\n".join([
            f"## Summary", f"Epic stage session {sid}/{session} ({child.name}), exited at `{commit}`.", "",
            "## Commits", "```", log, "```", "", "## Harness monitor",
            _session_numbers(root, child) or "Session cost and time unavailable (no transcript or subtasks.json found).",
            f"Harness monitor finish page: {rel(root, page) if page else 'not rendered'}{size}; GitHub cannot attach "
            "html via gh, drag the zip into a PR comment to share.", "",
            "Opened by `epic.py stage-exit` (pre-authorized epic session PR)."])
        cp = run("gh", "pr", "create", "--base", base, "--head", br,
                 "--title", f"{sid} {session}: {child.name}", "--body", body)
        note(cp.stdout.strip() if cp.returncode == 0 else f"gh pr create failed: {(cp.stderr or '').strip()[-300:]}")
    except (OSError, subprocess.SubprocessError, ValueError) as ex:
        note(f"skipped, {type(ex).__name__}: {ex}")


BRANCH_BINDINGS = "worktree-bindings.json"


def bind_child_branch(parent: Path, child_name: str, branch: str) -> str | None:
    """Record child -> branch in `<parent>/worktree-bindings.json` (epic state). One worktree/branch per code-editing
    child: returns the refusal text (with NEXT) when a sibling child of the same epic is already bound to `branch`,
    else None after recording."""
    bp = parent / BRANCH_BINDINGS
    try:
        data = read_json(bp) if bp.is_file() else {}
    except (OSError, ValueError):
        data = {}
    data = data if isinstance(data, dict) else {}
    other = next((c for c, b in data.items() if b == branch and c != child_name), None)
    if other:
        return (f"branch {branch} is already bound to sibling child {other} of epic {parent.name}; one epic child = one "
                f"worktree/branch. NEXT: python3 .laiath/scripts/worktree_create.py <new-slug> --task {child_name} "
                f"(its own feat/<slug>), then work and stage-exit there")
    data[child_name] = branch
    write_json(bp, data)
    return None


def cmd_stage_exit(args) -> int:
    root = repo_root()
    if not (args.commit or "").strip():
        print("epic stage-exit: --commit must be a non-empty sha", file=sys.stderr)
        return 1
    try:
        cp = subprocess.run(["git", "rev-parse", "--verify", "--quiet", args.commit + "^{commit}"],
                            cwd=root, capture_output=True, text=True)
        if cp.returncode != 0:
            print(f"epic stage-exit: note: --commit {args.commit} does not resolve in git", file=sys.stderr)
    except OSError:
        pass
    ctx = _session_ctx(args.child, root, "stage-exit")
    if ctx is None:
        return 1
    path = ctx.mode == "path"
    child, parent, h, scope, roadmap, v2 = ctx.task, ctx.parent, ctx.h, ctx.scope, ctx.roadmap, ctx.v2
    sid, session, idx, entry = ctx.sid, ctx.session, ctx.idx, ctx.entry
    td = {} if path else read_json(child / "task.json")
    if not path:
        try:
            cur_br = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root, capture_output=True,
                                    text=True).stdout.strip()
        except (OSError, subprocess.SubprocessError, AttributeError):
            cur_br = ""
        if cur_br and cur_br not in ("HEAD", "main", "master"):
            why = bind_child_branch(parent, child.name, cur_br)
            if why:
                print(f"epic stage-exit: refused, {why}", file=sys.stderr)
                return 1
    headless = os.environ.get("LAIATH_HEADLESS_GOAL") == "1"
    if path:
        if idx is None:
            print("epic stage-exit: refused, every path session is finished (PATH-DONE): no cursor entry to exit",
                  file=sys.stderr)
            return 1
        # R-SEQ: every earlier entry is finished; a completed one has a commit, a skipped one needs none
        bad = [e for e in h["stages"][:idx] if e.get("status") not in FINISHED
               or (e.get("status") in DONE and not (isinstance(e.get("commit"), str) and e["commit"]))]
        if bad:
            print(f"epic stage-exit: refused, the preceding entry {bad[0]['stage']}/{bad[0].get('session')} "
                  f"is not finished (strict sequence)", file=sys.stderr)
            return 1
        import task_types
        import stage_io
        # the exiting session owns >= 1 case (R2-NAME), and the recorded gate is at the exit commit
        try:
            import yaml
            tdata = yaml.safe_load((child / "validation-testset.yaml").read_text(encoding="utf-8"))
            cases = [c for c in (tdata or {}).get("cases") or [] if isinstance(c, dict)]
        except (OSError, ValueError, ImportError, AttributeError) as ex:
            print(f"epic stage-exit: refused, validation-testset.yaml unreadable: {ex}", file=sys.stderr)
            return 1
        own = [c.get("id") for c in cases if (sid, session) in task_types.case_session(c)]
        if not own:
            print(f"epic stage-exit: refused, session {sid}/{session} owns no testset case (a case's wp: names "
                  f"WP-{sid}{session[0]}<n> or WP-BUILD-ULT-{sid}{session[0]})", file=sys.stderr)
            return 1
        head = _child_gate(child)[1]
        if not (isinstance(head, str) and head and (head == args.commit or (min(len(head), len(args.commit)) >= 7 and (
                head.startswith(args.commit) or args.commit.startswith(head))))):
            print(f"epic stage-exit: refused, validation-status.json head_commit {head} is not the exit commit "
                  f"{args.commit}: re-run the gate at that commit", file=sys.stderr)
            return 1
        miss = [r for r in stage_io.check_stage("S10p", child, ("consumes", "produces")) if not r[3]]
        if miss:
            for r in miss:
                print(stage_io.format_line(r), file=sys.stderr)
            print("epic stage-exit: refused, stage output standard not met (nothing written)", file=sys.stderr)
            return 1
    else:
        if not (parent / "session-prompts.md").is_file() and _prompt_entries(h):
            _write_prompts(parent, h, roadmap)
        if v2 and idx > 0:
            prev = h["stages"][idx - 1]
            if not (prev.get("status") in FINISHED and isinstance(prev.get("commit"), str) and prev["commit"]):
                if prev.get("stage") == sid:
                    print(f"epic stage-exit: refused, the preceding entry {prev['stage']}/{prev.get('session')} "
                          f"is not finished (strict sequence)", file=sys.stderr)
                    return 1
                # an earlier stage not finished: only this task's own stage is judged, the order is a warning
                print(f"epic stage-exit: warning, the preceding entry {prev['stage']}/{prev.get('session')} "
                      f"is not finished (out of order; continuing)", file=sys.stderr)

        # (0) stage output standard (D73): refuse before anything is written or marked completed
        import stage_io
        miss = [r for r in stage_io.check_stage("S10", child, ("produces",)) if not r[3]]
        if miss:
            for r in miss:
                print(stage_io.format_line(r), file=sys.stderr)
            print("epic stage-exit: refused, stage output standard not met (nothing written)", file=sys.stderr)
            return 1

    # (0b) perf session: the verdict comes from the child's recorded measurement
    perf, short, run_after, headless_miss = None, [], None, False
    if v2 and session == "perf":
        perf, short = _perf_verdict(child, root, ctx.perf_dir if path else None)
        if perf is None:
            for line in short:
                print(f"epic stage-exit: refused, {line}", file=sys.stderr)
            return 1
        old = entry.get("perf") if isinstance(entry.get("perf"), dict) else {}
        fu = old.get("followup")
        rounds = _rounds_of(fu)
        fext = _ext_of(fu)
        last = rounds[-1] if rounds else None
        state = _loop_state(rounds, _next_metric(perf, rounds, fext), perf, fext) if rounds else None
        # the last run round is closed (re-measured, no unaccepted regression) and the final gate holds before the
        # loop-finished check: a missed stage keeps offering points (cap / plateau), so these come first
        if entry.get("status") not in DONE and rounds:
            why, close_refused = None, False
            if (last.get("optimize") == "run" and isinstance(last.get("run"), dict)
                    and last["run"].get("after") is None):
                why, run_after = _round_close(root, child, perf, last["run"], s0=_s0_before(rounds),
                                              metric=last.get("metric"))
                close_refused = bool(why)
            if not why and any(isinstance(r.get("run"), dict) and r["run"].get("state") in ("integrated", "reverted")
                               for r in rounds):
                why = _final_gate(root, child, rounds, args.commit)
            if why:
                print(f"epic stage-exit: refused, {why}", file=sys.stderr)
                if close_refused:
                    print(f"NEXT: epic.py perf-followup {rel(root, child)} --close [--run-log <basename>] "
                          "[--allow-unmeasured \"<reason>\"], then re-run stage-exit", file=sys.stderr)
                return 1
        headless_miss = path and headless and perf["met"] is False and not rounds
        if perf["met"] is False and entry.get("status") not in DONE and not headless_miss and not (
                rounds and state != "awaiting-run-result" and state != "open"):
            print("epic stage-exit: refused, perf target missed and the optimization loop is not finished "
                  f"(perf.followup): run python ./.laiath/scripts/epic.py perf-followup {rel(root, child)}, "
                  "dispatch profiling for its PROFILE-TARGET point, decide its OFFER with /laiath:auto-decide "
                  "(decide.py record), record the "
                  f"answer (the loop ends at {PERF_PHASE_ROUNDS['prefill']} prefill + {PERF_PHASE_ROUNDS['decode']} decode rounds, after {PERF_PLATEAU_ROUNDS} rounds without "
                  "an end-to-end gain, or on a declined / waived answer)", file=sys.stderr)
            return 1
        if perf["met"] is True and not rounds:
            print("epic stage-exit: note: no perf.followup recorded (the perf optimization offer was not made)",
                  file=sys.stderr)
        elif perf["met"] is True and state == "open":
            print("epic stage-exit: note: the perf optimization loop is not finished "
                  f"({len({r.get('metric') for r in rounds})} of {len(perf['metrics'])} points offered)",
                  file=sys.stderr)
        if rounds and state in LOOP_ENDED and entry.get("status") not in DONE:
            for line in _exit_report(perf, state, rel(root, child), fext):
                print(line)

    # (1) no earlier stage's smoke cases are re-run: each earlier stage passed its own result gate and this one passed its own (HG-123)
    rerun = {"result": "skipped", "cases": []}

    # (1b) epic test scope: epic-tests.json at every entry; the final entry runs the final check (R4-R6)
    if not path and (parent / EPIC_PLAN_NAME).is_file():
        import epic_tests
        em = (td.get("meta") or {}).get("epic_tests")
        em = em if isinstance(em, dict) else {}
        eplan = epic_tests.load_plan(parent / EPIC_PLAN_NAME)
        eholders = epic_tests.holders_of(parent, None, em.get("k"), child if em.get("k") else None)
        tfile = parent / EPIC_TESTS_NAME
        if em.get("final"):
            tstate, tsel, tfailed = _write_final(root, eplan, eholders, tfile, em.get("k"))
            if not tstate["accepted"]:
                print(f"epic stage-exit: refused, {_tests_refusal(tstate, tsel, tfailed)} "
                      f"(only {rel(root, tfile)} written)", file=sys.stderr)
                return 1
        else:
            tstate = epic_tests.tests_state(eplan, eholders, _git_head(root) or None)
            write_json(tfile, tstate)
            row = next((x for x in tstate.get("stages") or [] if x.get("k") == em.get("k")), None)
            bound_row = (row or {}).get("bound") or {}
            bad = sorted((i, v) for i, v in bound_row.items() if v not in epic_tests.ACCEPTED_STATES)
            ml_items = (row or {}).get("model_limit") or []
            if bad:
                print(f"epic stage-exit: refused, bound items not passing at {em.get('stage')}/{em.get('session')}: "
                      + ", ".join(f"{i}={v}" for i, v in bad)
                      + (f" (accepted as model-limit: {', '.join(ml_items)})" if ml_items else "")
                      + f" (only {rel(root, tfile)} written; run each item in full in this session's testset "
                      "and re-run stage-exit)", file=sys.stderr)
                return 1

    # (2) handoff entry + per-arch file rows
    changes = []
    for item in args.row or []:
        cid, _, to = item.partition("=")
        changes.append((cid, to))
    subj = subject_of(scope)
    caps_p = arch_file(root, subj["id"]) if subj.get("kind") != "feature" and subj.get("id") else None
    rows_changed = []
    if caps_p is not None and caps_p.is_file():
        cdata = read_json(caps_p)
        by_id = {r.get("id"): r for r in cdata.get("capabilities") or [] if isinstance(r, dict)}
        for cid, to in changes:
            r = by_id.get(cid)
            if r is None:
                print(f"epic stage-exit: unknown capability {cid}", file=sys.stderr)
                return 1
            if r.get("state") != to:
                rows_changed.append({"id": cid, "from": r.get("state"), "to": to})
                r["state"] = to
        if rows_changed:
            found = check_caps_file(cdata)
            for rule, msg in found:
                print(f"epic stage-exit: {rule}: {msg}", file=sys.stderr)
            if found:
                return 1
            write_json(caps_p, cdata)
    else:
        rows_changed = [{"id": c, "from": None, "to": t} for c, t in changes]
    ts = child / "validation-testset.yaml"
    if isinstance(entry.get("inherits"), dict) and "baselines" in entry["inherits"]:
        print("epic stage-exit: dropped legacy inherits.baselines", file=sys.stderr)
    limits = list(args.known_limit or [])
    if perf is not None:
        limits += [x for x in short if x not in limits]
        if perf["met"] is True and not rounds and "perf optimization offer not made" not in limits:
            limits.append("perf optimization offer not made")
        elif perf["met"] is True and state == "open":
            limits.append("perf optimization loop not finished "
                          f"({len({r.get('metric') for r in rounds})} of {len(perf['metrics'])} points offered)")
        if headless_miss:
            limits.append(HEADLESS_PERF_LIMIT)
    entry.update({
        "status": "completed", "commit": args.commit, "finished": now(),
        "capability_rows_changed": rows_changed,
        "known_limits": limits,
        "inherits": {"testset": rel(root, ts) if ts.is_file() else None,
                     "smoke_cases": list(args.smoke_case or [])},
        "smoke_rerun": rerun})
    if v2 and session == "quality":
        try:
            summ = read_json(child / "validation-status.json").get("summary")
        except (OSError, ValueError, AttributeError):
            summ = None
        entry["quality"] = {"testset": entry["inherits"]["testset"],
                            "summary": summ if isinstance(summ, dict) else None}
        nxt_e = h["stages"][idx + 1] if idx + 1 < len(h["stages"]) else None
        if (not path and nxt_e is not None and nxt_e["stage"] == sid and nxt_e.get("session") == "perf"
                and nxt_e.get("task") is None and isinstance(nxt_e.get("skip"), dict)):
            nxt_e.update(status="skipped", commit=args.commit, finished=entry["finished"])
    if path:
        _mark_skip_run(h["stages"], idx + 1, args.commit)  # R3-SKIP: the skip run directly after the exited entry
        cur = next((e for e in h["stages"] if not _is_finished(e) and not e.get("skip")
                    and e.get("status") not in DONE), None)
        if cur is not None and not cur.get("start"):
            cur["start"] = {"head": args.commit, "at": now()}
    waiver_from_offer = False
    if perf is not None:
        if run_after is not None:
            fu = dict(fu, rounds=rounds[:-1] + [dict(last, run=dict(last["run"], after=run_after))])
        perf["followup"] = fu
        if perf["met"] is False and isinstance(old.get("waiver"), dict):
            perf["waiver"] = old["waiver"]
        waived = [r for r in rounds if isinstance(r, dict) and r.get("optimize") == "waived"]
        if perf["met"] is False and waived and not isinstance(perf.get("waiver"), dict):
            perf["waiver"] = {"by": "user", "at": now(), "user_quote": waived[-1]["user_quote"]}
            waiver_from_offer = True
        entry["perf"] = perf
    write_json(ctx.hp, h)
    page = _render_finish_page(root, parent, child)
    if path:
        if waiver_from_offer:
            print("perf waiver recorded from the offer answer")
        elif perf is not None and short:
            print("; ".join(short) + f"; the user may waive it: python ./.laiath/scripts/epic.py waive "
                  f"{rel(root, child)} --stage {sid} --quote \"<user words>\"")
        if headless_miss:
            print(f"epic stage-exit: note: {HEADLESS_PERF_LIMIT}", file=sys.stderr)
        print(f"PATH-NEXT {cur['stage']}/{cur['session']}" if cur is not None else "PATH-DONE")
        _open_stage_pr(root, child, sid, session, args.commit, page)
        return 0
    td["status"] = "completed"
    td["commit"] = args.commit
    write_json(child / "task.json", td)

    # (3) next stage base commit + command
    nxt = next_stage(h, roadmap)
    if nxt is not None and (v2 or sid in (next((s.get("depends_on") or [] for s in roadmap
                                                if s.get("id") == nxt["stage"]), []))):
        ntp = tasks_dir(root) / nxt["task"] / "task.json"
        if ntp.is_file():
            ntd = read_json(ntp)
            if ntd.get("status") == "planning":
                if not isinstance(ntd.get("meta"), dict):
                    ntd["meta"] = {}
                ntd["meta"]["base_commit"] = args.commit
                write_json(ntp, ntd)
    if waiver_from_offer:
        print("perf waiver recorded from the offer answer")
    elif perf is not None and short:
        print("; ".join(short) + f"; the user may waive it: python ./.laiath/scripts/epic.py waive "
              f"{rel(root, child)} --quote \"<user words>\"")
    cmd = next_command(h, roadmap, parent.name)
    if cmd:
        print(cmd)
        ents = _prompt_entries(h)
        k = next((i for i, x in enumerate(ents) if x.get("task") == nxt["task"]), None)
        if k is not None:
            print(session_prompt(parent.name, nxt, k + 1, len(ents),
                                 next((s for s in roadmap if s.get("id") == nxt["stage"]), {})))
    _open_stage_pr(root, child, sid, session, args.commit, page)
    return 0


WHY_CLASSES = ("noise", "off-path", "trade-off")


WHY_LOST_PP = 0.5   # a point is lost beyond the cut-off when its recorded pct falls by at least this many points
_WHY_AB_RE = re.compile(r"^(\S+)\s+(-?\d+(?:\.\d+)?)\.\.(-?\d+(?:\.\d+)?)%\s+A=(\S+)\s+run=(\S+)$")
_WHY_SRC_FORMS = ("a decide.py d-id, a repo-relative path[:line], or '<repo-relative path> <exp-id>' "
                  "(the file must exist and hold the exp id)")


def why_lost(before, after) -> dict:
    """{point id: delta pp} of the points lost beyond the cut-off (delta = round(after.pct - before.pct, 1) <= -WHY_LOST_PP).
    Only recorded pct counts: a point without a numeric pct on either side is never lost."""
    def pcts(rows):
        out = {}
        for x in rows or []:
            if isinstance(x, dict) and isinstance(x.get("pct"), (int, float)) and not isinstance(x.get("pct"), bool):
                out[x.get("id")] = float(x["pct"])
        return out
    b, a = pcts(before), pcts(after)
    out = {}
    for pid, bv in b.items():
        if pid in a:
            d = round(a[pid] - bv, 1)
            if d <= -WHY_LOST_PP:
                out[pid] = d
    return out


def _proj_base() -> str:
    return os.environ.get("CLAUDE_PROJECT_DIR") or str(SCRIPTS_DIR.parent.parent)


def _src_refusal(src: str):
    """None when `src` resolves, else the refusal text."""
    low = src.lower()
    if low.startswith("d-") and not re.search(r"\s", src):
        return None if _decision_recorded(low) else f"[src: {src}] names no recorded decision (d-id); accepted: {_WHY_SRC_FORMS}"
    m = re.match(r"^(\S+)\s+(\S+)$", src)
    exp, line = None, None
    if m:
        path, exp = m.group(1), m.group(2)
    else:
        m = re.match(r"^([^\s:]+)(?::(\d+))?$", src)
        if not m:
            return f"[src: {src}] does not resolve; accepted: {_WHY_SRC_FORMS}"
        path, line = m.group(1), m.group(2)
    if path.startswith("/") or "\\" in path or re.match(r"^[A-Za-z]:", path) or ".." in path.split("/"):
        return f"[src: {src}]: the path must be repo-relative without '..' or backslashes; accepted: {_WHY_SRC_FORMS}"
    fp = Path(_proj_base()) / path
    if not fp.is_file():
        return f"[src: {src}]: file {path} does not exist; accepted: {_WHY_SRC_FORMS}"
    if exp is None and line is None:
        return None
    try:
        text = fp.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return f"[src: {src}]: cannot read {path}"
    if exp is not None:
        if not re.search(r"(?<![\w-])" + re.escape(exp) + r"(?![\w-])", text):
            return f"[src: {src}]: {path} does not hold the id {exp}"
    elif int(line) < 1 or int(line) > len(text.splitlines()):
        return f"[src: {src}]: {path} has only {len(text.splitlines())} lines"
    return None


def _parse_why(args):
    """(why dict, None) or (None, refusal text) from --why-class / --why-evidence / --why-ab (each evidence needs `[src: ...]`)."""
    cls = (getattr(args, "why_class", "") or "").strip()
    ev = [x.strip() for x in (getattr(args, "why_evidence", None) or []) if x and x.strip()]
    abs_ = [x.strip() for x in (getattr(args, "why_ab", None) or []) if x and x.strip()]
    if cls not in WHY_CLASSES:
        return None, ("--why-class {noise,off-path,trade-off} is required: noise = an A/B of old vs new build shows "
                      "no difference; off-path = the changed code does not run in the regressed case; "
                      "trade-off = the regression is real and the gain outweighs it")
    if not 1 <= len(ev) <= 3:
        return None, ("one to three --why-evidence \"<plain sentence> [src: <d-id | path | debug-graph id>]\" "
                      "are required")
    out = []
    for x in ev:
        m = re.match(r"^(.*?)\s*\[src:\s*([^\]]+?)\s*\]\s*$", x, re.S)
        if not m or not m.group(1).strip():
            return None, f"--why-evidence needs a sentence ending in [src: <d-id | path | debug-graph id>]: {x!r}"
        text, src = m.group(1).strip(), m.group(2).strip()
        if len(text) < 20:
            return None, f"--why-evidence sentence needs at least 20 characters: {text!r}"
        bad = _src_refusal(src)
        if bad:
            return None, bad
        out.append({"text": text, "src": src})
    why = {"class": cls, "evidence": out}
    if abs_ and cls != "noise":
        return None, f"--why-ab only goes with --why-class noise (got {cls})"
    if cls == "noise" and not any(re.match(r"^\S+\s+\S+$", e["src"]) for e in out):
        return None, ("class noise needs at least one evidence src of the '<path> <exp-id>' form (the A/B experiment), "
                      "not only d-ids")
    rows = []
    for x in abs_:
        m = _WHY_AB_RE.match(x)
        if not m:
            return None, ("--why-ab needs \"<point> <lo>..<hi>% A=<a_req_median> run=<a_run_median>\" "
                          f"(percent interval with the % suffix): {x!r}")
        try:
            lo, hi, ar, rr = float(m.group(2)), float(m.group(3)), float(m.group(4)), float(m.group(5))
        except ValueError:
            return None, f"--why-ab A= and run= must be numbers: {x!r}"
        if lo > hi:
            return None, f"--why-ab interval lo > hi: {x!r}"
        rows.append({"id": m.group(1), "lo_pct": lo, "hi_pct": hi, "a_req_median": ar, "a_run_median": rr,
                     "unit": "tok/s"})
    if rows:
        why["ab"] = rows
    return why, None


def _why_ab_gate(why: dict, before, after, rnd: int):
    """Refusal text or None: class noise needs one --why-ab row per lost-beyond point of the round, and only for those."""
    if why.get("class") != "noise":
        return None
    lost = why_lost(before, after)
    rows = {r["id"]: r for r in why.get("ab") or []}
    miss = [i for i in lost if i not in rows]
    if miss:
        return (f"class noise: round {rnd} lost {', '.join(f'{i} ({lost[i]:+g} pp)' for i in miss)} beyond the "
                f"{WHY_LOST_PP:g}-point cut-off with no A/B row; add --why-ab \"<point> <lo>..<hi>% A=<a> run=<r>\" "
                f"for {', '.join(miss)}")
    for i, r in rows.items():
        if i not in lost:
            return f"{i} is not lost beyond the {WHY_LOST_PP:g}-point cut-off in round {rnd}: drop its --why-ab row"
        if r["hi_pct"] < 0:
            return f"the A/B shows a loss on {i}; class noise does not fit, use trade-off"
    return None


def _rounds_of(fu) -> list:
    return [r for r in fu["rounds"] if isinstance(r, dict)] if isinstance(fu, dict) and isinstance(
        fu.get("rounds"), list) else []


def _next_metric(perf: dict, rounds: list, ext: dict | None = None):
    """D-1/D-6: index into perf['metrics'] of the unvisited metric with the lowest pct on the current
    measurement (tie: perf-targets order); None when every metric is visited. A `none` round does not count
    as visited while the current verdict is a miss."""
    cut = (ext or {}).get("start", 0)   # a user extension re-opens every point from its round
    for i, r in enumerate(rounds):       # a metric rebase resets the visited set (the rebased round included)
        run = r.get("run") if isinstance(r, dict) else None
        if isinstance(run, dict) and run.get("metrics_rebased"):
            cut = max(cut, i + 1)
    visited = {r.get("metric") for r in rounds[cut:]
               if not (r.get("optimize") == "none" and perf["met"] is False)}
    left = [i for i, x in enumerate(perf["metrics"]) if x["id"] not in visited]
    left = [i for i in left if not _phase_full(rounds, _phase(perf["metrics"][i]["id"]), ext)]
    def key(i):
        x = perf["metrics"][i]
        pr = x.get("priority")
        return (pr if pr is not None else float("inf"), x["pct"], i)
    if not left and perf["met"] is False:
        # every point had a round and the stage still misses: offer the unmet points again (capped loop)
        left = [i for i, x in enumerate(perf["metrics"]) if x.get("met") is False
                and not _phase_full(rounds, _phase(x["id"]), ext)]
    return min(left, key=key) if left else None


def _round_gain(r: dict, cur: dict | None):
    """True / False: the run round raised its point's measured value by PERF_MIN_GAIN; None while pending.
    A closed last round without `after` is judged on the current measurement `cur` ({id: metric row})."""
    if r.get("optimize") != "run":
        return False if r.get("optimize") == "next" else None
    run = r.get("run") if isinstance(r.get("run"), dict) else {}
    if run.get("state") in (None, "pending"):
        return None
    mid = r.get("metric")
    b = next((x for x in run.get("before") or [] if isinstance(x, dict) and x.get("id") == mid), None)
    a = next((x for x in run.get("after") or [] if isinstance(x, dict) and x.get("id") == mid), None)
    if a is None and cur is not None:
        a = cur.get(mid)
    if b is None or a is None:
        return False
    return _gain_verdict(b, a)[0]


def _trust_min_runs() -> int:
    try:
        return max(1, int(os.environ.get("LAIATH_PERF_TRUST_MIN_RUNS") or PERF_TRUST_MIN_RUNS))
    except ValueError:
        return PERF_TRUST_MIN_RUNS


def _newest_commit_group(cands: list) -> list:
    """[(record, row)] eligible records -> those at the commit of the newest one, oldest first by timestamp."""
    if not cands:
        return []
    ts = lambda c: str(c[0].get("timestamp") or "")
    commit = max(cands, key=ts)[0].get("commit")
    return sorted([c for c in cands if c[0].get("commit") == commit], key=ts)


def _trust_fields(group: list, bound: float, up: bool, fallback_val) -> dict:
    """Round-side summary of `group` ([(record, row)] at one commit): count, median (+ its pct of `bound`), range and
    the first run flag (heatsoak / invalid / low-n) among its rows. An empty group falls back to the one value
    `fallback_val`. Whether n is enough is judged at read time (`_side_untrusted`), against the current env knob."""
    import statistics
    vals = [float(row["value"]) for _r, row in group] if group else ([float(fallback_val)] if fallback_val is not None else [])
    if not vals:
        return {"n": 0, "median": None, "median_pct": None, "vmin": None, "vmax": None, "flagged": None,
                "wall_filtered": 0, "wall_unknown": 0}
    med = statistics.median(vals)
    flagged = None
    for flag, reason in (("heatsoak", "heatsoak"), ("invalid", "invalid"), ("low_n", "low-n")):
        if any(isinstance((row.get("trust") if isinstance(row, dict) else None), dict) and row["trust"].get(flag)
               for _r, row in group):
            flagged = reason
            break
    pct = round((med / bound if up else bound / med) * 100, 1) if med else 0.0
    wstates = [str(((row.get("wall") if isinstance(row, dict) else None) or {}).get("state") or "unknown")
               for _r, row in group]   # STAB-3c: a row without wall (old log) counts as unknown
    return {"n": len(vals), "median": med, "median_pct": pct, "vmin": min(vals), "vmax": max(vals), "flagged": flagged,
            "wall_filtered": wstates.count("filtered") + wstates.count("retested"),   # v2 logs write retested
            "wall_unknown": wstates.count("unknown") if group else 0}


def _side_n(x: dict) -> int:
    try:
        return int(x.get("n") if x.get("n") is not None else 1)
    except (TypeError, ValueError):
        return 1


def _side_untrusted(x: dict):
    """Reason (one of `_TRUST_REASONS`) a round side is not a trusted median, else None."""
    if x.get("flagged") in _TRUST_REASONS:
        return x["flagged"]
    if _side_n(x) < _trust_min_runs():
        # STAB-3c: reason text only; an INCONCLUSIVE perf-wall record is never an eligible record
        return "wall" if x.get("wall_inc") else "single-run"
    return None


def _side_pct(x: dict):
    return x.get("median_pct") if x.get("median_pct") is not None else x.get("pct")


def _side_range(x: dict):
    try:
        med = float(x.get("median") if x.get("median") is not None else x["measured"])
        lo = float(x["vmin"]) if x.get("vmin") is not None else med
        hi = float(x["vmax"]) if x.get("vmax") is not None else med
    except (KeyError, TypeError, ValueError):
        return None
    return med, lo, hi


def _gain_verdict(b: dict, a: dict):
    """T2: (gain, reason, before_n, after_n). gain is True / False, or None (inconclusive) with a reason of
    `_TRUST_REASONS` when a side is untrusted or the side ranges overlap after the PERF_MIN_GAIN margin."""
    bn, an = _side_n(b), _side_n(a)
    sb, sa = _side_range(b), _side_range(a)
    if sb is None or sa is None:
        return False, None, bn, an
    why = _side_untrusted(b) or _side_untrusted(a)
    if why:
        return None, why, bn, an
    (bm, blo, bhi), (am, alo, ahi) = sb, sa
    if alo > bhi * (1.0 + PERF_MIN_GAIN):
        return True, None, bn, an
    if ahi < blo * (1.0 + PERF_MIN_GAIN):
        return False, None, bn, an
    return None, "overlap", bn, an


def _say_inconclusive(mid, reason, bn, an, sides=()) -> None:
    n = _trust_min_runs()
    wf = sum(int(s.get("wall_filtered") or 0) for s in sides if isinstance(s, dict))
    wu = sum(int(s.get("wall_unknown") or 0) for s in sides if isinstance(s, dict))
    print(f"ROUND-INCONCLUSIVE {mid} reason={reason} before_n={bn} after_n={an} wall_filtered={wf} wall_unknown={wu}\n"
          f"NEXT: run the perf case again (interleave base/head when the box allows) until {n} trusted records "
          f"exist at each commit")


def _plateau(rounds: list, perf: dict | None, ext: dict | None = None) -> bool:
    cur = {x["id"]: x for x in perf["metrics"]} if perf else None
    tail = []
    for r in rounds[(ext or {}).get("start", 0):]:
        g = _round_gain(r, cur)
        if g is not None:
            tail.append(g)
    return len(tail) >= PERF_PLATEAU_ROUNDS and not any(tail[-PERF_PLATEAU_ROUNDS:])


def _loop_state(rounds: list, nxt, perf: dict | None = None, ext: dict | None = None) -> str:
    last = rounds[-1] if rounds else None
    if isinstance(last, dict):
        run = last.get("run")
        if last.get("optimize") == "run" and isinstance(run, dict) and run.get("state") == "pending":
            return "awaiting-run-result"
        if last.get("optimize") in ("declined", "waived") and (ext or {}).get("start", 0) < len(rounds):
            return "stopped"
    if all(_phase_full(rounds, ph, ext) for ph in PERF_PHASE_ROUNDS):
        return "capped"
    if _plateau(rounds, perf, ext):
        return "plateau"
    return "exhausted" if nxt is None else "open"


LOOP_ENDED = ("capped", "plateau", "exhausted", "stopped")
_LOOP_WHY = {"capped": "round cap reached", "plateau": f"{PERF_PLATEAU_ROUNDS} rounds in a row without an end-to-end gain",
             "exhausted": "every perf point had its round", "stopped": "stopped by your answer"}


def _clock_note(clk) -> str:
    """H0: the prefill clock of the measured run, next to the % (measured MHz / ref MHz / factor, or the warning)."""
    if not isinstance(clk, dict):
        return ""
    if clk.get("warn"):
        return (f"; clock: assumed {clk.get('factor') or 0.75:g} (no clock: {clk.get('reason') or 'unknown'}) - "
                "PERF_CLOCK_WARN")
    return (f"; clock: measured {clk.get('median_mhz') or 0:g} MHz / reference {clk.get('ref_mhz') or 0:g} MHz, "
            f"factor {clk.get('factor') or 0:.3f}")


def _wall_note(w) -> str:
    """STAB-3c: the wall state of the point's latest PASS record (perf_wall.parse_summary dict or None)."""
    st = w.get("state") if isinstance(w, dict) else None
    if st in (None, "unknown"):
        return "; wall: unknown (no sensors or old log)"
    if w.get("v") == 2:   # STAB-4c: v2 retest summary (perf_wall.parse_summary keys)
        note = f"; wall: {w.get('low', 0)} low retested ({w.get('recovered', 0)} recovered, " \
               f"{w.get('still_low', 0)} still low: {w.get('power', 0)} power / {w.get('thermal', 0)} thermal / " \
               f"{max(w.get('still_low', 0) - w.get('power', 0) - w.get('thermal', 0), 0)} low)"
        if w.get("sensors") == "none":
            note += f"; sensors none ({w.get('reason', '-')})"
        return note
    return (f"; wall: {st} ({w.get('excluded', 0)} requests excluded: {w.get('power', 0)}p/{w.get('thermal', 0)}t)")


def _exit_report(perf: dict, state: str, child_rel: str, ext: dict | None = None) -> list:
    """EXIT-REPORT lines for the user when the optimization loop ends: per point the % of the penalized roofline,
    the measured value, the roofline value and the target; how to continue; a warning when a target is met.
    The penalty formula is not printed (the agent gives it only when the user asks)."""
    out = []
    for x in perf["metrics"]:
        unit = f" {x['unit']}" if x.get("unit") else ""
        tgt = round(x["min"] / x["bound"] * 100, 1) if x.get("bound") else 0.0
        out.append(f"EXIT-REPORT {x['id']}: {x['pct']:g}% of roofline (measured {x['measured']:.4g}{unit}, roofline "
                   f"{x['bound']:.4g}{unit} with penalty), target {tgt:g}% - {'met' if x['met'] else 'missed'}"
                   f"{_clock_note(x.get('clock'))}{_wall_note(x.get('wall'))}")
    caps = f"{_phase_cap('prefill', ext)} prefill + {_phase_cap('decode', ext)} decode rounds"
    out.append(f"EXIT-REPORT loop ended: {state} ({_LOOP_WHY.get(state, state)}; at most {caps}). Optimization can "
               f"continue on your request: epic.py perf-followup {child_rel} --extend --quote \"<your words>\" "
               "(one more round per phase each time).")
    met = [x["id"] for x in perf["metrics"] if x["met"]]
    if met:
        out.append(f"EXIT-REPORT warning: {', '.join(met)} already meet{'s' if len(met) == 1 else ''} the target; "
                   "further optimization rounds usually bring only small gains.")
    return out


def _offer_text(sid: str, perf: dict, metric: dict, case, k: int, n: int, ext: dict | None = None) -> str:
    m = ", ".join(f"{x['id']} {x['pct']:g}% of roofline" for x in perf["metrics"])
    head = (f"Stage {sid} perf point {metric['id']} (case {case}, round {k}, at most {_phase_cap(_phase(metric['id']), ext)} {_phase(metric['id'])} rounds, {n} points; stage "
            f"{'met' if perf['met'] else 'missed'}: {m}). The profiling report ranks this point's hotspots. "
            "Run kernel-perf-optimization on the top hotspot in this session (run; the perf cases are then "
            "re-measured and the next point is profiled on the updated tree; the run answer is the request for the "
            "kernel_optimizer workflow, no separate confirmation), go on to the next point without optimizing this one "
            "(next), ")
    if perf["met"]:
        return head + "or stop the optimization loop (skip)?"
    return head + ("waive the shortfall and stop (waive), or stop the optimization loop (skip)? "
                   "The stage cannot exit until you answer.")


def _decision_record(did: str):
    """The standing decision dict of the decide.py ledger (CLAUDE_PROJECT_DIR or this checkout) with this lower-cased d-id, else None."""
    lp = os.path.join(_proj_base(), ".laiath", ".option-pipeline", "ledger.jsonl")
    try:
        with open(lp, "r", encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                try:
                    d = json.loads(ln).get("decision")
                except ValueError:
                    continue
                if isinstance(d, dict) and str(d.get("id", "")).lower() == did and not d.get("superseded_by"):
                    return d
    except OSError:
        pass
    return None


def _decision_recorded(did: str) -> bool:
    """True when the decide.py ledger holds a standing record with this d-id."""
    return _decision_record(did) is not None


def cmd_perf_followup(args) -> int:
    def refuse(msg: str, code: int = 1) -> int:
        print(f"epic perf-followup: {msg}", file=sys.stderr)
        return code

    root = repo_root()
    ctx = _session_ctx(args.child, root, "perf-followup")
    if ctx is None:
        return 1
    path = ctx.mode == "path"
    child, h, sid = ctx.task, ctx.h, ctx.sid
    pdir = ctx.perf_dir if path else None
    if path:
        if ctx.idx is None:
            return refuse("every path session is finished (PATH-DONE): no perf entry is pending")
        if ctx.session != "perf":
            return refuse(f"the cursor session {sid}/{ctx.session} is not a perf session")
        e = ctx.entry
    else:
        if not str(h.get("schema", "")).endswith("/v2"):
            return refuse("handoff is not v2")
        if ctx.session != "perf":
            return refuse("task is not a perf session")
        e = next((x for x in h["stages"] if x["stage"] == sid and x.get("session") == "perf"), None)
    if e is None or e.get("status") in DONE:
        return refuse(f"the {sid}/perf entry is not pending")
    opt = args.optimize
    if (opt in ("declined", "waived") or (opt in ("run", "next") and not args.decision)
            or (args.accept_regression and not args.decision)
            or args.extend or args.accept_rebase) \
            and os.environ.get("LAIATH_HEADLESS_GOAL") == "1":
        return refuse("the offer answer is user-only and refused in a headless run (LAIATH_HEADLESS_GOAL=1); "
                      "the user answers in an interactive session", 6)
    quote, reason = (args.quote or "").strip(), (args.reason or "").strip()
    if args.amend_why:
        if args.optimize or args.run_result or args.accept_regression or args.extend or args.accept_rebase:
            return refuse("--amend-why cannot be combined with another perf-followup action")
        pp = e.get("perf") if isinstance(e.get("perf"), dict) else {}
        frounds = _rounds_of(pp.get("followup"))
        n = args.round
        if not (1 <= n <= len(frounds)):
            return refuse(f"--round {n}: this entry has rounds 1..{len(frounds)}")
        ra = (frounds[n - 1].get("run") or {}).get("regression_accepted") if isinstance(
            frounds[n - 1].get("run"), dict) else None
        if not isinstance(ra, dict):
            return refuse(f"round {n} is not an accepted regression: nothing to amend")
        run_n = frounds[n - 1]["run"]
        sup, did = args.supersede_why, (args.decision or "").strip().lower()
        if ra.get("user_quote") and not ra.get("decision"):
            return refuse(f"round {n} was accepted by a user quote: its reason is the user's own words, not amendable")
        if did and not sup:
            return refuse("--decision on --amend-why only names a supersede: add --supersede-why")
        if sup:
            if not isinstance(ra.get("why"), dict):
                return refuse(f"round {n} has no why: nothing to supersede")
            if not did:
                return refuse("--supersede-why needs --decision <d-id> (a recorded decision naming the round)")
            rec = _decision_record(did)
            if rec is None:
                return refuse(f"--decision {did}: no such record in the decision ledger")
            toks = re.findall(r"[a-z0-9]+", str(rec.get("subject", "")).lower())
            if "round" not in toks or str(n) not in toks:
                return refuse(f"--decision {did}: its subject must name the word 'round' and the round number {n}")
        elif isinstance(ra.get("why"), dict):
            return refuse(f"round {n} already has a why: replacing it needs --supersede-why --decision <d-id>")
        why, bad = _parse_why(args)
        if bad:
            return refuse(bad)
        bad = _why_ab_gate(why, run_n.get("before"), run_n.get("after"), n)
        if bad:
            return refuse(bad)
        why["provenance"] = "backfilled " + now()[:10]
        if sup:
            ra.setdefault("why_history", []).append(dict(ra["why"], superseded_at=now(), superseded_by=did))
        ra["why"] = why
        write_json(ctx.hp, h)
        print(f"epic perf-followup: recorded {sid}/perf round {n} regression_accepted.why ({why['class']})")
        return 0
    if args.run_result or args.accept_regression or args.accept_rebase:
        if args.accept_rebase and (args.run_result or args.accept_regression):
            return refuse("--accept-rebase cannot be combined with --run-result or --accept-regression")
        # the measurement of an optimized kernel is stale until re-run, so no verdict is required here
        pp = e.get("perf") if isinstance(e.get("perf"), dict) else {}
        fu = pp.get("followup")
        frounds = _rounds_of(fu)
        run = frounds[-1].get("run") if frounds and frounds[-1].get("optimize") == "run" else None
        if not isinstance(run, dict):
            return refuse("no optimize=run answer is recorded for this entry")
        st = run.get("state")
        if args.accept_rebase:
            if st not in ("integrated", "reverted"):
                return refuse("--accept-rebase needs run.state integrated or reverted")
            if not quote:
                return refuse("--quote (the user's words) is required for --accept-rebase")
            run["metrics_rebased"] = {"user_quote": quote, "at": now()}
            msg = f"recorded {sid}/perf metrics rebased"
        elif args.accept_regression:
            def _accept_gate(why):
                """The A/B gate of class noise on the round's before and its after (the round's, else the current measurement)."""
                if why.get("class") != "noise":
                    return None
                aft = run.get("after")
                if not isinstance(aft, list):
                    pv, _ = _perf_verdict(child, root, pdir)
                    if pv is None:
                        return "class noise: cannot read the current perf measurement to find the lost points"
                    aft = [{"id": x["id"], "pct": x["pct"]} for x in pv["metrics"]]
                return _why_ab_gate(why, run.get("before"), aft, len(frounds))
            if st != "integrated":
                return refuse("--accept-regression needs run.state integrated")
            did = (args.decision or "").strip().lower()
            if bool(quote) == bool(did):
                return refuse("exactly one of --quote (the user's own words) or --decision <d-id> (a decide.py "
                              "record) is required for --accept-regression")
            if did:
                if not _decision_recorded(did):
                    return refuse(f"--decision {did}: no such record in the decision ledger; record it first with "
                                  f"python .laiath/scripts/decide.py record --id {did} --subject \"keep the "
                                  "regressing perf round?\" --alt keep:<slug>:R1 --alt revert:<slug>:R0 --chosen "
                                  "<keep|revert> --tier T1 --reason \"...\" --revisit-trigger \"...\" "
                                  "--pipeline-ref <pr-id>; then add --why-class and 1-3 --why-evidence; class noise also "
                                  "needs one --why-ab \"<point> <lo>..<hi>% A=<a_req_median> run=<a_run_median>\" per "
                                  "point lost beyond 0.5 pp; --amend-why over an existing why needs "
                                  "--supersede-why --decision <d-id>")
                why, bad = _parse_why(args)
                if bad:
                    return refuse("--accept-regression --decision needs the reason in plain terms: " + bad)
                bad = _accept_gate(why)
                if bad:
                    return refuse(bad)
                why["provenance"] = "recorded"
                run["regression_accepted"] = {"decision": did, "at": now(), "why": why}
            else:
                ra_new = {"user_quote": quote, "at": now()}
                if args.why_class or args.why_evidence or args.why_ab:
                    why, bad = _parse_why(args)
                    if bad:
                        return refuse("--accept-regression --quote with a reason: " + bad)
                    bad = _accept_gate(why)
                    if bad:
                        return refuse(bad)
                    why["provenance"] = "recorded"
                    ra_new["why"] = why
                run["regression_accepted"] = ra_new
            msg = f"recorded {sid}/perf regression accepted"
        else:
            rr, commit = args.run_result, (args.commit or "").strip()
            if (st, rr) == ("pending", "integrated"):
                if not commit:
                    return refuse("--commit is required for --run-result integrated")
            elif (st, rr) == ("pending", "not-integrated"):
                if len(reason) < 15:
                    return refuse("--reason of at least 15 characters is required for --run-result not-integrated")
                cp = _git_cp(root, "status", "--porcelain", "--", "laiath/")
                if cp is None or cp.returncode != 0:
                    return refuse("cannot read git status of laiath/")
                if cp.stdout.strip():
                    return refuse("--run-result not-integrated is refused while laiath/ has uncommitted changes; "
                                  "restore the tree first")
            elif (st, rr) == ("integrated", "reverted"):
                if not commit or len(reason) < 15:
                    return refuse("--commit and a --reason of at least 15 characters are required for "
                                  "--run-result reverted")
            else:
                return refuse(f"invalid transition: run.state {st} -> {rr}")
            run.update(state=rr, commit=commit or None, reason=reason or None, result_at=now())
            if rr == "reverted":
                run["regression_accepted"] = None
            msg = f"recorded {sid}/perf run {rr}"
        write_json(ctx.hp, h)
        print(f"epic perf-followup: {msg}")
        return 0
    perf, short = _perf_verdict(child, root, pdir)
    if perf is None:
        for line in short:
            print(f"epic perf-followup: refused, {line}", file=sys.stderr)
        return 1
    metrics = perf["metrics"]
    pp = e["perf"] if isinstance(e.get("perf"), dict) else {}
    fu0 = pp.get("followup") if isinstance(pp.get("followup"), dict) else {}
    rounds = _rounds_of(fu0)
    ext = _ext_of(fu0)
    last = rounds[-1] if rounds else None
    lrun = last.get("run") if last else None
    nxt = _next_metric(perf, rounds, ext)
    state = _loop_state(rounds, nxt, perf, ext)
    blocked = None
    if state in ("open", "exhausted", "capped", "plateau") and isinstance(last, dict) and last.get("optimize") == "run" and isinstance(lrun, dict) and lrun.get("after") is None:
        blocked = _round_close(root, child, perf, lrun, s0=_s0_before(rounds), metric=last.get("metric"))[0]
        if blocked:
            state = "blocked"
    run_logs = tuple(args.run_log or ())
    allow_un = (args.allow_unmeasured or "").strip()
    if args.close:
        if not (isinstance(last, dict) and last.get("optimize") == "run" and isinstance(lrun, dict)):
            return refuse("--close: the last round is not an optimize=run round\n"
                          f"NEXT: epic.py perf-followup {rel(root, child)}")
        if lrun.get("after") is not None:
            return refuse(f"--close: round {len(rounds)} is already closed (after is recorded)\n"
                          f"NEXT: epic.py perf-followup {rel(root, child)}")
        why, after = _round_close(root, child, perf, lrun, None, run_logs, allow_un, s0=_s0_before(rounds),
                                    metric=last.get("metric"))
        if why:
            return refuse(why)
        lrun["after"] = after
        pp["followup"] = dict(fu0, rounds=rounds)
        e["perf"] = pp
        write_json(ctx.hp, h)
        print(f"epic perf-followup: closed {sid}/perf round {len(rounds)} on its runs ("
              + ", ".join(f"{x['id']}={'unmeasured' if x.get('unmeasured') else format(x['pct'], 'g') + '%'}"
                          for x in after) + ")")
        return 0
    if args.metric and not (opt == "run" and args.commit):
        return refuse("--metric only goes with --optimize run --commit <sha> (a retroactive round)\n"
                      f"NEXT: epic.py perf-followup {rel(root, child)} --optimize run --commit <sha> --metric <id> ...")
    if args.extend:
        if state not in LOOP_ENDED:
            return refuse(f"--extend re-opens a finished loop; this loop is {state}")
        if not quote:
            return refuse("--quote (the user's words) is required for --extend")
        fu0 = dict(fu0, rounds=rounds)
        fu0.setdefault("extensions", []).append({"at": now(), "user_quote": quote, "from_round": len(rounds)})
        pp["followup"] = fu0
        e["perf"] = pp
        write_json(ctx.hp, h)
        n = _ext_of(fu0)["n"]
        print(f"epic perf-followup: recorded {sid}/perf extension {n}: one more round per phase "
              f"(prefill {_phase_cap('prefill', _ext_of(fu0))}, decode {_phase_cap('decode', _ext_of(fu0))}); "
              f"run perf-followup {rel(root, child)} for the next point")
        return 0
    if opt is None:
        verdict = " ".join(f"{x['id']}={x['pct']:g}%" for x in metrics)
        offered = ",".join(dict.fromkeys(str(r.get("metric")) for r in rounds)) or "none"
        k = len(rounds) + 1 if state == "open" else len(rounds)
        print(f"PERF-VERDICT met={'true' if perf['met'] else 'false'} {verdict}")
        print(f"PERF-LOOP round={k} cap={sum(_phase_cap(ph, ext) for ph in PERF_PHASE_ROUNDS)} "
              f"metrics={len(metrics)} offered={offered} state={state}"
              + (f" why={blocked.splitlines()[0]}" if blocked else ""))
        for ln in (blocked or "").splitlines()[1:]:
            print(ln)
        if state == "open":
            x, ev = metrics[nxt], perf["evidence"][nxt]
            mctx = x.get("ctx")
            print(f"PROFILE-TARGET metric={x['id']} ctx={'-' if mctx is None else mctx} case={ev['case']} "
                  f"pct={x['pct']:g} testset={rel(root, child)}/validation-testset.yaml")
            print(f"HOTSPOT-TABLE: {rel(root, ctx.perf_dir)}/perf-hotspots-{x['id']}.md")
            print(f"OFFER: {_offer_text(sid, perf, x, ev['case'], k, len(metrics), ext)}")
        elif state in LOOP_ENDED:
            for line in _exit_report(perf, state, rel(root, child), ext):
                print(line)
        return 0
    odid = (args.decision or "").strip().lower()
    if opt in ("declined", "waived"):
        if not quote or odid:
            return refuse(f"--quote (the user's own words, no --decision) is required for --optimize {opt}")
    elif opt in ("run", "next"):
        if bool(quote) == bool(odid):
            return refuse(f"exactly one of --quote (the user's own words) or --decision <d-id> (a decide.py record "
                          f"of this session: the OFFER decided with /laiath:auto-decide) is required for --optimize {opt}")
        if odid and not _decision_recorded(odid):
            return refuse(f"--decision {odid}: no such record in the decision ledger; record it first with "
                          f"python .laiath/scripts/decide.py record --id {odid} ...")
    if opt == "none":
        if len(reason) < 15:
            return refuse("--reason of at least 15 characters is required for --optimize none")
        if not perf["met"]:
            return refuse("--optimize none is refused when the perf target is missed")
    if opt == "waived" and perf["met"]:
        return refuse("--optimize waived is refused when the perf target is met")
    retro = opt == "run" and bool(args.commit)
    retro_sha, retro_before = None, None
    if retro:
        nx = f"epic.py perf-followup {rel(root, child)} --optimize run --decision <d-id> --commit <sha> --metric <id> --table <path>"
        if not odid:
            return refuse(f"a retroactive round needs --decision <d-id>, not --quote\nNEXT: {nx}")
        if not args.metric:
            return refuse(f"--metric is required with --commit (a retroactive round names what it optimized)\nNEXT: {nx}")
        if args.metric not in {x["id"] for x in metrics}:
            return refuse(f"--metric {args.metric} is not a perf-targets.yaml id "
                          f"({', '.join(x['id'] for x in metrics)})\nNEXT: {nx}")
        cp = _git_cp(root, "rev-parse", "--verify", "--quiet", args.commit + "^{commit}")
        if cp is None or cp.returncode != 0:
            return refuse(f"--commit {args.commit} does not resolve in git\nNEXT: {nx}")
        retro_sha = cp.stdout.strip()
        cp = _git_cp(root, "merge-base", "--is-ancestor", retro_sha, "HEAD")
        if cp is None or cp.returncode != 0:
            return refuse(f"--commit {args.commit} is not an ancestor of HEAD\nNEXT: {nx}")
        if isinstance(last, dict) and last.get("optimize") == "run" and isinstance(lrun, dict):
            pc = lrun.get("commit")
            cpp = _git_cp(root, "rev-parse", "--verify", "--quiet", str(pc) + "^{commit}") if pc else None
            if cpp is None or cpp.returncode != 0:
                return refuse(f"the previous run round has no resolvable commit ({pc}): record its --run-result first\n"
                              f"NEXT: epic.py perf-followup {rel(root, child)} --run-result integrated|not-integrated --commit <sha>")
            prev_sha = cpp.stdout.strip()
            if prev_sha == retro_sha or not _contains(root, prev_sha, retro_sha):
                return refuse(f"--commit {args.commit} does not strictly descend from the previous round commit "
                              f"{str(pc)[:9]}\nNEXT: {nx}")
            if lrun.get("after") is None:
                why, after = _round_close(root, child, perf, lrun, retro_sha, run_logs, allow_un, s0=_s0_before(rounds),
                                            metric=last.get("metric"))
                if why:
                    return refuse(why)
                lrun["after"] = after
            retro_before = [dict(x) for x in lrun["after"] if isinstance(x, dict)]
        else:
            nr = next((r for r in reversed(rounds) if isinstance(r, dict) and r.get("optimize") == "run"
                       and isinstance(r.get("run"), dict) and r["run"].get("commit")), None)
            if nr is not None:
                pc = nr["run"]["commit"]
                cpp = _git_cp(root, "rev-parse", "--verify", "--quiet", str(pc) + "^{commit}")
                if cpp is not None and cpp.returncode == 0:
                    prev_sha = cpp.stdout.strip()
                    if prev_sha == retro_sha or not _contains(root, prev_sha, retro_sha):
                        return refuse(f"--commit {args.commit} does not strictly descend from the previous round commit "
                                      f"{str(pc)[:9]}\nNEXT: {nx}")
    # target round: replace an open stop answer or a pending run, else a new round on the next point
    replace = not retro and isinstance(last, dict) and ((last.get("optimize") in ("declined", "waived")
                                           and ext["start"] < len(rounds)) or (
        last.get("optimize") == "run" and isinstance(lrun, dict) and lrun.get("state") == "pending"))
    if replace:
        mi = next((i for i, x in enumerate(metrics) if x["id"] == last.get("metric")), None)
        if mi is None:
            return refuse(f"the open round's metric {last.get('metric')} is not in perf-targets.yaml")
    elif retro:
        mi = next(i for i, x in enumerate(metrics) if x["id"] == args.metric)
    else:
        if state in ("capped", "plateau"):
            return refuse(f"the optimization loop is finished ({state}: at most {_phase_cap('prefill', ext)} prefill and {_phase_cap('decode', ext)} decode rounds, or "
                          f"{PERF_PLATEAU_ROUNDS} consecutive rounds without an end-to-end gain); "
                          "the user may continue with --extend")
        mi = nxt
        if mi is None:
            return refuse("every perf point already had a round")
        if isinstance(last, dict) and last.get("optimize") == "run" and isinstance(lrun, dict):
            if lrun.get("after") is None:
                why, after = _round_close(root, child, perf, lrun, None, run_logs, allow_un, s0=_s0_before(rounds),
                                    metric=last.get("metric"))
                if why:
                    return refuse(why)
                lrun["after"] = after
    mid = metrics[mi]["id"]
    table_rel = None
    if args.table or opt not in ("next", "declined", "waived"):
        tp = Path(args.table) if args.table else None
        if tp is not None and not tp.is_absolute():
            tp = root / tp
        if tp is not None and tp.name != f"perf-hotspots-{mid}.md":
            return refuse(f"--table must be named perf-hotspots-{mid}.md for this round's point {mid}")
        if path and tp is not None and tp.resolve().parent != ctx.perf_dir.resolve():
            return refuse(f"--table must be inside {rel(root, ctx.perf_dir)} (the {sid} perf files)")
        try:
            ok = tp is not None and tp.is_file() and "Ranked Hotspot Table" in tp.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            ok = False
        if not ok:
            return refuse("--table must be an existing profiling report containing 'Ranked Hotspot Table'")
        try:
            table_rel = rel(root, tp)
        except ValueError:
            return refuse("--table must be a file inside the repo root")
    block = {"metric": mid, "case": perf["evidence"][mi]["case"], "profiled": table_rel is not None,
             "table": table_rel, "optimize": opt, "user_quote": quote or None, "decision": odid or None, "reason": reason or None,
             "met": perf["met"], "at": now()}
    if opt == "run":
        block["run"] = {"state": "pending",
                        "before": [{"id": x["id"], "measured": x["measured"], "pct": x["pct"],
                                    **{k: x.get(k) for k in ("n", "median", "median_pct", "vmin", "vmax", "flagged")}}
                                   for x in metrics],
                        "commit": None, "reason": None, "result_at": None, "after": None,
                        "regression_accepted": None}
        if retro:
            block["run"].update(before=retro_before if retro_before is not None else block["run"]["before"],
                                state="integrated", commit=retro_sha, result_at=now(), retro_opened_at=now())
    if replace:
        rounds[-1] = block
    else:
        rounds.append(block)
    pp["followup"] = dict(fu0, rounds=rounds)
    e["perf"] = pp
    write_json(ctx.hp, h)
    print(f"epic perf-followup: recorded {sid}/perf metric={mid} round={len(rounds)} optimize={opt}")
    return 0


def cmd_waive(args) -> int:
    root = repo_root()
    ctx = _session_ctx(args.child, root, "waive")
    if ctx is None:
        return 1
    h = ctx.h
    if ctx.mode == "path":
        if not args.stage:
            print("epic waive: path mode needs --stage S<n> (the stage whose completed perf entry is waived)",
                  file=sys.stderr)
            return 1
        stage, session = args.stage, "perf"
    else:
        stage, session = ctx.sid, ctx.session
    e = next((x for x in h["stages"] if x["stage"] == stage and x.get("session") == session), None)
    perf = e.get("perf") if e else None
    if not (ctx.v2 and session == "perf" and e is not None
            and e.get("status") in DONE and isinstance(perf, dict) and perf.get("met") is False):
        print("epic waive: only a completed perf entry whose perf.met is false can be waived", file=sys.stderr)
        return 1
    quote = (args.quote or "").strip()
    if not quote:
        print("epic waive: --quote (the user's words) is required", file=sys.stderr)
        return 1
    perf["waiver"] = {"by": args.by, "at": now(), "user_quote": quote}
    write_json(ctx.hp, h)
    print(f"epic waive: recorded for {e['stage']}/perf")
    return 0


# --------------------------------------------------------------------------- show / context

def cmd_show(args) -> int:
    root = repo_root()
    parent = resolve_task(args.parent, root)
    if (parent / PATH_HANDOFF).is_file():
        h = read_json(parent / PATH_HANDOFF)
        print(f"path {h.get('task')} roadmap_confirmed={h.get('roadmap_confirmed')} selection={h.get('selection')}")
        for e in h.get("stages", []):
            what = f"skip: {e['skip'].get('reason')}" if isinstance(e.get("skip"), dict) else e.get("task")
            print(f"  {e['stage']} {e.get('session') or '-':7} {e['status']:9} {what} commit={e.get('commit') or '-'}")
            pf = e.get("perf") if isinstance(e.get("perf"), dict) else None
            if pf is not None and pf.get("met") is False:
                print(f"    perf unmet (met=false, waiver={'yes' if isinstance(pf.get('waiver'), dict) else 'no'})")
            for lim in e.get("known_limits") or []:
                print(f"    known limit: {lim}")
        return 0
    h = load_handoff(parent)
    print(f"epic {h.get('epic')} roadmap_confirmed={h.get('roadmap_confirmed')}")
    for e in h.get("stages", []):
        task = e["task"] if e["task"] is not None else ("skipped" if e["status"] == "skipped" else "pending (skip)")
        print(f"  {e['stage']} {e.get('session') or '-':7} {e['status']:9} {task} commit={e['commit'] or '-'} "
              f"rows_changed={len(e['capability_rows_changed'])} smoke_rerun={e['smoke_rerun']['result']}")
    return 0


def render_stage_context(task_dir) -> str:
    """Handoff entries of the stage's depends_on stages plus the stage prd; '' for a non-stage task."""
    try:
        child = Path(task_dir)
        td = read_json(child / "task.json")
        sid = (td.get("meta") or {}).get("stage_id")
        if not td.get("parent") or not sid:
            return ""
        parent = child.parent / td["parent"]
        h = read_json(handoff_path(parent))
        roadmap = roadmap_of(read_json(parent / "scope" / "scope.json"))
        deps = next((s.get("depends_on") or [] for s in roadmap if s.get("id") == sid), [])
        entries = [e for e in h.get("stages", []) if e.get("stage") in deps]
        session = (td.get("meta") or {}).get("session")
        if str(h.get("schema", "")).endswith("/v2") and session in SESSIONS:
            stages = h.get("stages", [])
            if session == "perf":
                entries = [e for e in stages if e.get("stage") == sid and e.get("session") == "quality"]
            else:
                ids = [e.get("stage") for e in stages]
                prev = ids[ids.index(sid) - 1] if sid in ids and ids.index(sid) > 0 else None
                entries = [e for e in stages if prev is not None and e.get("stage") == prev
                           and e.get("stage") != sid]
        prd = child / "prd.md"
        try:
            bc = (td.get("meta") or {}).get("base_commit")
            base_line = [f"base_commit: {bc}", ""] if isinstance(bc, str) and bc else []
        except Exception:
            base_line = []
        try:
            ts = (td.get("meta") or {}).get("epic_tests")
            if isinstance(ts, dict):
                base_line = base_line + [_test_scope_text(ts), ""]
        except Exception:
            pass
        scope = read_json(parent / "scope" / "scope.json")
        try:
            summ = ["Analysis summary:", summary_context(parent, sid, scope), ""]
        except Exception:
            summ = []
        prd_text = prd.read_text(encoding="utf-8") if prd.is_file() else "(missing)"
        dm = derived_decode_min(child)
        if dm is not None:
            prd_text = prd_text.replace(f"decode_min_tok_s: {PERF_POINTER}", f"decode_min_tok_s: {dm:g}")
        import task_types
        head = ([f"HEADLESS: do not run this stage child; run python ./.laiath/scripts/epic.py merge {child.name} "
                 f"(it switches the current task to {parent.name}) and continue the flow there.", ""]
                if task_types.headless() else [])
        parts = head + [f"Stage {sid} of epic {parent.name}", ""] + base_line + summ + ["Earlier stage handoff:",
                 json.dumps(entries, indent=2, ensure_ascii=False) if entries else "(none)", "",
                 "Stage prd:", prd_text]
        return "\n".join(parts)
    except Exception:
        return ""


def cmd_context(args) -> int:
    """In-session stage context: S6 lines, session flow, stage render. Writes nothing."""
    root = repo_root()
    try:
        ctx = _session_ctx(args.child, root, "context")
    except ValueError:
        print(f"epic context: stage context could not be rendered for {args.child}", file=sys.stderr)
        return 4
    if ctx is None:
        return 1
    import stage_io
    if ctx.mode == "path":
        rows = stage_io.check_stage("S6p", ctx.task)
        lines = [stage_io.format_line(r) for r in rows]
        if any(not r[3] for r in rows):
            print("\n".join(lines))
            return 3
        if ctx.idx is None:
            print("\n".join(lines + ["PATH-DONE"]))
            return 0
        tag = f"{ctx.sid} {ctx.session}"
        try:
            prd = (ctx.task / PATH_PRD).read_text(encoding="utf-8")
        except OSError:
            print(f"epic context: {PATH_PRD} missing", file=sys.stderr)
            return 4
        parts = re.split(r"^(## S\d+ (?:quality|perf))$", prd, flags=re.M)
        sec = next((parts[i] + parts[i + 1] for i in range(1, len(parts) - 1, 2) if parts[i] == f"## {tag}"), None)
        if sec is None:
            print(f"epic context: {PATH_PRD} has no section for {tag}", file=sys.stderr)
            return 4
        print("\n".join(lines + [f"PATH-SESSION {ctx.sid}/{ctx.session}", "", sec.rstrip("\n")]))
        return 0
    child = ctx.task
    td = read_json(child / "task.json")
    sid = ctx.sid
    fail = f"epic context: stage context could not be rendered for {args.child}"
    # render first: the S6 checks read the same parent scope/handoff, so an unreadable one would
    # otherwise show up as a false missing consume (exit 3) instead of exit 4 (RT-3)
    text = render_stage_context(child)
    if not text:
        print(fail, file=sys.stderr)
        return 4
    try:
        rows = stage_io.check_stage("S6", child)
    except Exception:
        print(fail, file=sys.stderr)
        return 4
    lines = [stage_io.format_line(r) for r in rows]
    if any(not r[3] for r in rows):
        print("\n".join(lines))
        return 3
    session = (td.get("meta") or {}).get("session") or "quality"
    flow = ["Stage session flow:",
            "scope (stage-projection: components = feature modules, or the stage capabilities for a model stage)",
            f"plan L1 (plan agent stage mode, session {session})",
            "implement per WP",
            "Build+ULT",
            "validate tier0 -> tier1 -> tier2",
            "check gate"]
    if session == "perf":
        flow.append(f"perf loop (per point): epic.py perf-followup {args.child} -> profiling (PROFILE-TARGET point) -> "
                    f"relay OFFER -> record the answer; run: kernel-perf-optimization (AGENTS.md hand-off duty) -> "
                    f"kernel-design-impl review + R2R -> commit -> --run-result -> Build+ULT -> run {args.child} "
                    f"--stale -> next round; after the last optimization: check gate")
    flow.append(f"epic.py stage-exit {args.child} --commit <sha>")
    flow.append("PR: after stage-exit succeeds, main pushes and opens the PR without asking (an epic session PR is pre-authorized); the body states this session's total elapsed time "
                "and cost from the harness monitor (`/api/state` -> `epic.rows[epic.focus]` `duration_s`, `cost_usd`, "
                "`cost_missing`; plus `epic.total` `duration_s` / `cost_usd` for the epic so far) and the snapshot time; "
                "`epic.py stage-exit` already rendered the finish page to `<session task>/monitor-final/index.html` and zipped it to "
                "`<session task>/monitor-final/monitor-final.zip` (a failed render is a stderr warning, never blocks); add one PR-body line "
                "`Harness monitor finish page: <path> (<size>); GitHub cannot attach html via gh, drag the zip into a PR comment to share.`")
    print("\n".join(lines + flow + ["", text]))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="epic.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("confirm")
    p.add_argument("parent")
    p.add_argument("--by", required=True, choices=["user"])
    p.add_argument("--mode", choices=["epic", "scope"], default=None,
                   help="the user's mode answer (stored only when given)")
    p.set_defaults(fn=cmd_confirm)
    p = sub.add_parser("create")
    p.add_argument("parent")
    p.add_argument("--assignee")
    p.add_argument("--refresh-shared", action="store_true")
    p.add_argument("--supersede", action="store_true",
                   help="replace the created stages after a scope change (needs a re-confirmed roadmap; old entries kept as superseded)")
    p.set_defaults(fn=cmd_create)
    p = sub.add_parser("merge")
    p.add_argument("task")
    p.set_defaults(fn=cmd_merge)
    p = sub.add_parser("path-start")
    p.add_argument("task")
    p.add_argument("--rebuild", action="store_true",
                   help="after a scope revision: rebuild the unfinished entries (interactive: needs a re-confirmed roadmap)")
    p.set_defaults(fn=cmd_path_start)
    p = sub.add_parser("seed-caps")
    p.add_argument("parent")
    p.add_argument("--model")
    p.add_argument("--arch")
    p.set_defaults(fn=cmd_seed_caps)
    p = sub.add_parser("summary")
    p.add_argument("parent")
    p.add_argument("--check", action="store_true")
    p.set_defaults(fn=cmd_summary)
    p = sub.add_parser("stage-exit")
    p.add_argument("child")
    p.add_argument("--commit", required=True)
    p.add_argument("--row", action="append", metavar="CAP=STATE")
    p.add_argument("--known-limit", action="append")
    p.add_argument("--smoke-case", action="append")
    p.set_defaults(fn=cmd_stage_exit)
    p = sub.add_parser("prompts")
    p.add_argument("parent")
    p.set_defaults(fn=cmd_prompts)
    p = sub.add_parser("context")
    p.add_argument("child")
    p.set_defaults(fn=cmd_context)
    p = sub.add_parser("waive")
    p.add_argument("child")
    p.add_argument("--quote", default="")
    p.add_argument("--by", default="user", choices=["user"])
    p.add_argument("--stage", default="", help="path mode: the stage S<n> whose perf entry is waived")
    p.set_defaults(fn=cmd_waive)
    p = sub.add_parser("perf-followup")
    p.add_argument("child")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--optimize", choices=list(OPTIMIZE))
    g.add_argument("--run-result", choices=["integrated", "not-integrated", "reverted"])
    g.add_argument("--accept-regression", action="store_true")
    g.add_argument("--extend", action="store_true", help="user request: re-open a finished loop, +1 round per phase")
    g.add_argument("--accept-rebase", action="store_true")
    g.add_argument("--close", action="store_true",
                   help="close the last run round on the runs inside its window [its commit, open)")
    p.add_argument("--run-log", action="append", default=[], metavar="ARTIFACT",
                   help="close: pick the record whose artifact basename this is (repeatable)")
    p.add_argument("--allow-unmeasured", default="", metavar="REASON",
                   help="close: a metric with no record in the window becomes an unmeasured point (reason >= 15 chars)")
    p.add_argument("--metric", default="", help="--optimize run --commit: the perf-targets id the retroactive round optimized")
    p.add_argument("--commit", default="")
    p.add_argument("--table", default="")
    p.add_argument("--quote", default="")
    p.add_argument("--decision", default="", help="--accept-regression: a decide.py record id (alternative to --quote)")
    p.add_argument("--reason", default="")
    p.add_argument("--why-class", default="", choices=[""] + list(WHY_CLASSES),
                   help="--accept-regression --decision / --amend-why: noise | off-path | trade-off")
    p.add_argument("--why-evidence", action="append", default=[],
                   help="plain sentence ending in [src: <d-id | path | debug-graph id>]; repeat 1-3 times")
    p.add_argument("--why-ab", action="append", default=[],
                   help="class noise: \"<point> <lo>..<hi>%% A=<a_req_median> run=<a_run_median>\" per lost-beyond point; repeatable")
    p.add_argument("--supersede-why", action="store_true",
                   help="--amend-why: replace an existing why (needs --decision naming the round); the old one goes to why_history")
    p.add_argument("--amend-why", action="store_true",
                   help="backfill regression_accepted.why of an already accepted round (needs --round)")
    p.add_argument("--round", type=int, default=0)
    p.set_defaults(fn=cmd_perf_followup)
    p = sub.add_parser("show")
    p.add_argument("parent")
    p.set_defaults(fn=cmd_show)
    p = sub.add_parser("validate")
    p.add_argument("parent")
    p.set_defaults(fn=cmd_validate)
    p = sub.add_parser("validate-plan")
    p.add_argument("plan", help="epic-plan.json file or the parent task")
    p.add_argument("--enrich", action="store_true", help="write the computed keys into the plan file")
    p.add_argument("--max-sessions", type=int, default=None)
    p.set_defaults(fn=cmd_validate_plan)
    p = sub.add_parser("tests")
    p.add_argument("parent", nargs="?")
    p.add_argument("--json", action="store_true")
    p.add_argument("--write", action="store_true")
    p.add_argument("--final", action="store_true")
    p.add_argument("--plan")
    p.add_argument("--sessions")
    p.add_argument("--out")
    p.set_defaults(fn=cmd_tests)
    p = sub.add_parser("attach")
    p.add_argument("task")
    p.add_argument("--plan", required=True)
    p.add_argument("--k", type=int, required=True)
    p.set_defaults(fn=cmd_attach)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
