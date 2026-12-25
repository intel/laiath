#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Epic stage test scope: epic-plan.json validator, mandatory set, enrich, test-state JSON, final holder selector.

Stdlib only at import time and on the validate/enrich path (an external caller runs `epic.py validate-plan` with no third-party
module); `yaml` is imported lazily, only where a holder testset is read (tests_state, final_selection).
Plan format `laiath.epic-plan/v1`, status format `laiath.epic-tests/v1`: task 11-17-epic-stage-test-scope plan.md §2-§5.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import acceptance_catalog

PLAN_SCHEMA = "laiath.epic-plan/v1"
TESTS_SCHEMA = "laiath.epic-tests/v1"
CONDITIONAL_EXCLUDED = ("quality-me-row5",)
TIER_NAMES = ("prep", "tier0", "tier1", "tier2")
SESSION_KINDS = ("quality", "perf")
WAIVE_KEYS = ("waive", "waived", "not_included", "not_applicable")
LEVEL_OF = {"quality": 1, "perf": 2}
_LONG_TYPE = {"ME": "model-enable", "FE": "feature-enable", "PR": "pr-review"}

_TOP_KEYS = {"schema", "epic", "title", "task_type", "items", "sessions", "parent", "plan_sha", "mandatory",
             "mandatory_sha", "not_done", "deviation_reason"}
COMPUTED = ("parent", "plan_sha", "mandatory", "mandatory_sha")
_SESSION_KEYS = {"k", "stage", "session", "caps", "title", "goal", "acceptance", "out_of_scope", "tests"}
_TESTS_KEYS = {"tiers", "run", "defer"}
_DEFER_KEYS = {"item", "to", "light"}
_NONE_LIGHT = re.compile(r"none: (.{15,})", re.S)


# --------------------------------------------------------------------------- helpers

def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def sha(obj) -> str:
    return hashlib.sha256(canonical(obj).encode("utf-8")).hexdigest()


def load_plan(path) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(d, dict):
        raise ValueError(f"{path}: epic plan must be a JSON object")
    return d


def _long_type(task_type):
    return _LONG_TYPE.get(task_type, task_type)


def plan_sha(plan: dict) -> str:
    return sha({"items": plan.get("items") or [], "sessions": plan.get("sessions") or []})


def _sessions(plan: dict) -> list[dict]:
    return [s for s in plan.get("sessions") or [] if isinstance(s, dict)]


def _label(s: dict) -> str:
    return f"{s.get('stage')}/{s.get('session')}"


def _tests(s: dict) -> dict:
    t = s.get("tests")
    return t if isinstance(t, dict) else {}


def _run_ids(s: dict) -> list:
    r = _tests(s).get("run")
    return [x for x in r if isinstance(x, str)] if isinstance(r, list) else []


def _defers(s: dict) -> list[dict]:
    d = _tests(s).get("defer")
    return [x for x in d if isinstance(x, dict)] if isinstance(d, list) else []


# --------------------------------------------------------------------------- mandatory set

def bind_of(entry) -> str:
    """`deferrable` only when the entry says so (`bind.value`); every other shape is `bound` (plan.md §1 C1)."""
    b = entry.get("bind") if isinstance(entry, dict) else None
    return "deferrable" if isinstance(b, dict) and b.get("value") == "deferrable" else "bound"


def _user_session_kind(entry) -> str:
    """The session kind that owns a `scope.user_tests` entry: perf entries -> perf, every other kind -> quality."""
    return "perf" if isinstance(entry, dict) and entry.get("kind") == "perf" else "quality"


def mandatory_set(plan, task_type, scope=None, platforms=(), arch=None) -> list[dict]:
    """Mandatory items `{item, kind: catalog|guard|user, source, first: "<stage>/<session>"}` (plan.md §1 D3).

    Catalog entries per session (explicit `level=` keyword: 1 quality, 2 perf), minus built-in `optional: true`
    entries (a scope.user_tests copy is kept) and CONDITIONAL_EXCLUDED; model-bound guards first entry only; `scope.user_tests` entries (feature-skill requirements)."""
    tt = _long_type(task_type if task_type is not None else plan.get("task_type"))
    ut = (scope or {}).get("user_tests") if isinstance(scope, dict) else None
    user_ids = {e.get("id") for e in (ut or {}).get("entries") or [] if isinstance(e, dict)}
    parts = scope.get("parts") if isinstance(scope, dict) and isinstance(scope.get("parts"), list) else None
    roadmap = {r.get("id"): r for r in (scope.get("roadmap") if isinstance(scope, dict) else None) or []
               if isinstance(r, dict)}
    sessions = _sessions(plan)
    kinds = {s.get("session") for s in sessions}
    out: list[dict] = []
    seen: set = set()

    def add(entry, item, kind, source, first):
        if isinstance(item, str) and item and item not in seen:
            seen.add(item)
            row = {"item": item, "kind": kind, "source": source, "first": first}
            if bind_of(entry) == "deferrable":
                row["bind"] = "deferrable"
            out.append(row)

    all_caps = [[c for c in s.get("caps") or [] if isinstance(c, str)] for s in sessions]
    for i, s in enumerate(sessions):
        label = _label(s)
        caps = all_caps[i]
        prior = [c for cs in all_caps[:i] for c in cs]
        later = [c for j, cs in enumerate(all_caps) if j > i and sessions[j].get("stage") != s.get("stage")
                 for c in cs]  # later stages only (epic.later_caps_of, DA-9)
        level = LEVEL_OF.get(s.get("session"))
        rp = (roadmap.get(s.get("stage")) or {}).get("path_parts")
        sparts = rp if isinstance(rp, list) else parts  # plan.md §2 (b): the parts this session enables
        for e in acceptance_catalog.select(tt, caps, list(platforms or ()), user_tests=ut, parts=sparts,
                                           level=level, arch=arch, prior_caps=prior, later_caps=later):
            eid = e.get("id")
            if (e.get("optional") and eid not in user_ids) or eid in CONDITIONAL_EXCLUDED:
                continue
            if eid in user_ids:
                own = _user_session_kind(e)  # plan.md §2 (a): the first session of its kind, else the first session
                if s.get("session") == own or (own not in kinds and i == 0):
                    add(e, eid, "user", "scope.user_tests", label)
            else:
                add(e, eid, "catalog", ".laiath/acceptance-catalog.json", label)
        if i == 0:  # model-bound guards: first stage only (validation_lint._guard_epic_context)
            for g in acceptance_catalog.guards(tt, caps, arch):
                add(g, g.get("id"), "guard", ".laiath/acceptance-catalog.json#guards", label)
    return out


# --------------------------------------------------------------------------- validation

def _find_waive(obj, path, out):
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in WAIVE_KEYS:
                out.append(f"waive-forbidden: key `{k}` at {path}")
            _find_waive(v, f"{path}.{k}", out)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _find_waive(v, f"{path}[{i}]", out)


def _light_types() -> tuple:
    import task_types
    return tuple(task_types.LIGHT)


def _light_ok(light) -> bool:
    return light == "run" or (isinstance(light, str) and bool(_NONE_LIGHT.fullmatch(light)))


def validate_plan(plan, roadmap_entries=None, max_sessions=None, enriched=True, task_type=None, scope=None,
                  full_roadmap=False) -> list[str]:
    """Findings `<code>: <detail>` (plan.md §3); empty = valid. `enriched=False` is the `--enrich` input check
    (computed keys not required, mandatory set recomputed from the plan)."""
    f: list[str] = []
    if not isinstance(plan, dict):
        return ["plan-schema: epic plan must be a JSON object"]
    for k in sorted(set(plan) - _TOP_KEYS):
        f.append(f"plan-schema: unknown key `{k}`")
    if plan.get("schema") != PLAN_SCHEMA:
        f.append(f"plan-schema: schema must be `{PLAN_SCHEMA}`")
    for k in ("epic", "title"):
        if not isinstance(plan.get(k), str) or not plan.get(k):
            f.append(f"plan-schema: missing `{k}`")
    items = plan.get("items", [])
    item_ids: set = set()
    if not isinstance(items, list):
        f.append("plan-schema: `items` must be a list")
    else:
        for i, it in enumerate(items):
            if not isinstance(it, dict) or not isinstance(it.get("id"), str) or not it.get("id"):
                f.append(f"plan-schema: items[{i}] needs an `id`")
                continue
            item_ids.add(it["id"])
            for k in sorted(set(it) - {"id", "title"} - set(WAIVE_KEYS)):
                f.append(f"plan-schema: items[{i}] unknown key `{k}`")
    not_done = plan.get("not_done", [])
    dev = plan.get("deviation_reason")
    if not isinstance(not_done, list) or not all(isinstance(x, str) for x in not_done):
        f.append("plan-schema: `not_done` must be a list of strings")
        not_done = []
    elif not_done and not full_roadmap:
        f.append("plan-schema: not_done needs a scope roadmap without handoff")
    if dev is not None and not isinstance(dev, str):
        f.append("plan-schema: `deviation_reason` must be a string")
        dev = None
    sessions = plan.get("sessions")
    if not isinstance(sessions, list) or not sessions:
        f.append("plan-schema: `sessions` must be a non-empty list")
        return f
    if max_sessions is not None and len(sessions) > max_sessions:
        f.append(f"plan-schema: {len(sessions)} sessions > max {max_sessions}")
    waive: list[str] = []
    _find_waive(items, "items", waive)
    ok_sessions: list[dict] = []
    seen_labels: set = set()
    for i, s in enumerate(sessions):
        where = f"sessions[{i}]"
        if not isinstance(s, dict):
            f.append(f"plan-schema: {where} must be an object")
            continue
        if s.get("k") != i + 1:
            f.append(f"plan-schema: {where} k must be {i + 1}, got {s.get('k')!r}")
        for k in sorted(set(s) - _SESSION_KEYS):
            f.append(f"plan-schema: {where} unknown key `{k}`")
        for k in ("stage", "title", "goal"):
            if not isinstance(s.get(k), str) or not s.get(k):
                f.append(f"plan-schema: {where} missing `{k}`")
        if s.get("session") not in SESSION_KINDS:
            f.append(f"plan-schema: {where} session must be quality|perf, got {s.get('session')!r}")
        if roadmap_entries is None and isinstance(s.get("stage"), str) and s.get("stage") != f"S{i + 1}":
            f.append(f"plan-schema: {where} stage must be `S{i + 1}` in a plan with no roadmap")
        if "caps" in s and not (isinstance(s["caps"], list) and all(isinstance(c, str) for c in s["caps"])):
            f.append(f"plan-schema: {where} caps must be a list of strings")
        for k in ("acceptance", "out_of_scope"):
            if k in s and not (isinstance(s[k], list) and all(isinstance(c, str) for c in s[k])):
                f.append(f"plan-schema: {where} {k} must be a list of strings")
        lab = _label(s)
        if lab in seen_labels:
            f.append(f"plan-schema: {where} duplicate stage/session `{lab}`")
        seen_labels.add(lab)
        t = s.get("tests")
        if not isinstance(t, dict):
            f.append(f"plan-schema: {where} missing `tests`")
            continue
        _find_waive(t, f"{where}.tests", waive)
        for k in sorted(set(t) - _TESTS_KEYS - set(WAIVE_KEYS)):
            f.append(f"plan-schema: {where}.tests unknown key `{k}`")
        tiers = t.get("tiers")
        if not isinstance(tiers, list) or not all(x in TIER_NAMES for x in tiers):
            f.append(f"plan-schema: {where}.tests.tiers must be a subset of {'|'.join(TIER_NAMES)}")
        elif "tier0" not in tiers:
            f.append(f"tier0-missing: {where} (`{lab}`) tiers lack tier0")
        if not isinstance(t.get("run", []), list) or not all(isinstance(x, str) for x in t.get("run", [])):
            f.append(f"plan-schema: {where}.tests.run must be a list of item ids")
        d = t.get("defer", [])
        if not isinstance(d, list):
            f.append(f"plan-schema: {where}.tests.defer must be a list")
        else:
            for j, e in enumerate(d):
                if not isinstance(e, dict) or not isinstance(e.get("item"), str) or not isinstance(e.get("to"), str):
                    f.append(f"plan-schema: {where}.tests.defer[{j}] needs `item` and `to`")
                else:
                    for k in sorted(set(e) - _DEFER_KEYS - set(WAIVE_KEYS)):
                        f.append(f"plan-schema: {where}.tests.defer[{j}] unknown key `{k}`")
        ok_sessions.append(s)
    f.extend(waive)
    if len(ok_sessions) != len(sessions):  # shape errors above: later rules need well-formed sessions
        return f
    if roadmap_entries is not None:
        rm = list(roadmap_entries)
        if full_roadmap:
            n = len(rm) if max_sessions is None else min(len(rm), max_sessions)
            rest = rm[n:]
            rm = rm[:n]
            want_nd = [f"{e[0]}/{e[1]}" for e in rest]
            if not_done != want_nd:
                f.append(f"roadmap-mismatch: not_done {not_done} != roadmap rest {want_nd}")
        got = [(s.get("stage"), s.get("session")) for s in sessions]
        want = [(e[0], e[1]) for e in rm]
        if got != want:
            f.append(f"roadmap-mismatch: plan sessions {got} != roadmap entries {want}")
        else:
            waived = full_roadmap and isinstance(dev, str) and len("".join(dev.split())) >= 20
            for i, (s, e) in enumerate(zip(sessions, rm)):
                if sorted(s.get("caps") or []) != sorted(e[2] or []) and not waived:
                    f.append(f"roadmap-mismatch: sessions[{i}] caps {sorted(s.get('caps') or [])} != "
                             f"roadmap {sorted(e[2] or [])}")
        if full_roadmap and (task_type if task_type is not None else plan.get("task_type")) in (None, *_light_types()):
            t0 = task_type if task_type is not None else plan.get("task_type")
            f.append(f"plan-type: epic task_type {t0} is not model-enable/feature-enable; "
                     "the mandatory set would be empty (type the task before scope)")

    tt = task_type if task_type is not None else plan.get("task_type")
    stored = plan.get("mandatory")
    if enriched and isinstance(stored, list) and not all(
            isinstance(m, dict) and isinstance(m.get("item"), str) for m in stored):
        f.append("plan-schema: `mandatory` rows need an `item`")
        stored = None
    if enriched:
        missing = [k for k in COMPUTED if k not in plan]
        if missing:
            f.append(f"plan-unenriched: computed keys missing: {', '.join(missing)} (run `epic.py validate-plan --enrich`)")
        else:
            if plan.get("plan_sha") != plan_sha(plan):
                f.append("mandatory-drift: plan_sha differs from the stage fields (hand edit; run --enrich)")
            if plan.get("mandatory_sha") != sha(stored):
                f.append("mandatory-drift: mandatory_sha differs from the `mandatory` rows (hand edit; run --enrich)")
            elif tt is not None and (scope is not None or not stored):
                if sha(mandatory_set(plan, tt, scope)) != plan.get("mandatory_sha"):
                    f.append("mandatory-drift: recomputed mandatory set differs from the frozen mandatory_sha")
    mand = stored if enriched and isinstance(stored, list) else mandatory_set(plan, tt, scope)
    mand_ids = {m["item"] for m in mand if isinstance(m, dict) and isinstance(m.get("item"), str)}
    index = {_label(s): i for i, s in enumerate(sessions)}

    for i, s in enumerate(sessions):
        lab = _label(s)
        for it in _run_ids(s):
            if it not in mand_ids and it not in item_ids:
                f.append(f"item-unknown: `{it}` run at {lab} is neither mandatory nor in items[]")
        for e in _defers(s):
            it, to = e["item"], e["to"]
            if it not in mand_ids and it not in item_ids:
                f.append(f"item-unknown: `{it}` deferred at {lab} is neither mandatory nor in items[]")
            j = index.get(to)
            if j is None:
                f.append(f"defer-target: `{it}` at {lab} defers to `{to}`, which is no entry")
                continue
            if j <= i:
                f.append(f"defer-target: `{it}` at {lab} defers to `{to}`, not a later entry")
                continue
            if sessions[j].get("session") != s.get("session"):
                f.append(f"defer-target: `{it}` at {lab} defers to `{to}`, the other session kind")
                continue
            tgt = sessions[j]
            if it not in _run_ids(tgt) and it not in {d["item"] for d in _defers(tgt)}:
                f.append(f"defer-dangling: `{it}` deferred to `{to}`, which neither runs nor re-defers it")
            if it in mand_ids and not _light_ok(e.get("light")):
                f.append(f"light-missing: mandatory `{it}` deferred at {lab} needs light: run | "
                         f"\"none: <reason, 15+ chars>\"")
    for m in mand:
        it, first = m.get("item"), m.get("first")
        fi = index.get(first, 0)
        runs = [i for i, s in enumerate(sessions) if it in _run_ids(s)]
        if any(i >= fi for i in runs):
            continue
        if runs:
            f.append(f"mandatory-early: `{it}` runs only before its first entry `{first}`")
        else:
            f.append(f"mandatory-unplaced: `{it}` (first `{first}`) is not run at any entry")
    basis: dict = {}  # plan.md §3 C3: id -> bind.basis, from the same catalog data mandatory_set reads
    if any(isinstance(m, dict) and m.get("bind") != "deferrable" for m in mand):
        raw = json.loads(acceptance_catalog.CATALOG_PATH.read_text(encoding="utf-8"))
        for r in list(acceptance_catalog.load_catalog()) + list(raw.get("guards") or [] if isinstance(raw, dict) else []):
            b = r.get("bind") if isinstance(r, dict) else None
            if isinstance(b, dict) and isinstance(b.get("basis"), str) and b["basis"]:
                basis.setdefault(r.get("id"), b["basis"])
    for m in mand:  # plan.md §3 C3: a bound item runs in full at its owning entry and is never deferred
        if not isinstance(m, dict) or m.get("bind") == "deferrable":
            continue
        it, first = m.get("item"), m.get("first")
        for s in sessions:
            if any(d["item"] == it for d in _defers(s)):
                f.append(f"bound-deferred: `{it}` is bound ({basis.get(it, 'catalog')}) and deferred at "
                         f"{_label(s)}; run it in full at {first}")
        if first in index and it not in _run_ids(sessions[index[first]]):
            f.append(f"bound-deferred: `{it}` is bound and not run at its owning entry `{first}`")
    return f


# --------------------------------------------------------------------------- enrich / meta

def enrich(plan, parent_rel, task_type, scope=None) -> dict:
    """The plan with computed keys `parent`, `plan_sha`, `mandatory`, `mandatory_sha` set (input not mutated)."""
    out = dict(plan)
    mand = mandatory_set(plan, task_type if task_type is not None else plan.get("task_type"), scope)
    out["parent"] = str(parent_rel)
    out["plan_sha"] = plan_sha(plan)
    out["mandatory"] = mand
    out["mandatory_sha"] = sha(mand)
    return out


def entry_meta(plan, k, plan_file, tests_file) -> dict:
    """The task.json `meta.epic_tests` value of entry k (1-based; plan.md §1 D2)."""
    ss = _sessions(plan)
    s = ss[k - 1]
    t = _tests(s)
    meta = {"parent": plan.get("parent"), "plan_sha": plan.get("plan_sha"), "mandatory_sha": plan.get("mandatory_sha"),
            "k": k, "stage": s.get("stage"), "session": s.get("session"), "final": k == len(ss),
            "tiers": list(t.get("tiers") or []), "run": list(_run_ids(s)),
            "defer": [dict(d) for d in _defers(s)], "plan_file": str(plan_file), "tests_file": str(tests_file)}
    bound = [m["item"] for m in plan.get("mandatory") or []
             if isinstance(m, dict) and m.get("bind") != "deferrable" and m.get("first") == _label(s)]
    if bound:  # sparse: a meta frozen without `bound` must not drift (plan.md §3b C7)
        meta["bound"] = bound
    return meta


# --------------------------------------------------------------------------- holders / statuses

def status_entries(status) -> dict[str, dict]:
    """taxonomy -> {case id: entry} (same 3-level walk as validation_status._entries_by_id)."""
    out: dict[str, dict] = {}
    tax = status.get("taxonomy") if isinstance(status, dict) else None
    for slugs in (tax or {}).values():
        for entries in (slugs or {}).values():
            for e in entries or []:
                if isinstance(e, dict) and "id" in e:
                    out[e["id"]] = e
    return out


def _resolve(v: str, base: Path) -> Path:
    p = Path(v)
    if p.is_absolute():
        return p
    for anc in [base, *base.resolve().parents]:
        if (anc / v).exists():
            return anc / v
    return p


def holders_of(parent_dir=None, sessions_file=None, self_k=None, self_dir=None) -> dict[int, Path]:
    """{k: task dir} from `sessions_file` or `<parent_dir>/epic-sessions.json` (missing file -> only self)."""
    sf = Path(sessions_file) if sessions_file else (Path(parent_dir) / "epic-sessions.json" if parent_dir else None)
    out: dict[int, Path] = {}
    if sf is not None and sf.is_file():
        d = json.loads(sf.read_text(encoding="utf-8"))
        base = sf.parent
        for k, v in (d if isinstance(d, dict) else {}).items():
            if isinstance(v, str):
                out[int(k)] = _resolve(v, base)
    if self_k is not None and self_dir is not None:
        out[int(self_k)] = Path(self_dir)
    return out


def read_status(d: Path):
    p = Path(d) / "validation-status.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    except (OSError, ValueError):
        return None


def _holder_testset(d: Path) -> dict:
    p = Path(d) / "validation-testset.yaml"
    if not p.is_file():
        return {}
    import yaml  # lazy: only holder testsets need it
    try:
        doc = yaml.safe_load(p.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    return doc if isinstance(doc, dict) else {}


def _epic_items(d: Path) -> dict:
    ei = _holder_testset(d).get("epic_items")
    return ei if isinstance(ei, dict) else {}


def _light_case_ids(d: Path) -> set:
    """Ids of the holder testset's light cases: `rung` canary|cheap or a `scale_of` key (validation_lint._epic_light_ids)."""
    cs = _holder_testset(d).get("cases")
    if not isinstance(cs, list):
        return set()
    return {c["id"] for c in cs if isinstance(c, dict) and isinstance(c.get("id"), str)
            and (c.get("rung") in ("canary", "cheap") or c.get("scale_of"))}


def _relevant_items(plan) -> set:
    ids = {m["item"] for m in plan.get("mandatory") or [] if isinstance(m, dict) and isinstance(m.get("item"), str)}
    for s in _sessions(plan):
        ids.update(_run_ids(s))
    return ids


def _run_cases(epic_items: dict, relevant: set) -> dict[str, list[str]]:
    """item -> case ids that run in this holder (a `{deferred_to, light}` entry is the light rung, not a run)."""
    return {it: [c for c in v if isinstance(c, str)] for it, v in epic_items.items()
            if it in relevant and isinstance(v, list)}


ACCEPTED_STATES = ("pass", "model-limit")  # single owner of the states an epic bound / final check accepts


def _fresh_pass(e) -> bool:
    return (isinstance(e, dict) and e.get("state") == "fresh" and e.get("last_outcome") == "PASS"
            and (e.get("fresh_pass_count") or 0) >= (e.get("passes_needed") or 1))


def final_selection(plan, holders, statuses, head=None) -> dict[int, list[str]]:
    """Per holder, the mapped case ids (mandatory or placed plan item) that are not a fresh PASS; heavy included.

    A holder status that is missing, or (with `head`) whose `head_commit != head`, selects every mapped case.
    Holders with no selected case are absent from the result."""
    relevant = _relevant_items(plan)
    out: dict[int, list[str]] = {}
    for k, d in holders.items():
        cases: list[str] = []
        for cs in _run_cases(_epic_items(d), relevant).values():
            cases.extend(c for c in cs if c not in cases)
        st = (statuses or {}).get(k)
        entries = status_entries(st) if isinstance(st, dict) else {}
        stale_head = not isinstance(st, dict) or (head is not None and st.get("head_commit") != head)
        sel = [c for c in cases if stale_head or not (_fresh_pass(entries.get(c))
                                                       or case_state(entries.get(c), entries) == "model-limit")]
        if sel:
            out[k] = sel
    return out


# --------------------------------------------------------------------------- state JSON

def case_state(e, entries=None) -> str:
    """unrun / fail / stale / model-limit / pass. `model-limit`: fresh entry with `model_limit` whose `parity_case`
    is a fresh-PASS entry of the same holder (`entries`; None skips the parity mapping)."""
    if not isinstance(e, dict) or e.get("state") == "not_run" or e.get("last_outcome") is None:
        return "unrun"
    ml = e.get("model_limit")
    if ml:
        if e.get("state") != "fresh":
            return "stale"
        if entries is None:
            return "model-limit"
        pc = ml.get("parity_case") if isinstance(ml, dict) else None
        return "model-limit" if isinstance(pc, str) and _fresh_pass(entries.get(pc)) else "fail"
    if e.get("last_outcome") != "PASS":
        return "fail"
    return "pass" if _fresh_pass(e) else "stale"


def agg_states(states) -> str:
    for s in ("fail", "unrun", "stale", "model-limit"):
        if s in states:
            return s
    return "pass" if states else "unrun"


def tests_state(plan, holders, head) -> dict:
    """`laiath.epic-tests/v1` (plan.md §5), read-only: state per item from the holders' status files.

    Additive keys (bound-cases plan.md §4): `mandatory[].bound` (bool) and `.owner` (k of `first`, or None);
    `stages[].bound` = {item: state} for the bound mandatory items owned by that k (light cases never count)."""
    ss = _sessions(plan)
    relevant = _relevant_items(plan)
    statuses = {k: read_status(d) for k, d in holders.items()}
    ents = {k: status_entries(st) for k, st in statuses.items() if isinstance(st, dict)}
    mapped = {k: _run_cases(_epic_items(d), relevant) for k, d in holders.items()}

    light_ids = {k: _light_case_ids(d) for k, d in holders.items()}

    def bound_state(item, k):
        cases = (mapped.get(k, {}).get(item) or []) if k in holders else []
        full = [c for c in cases if c not in light_ids.get(k, set())]
        if full:
            return agg_states([case_state(ents.get(k, {}).get(c), ents.get(k, {})) for c in full])
        return "light" if cases else "unrun"

    def item_state(item, k):
        if k is None or k not in holders:
            return "unrun"
        cases = mapped.get(k, {}).get(item) or []
        return agg_states([case_state(ents.get(k, {}).get(c), ents.get(k, {})) for c in cases]) if cases else "unrun"

    placed: dict[str, int] = {}
    light_in: dict[str, list[int]] = {}
    for i, s in enumerate(ss, 1):
        for it in _run_ids(s):
            placed[it] = i
        for d in _defers(s):
            if d.get("light") == "run":
                light_in.setdefault(d["item"], []).append(i)
    index = {_label(s): i for i, s in enumerate(ss, 1)}
    bound_rows = [m for m in plan.get("mandatory") or [] if isinstance(m, dict) and m.get("bind") != "deferrable"]
    stages = []
    for i, s in enumerate(ss, 1):
        raw_bound = {m["item"]: bound_state(m["item"], i) for m in bound_rows if index.get(m.get("first")) == i}
        run = _run_ids(s)
        states = [item_state(it, i) for it in run]
        if run:
            status = agg_states(states)
        else:
            status = "pass" if isinstance(statuses.get(i), dict) else "unrun"
        stages.append({"k": i, "stage": s.get("stage"), "session": s.get("session"),
                       "task": Path(holders[i]).as_posix() if i in holders else None,
                       "tiers": list(_tests(s).get("tiers") or []), "run": run,
                       "light": [d["item"] for d in _defers(s) if d.get("light") == "run"],
                       "deferred": [{"item": d["item"], "to": d["to"]} for d in _defers(s)],
                       "status": status,
                       "bound": {it: "pass" if v in ACCEPTED_STATES else v for it, v in raw_bound.items()},
                       "model_limit": sorted(it for it, v in raw_bound.items() if v == "model-limit")})
    mand = []
    for m in plan.get("mandatory") or []:
        if not isinstance(m, dict):
            continue
        it = m["item"]
        mand.append({"item": it, "kind": m.get("kind"), "source": m.get("source"), "placed": placed.get(it),
                     "light_in": light_in.get(it, []), "state": item_state(it, placed.get(it)),
                     "bound": m.get("bind") != "deferrable", "owner": index.get(m.get("first"))})
    mand_ids = {m["item"] for m in mand}
    plan_item_states = [item_state(it, k) for it, k in placed.items() if it not in mand_ids]
    unrun = [m["item"] for m in mand if m["state"] == "unrun"]
    unrun += [it for it, k in placed.items() if it not in mand_ids and item_state(it, k) == "unrun"]
    accepted = (all(m["state"] in ACCEPTED_STATES for m in mand) and all(s in ACCEPTED_STATES for s in plan_item_states)
                and not final_selection(plan, holders, statuses, head=head))
    return {"schema": TESTS_SCHEMA, "epic": plan.get("epic"), "head": head, "plan_sha": plan.get("plan_sha"),
            "mandatory_sha": plan.get("mandatory_sha"), "stages": stages, "mandatory": mand, "unrun": unrun,
            "accepted": accepted}
