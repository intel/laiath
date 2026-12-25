#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Acceptance catalog (C-15): entries point at S-591 sec.3 pool slugs, never enumerated cases.

select(task_type, caps, platforms, user_tests=None, level=None) -> entries; checklist CLI (see main); feature_entry(obj) -> entry (one per metric);
user_tests_findings(user_tests, ...) -> [(rule, msg)] (D55). Entries come from .laiath/acceptance-catalog.json.
"""
from __future__ import annotations

import csv
import fnmatch
import functools
import json
import sys
from pathlib import Path

CATALOG_PATH = Path(__file__).resolve().parents[1] / "acceptance-catalog.json"
ROWS_CSV = Path(__file__).resolve().parents[2] / "workloads" / "tests_catalog.csv"
KINDS = ("perf", "quality", "e2e", "feature")


def load_catalog(path=None) -> list[dict]:
    d = json.loads(Path(path or CATALOG_PATH).read_text(encoding="utf-8"))
    return d["entries"] if isinstance(d, dict) else d


def _cap_features(catalog_path=None) -> dict:
    d = json.loads(Path(catalog_path or CATALOG_PATH).read_text(encoding="utf-8"))
    return (d.get("cap_features") or {}) if isinstance(d, dict) else {}


def task_features(task_type, caps, catalog_path=None):
    """Catalog feature tags of the task's capability ids (cap_features union), or None = no feature filter.

    None unless task_type is feature-enable, when any cap maps to ["*"], or when the union is empty ([] caps add nothing)."""
    if task_type != "feature-enable":
        return None
    cf = _cap_features(catalog_path)
    out: set = set()
    for c in caps or []:
        tags = cf.get(c) or []
        if "*" in tags:
            return None
        out |= set(tags)
    return out or None


def epic_features(caps, prior_caps, later_caps=None, catalog_path=None) -> set:
    """Tags enabled by a model-enable epic stage: cap_features union over prior_caps + caps, minus the tags carried by
    later_caps (last-carrier rule), minus the `*` token; unknown caps add nothing."""
    cf = _cap_features(catalog_path)
    out: set = set()
    for c in list(prior_caps or []) + list(caps or []):
        out |= set(cf.get(c) or [])
    for c in later_caps or []:
        out -= set(cf.get(c) or [])
    return out - {"*"}


def row_tags(row: dict) -> set:
    """`;`-split, stripped `feature` cell of a tests_catalog row minus the empty / `-` / `none` markers."""
    return {t.strip() for t in str(row.get("feature") or "").split(";")} - {"", "-", "none"}


@functools.lru_cache(maxsize=None)
def _read_rows(path: str) -> tuple:
    with open(path, encoding="utf-8", newline="") as f:
        return tuple(csv.DictReader(f))


def _selector_rows(entry: dict, csv_path=None) -> list[dict]:
    sel = entry.get("rows")
    if not isinstance(sel, dict):
        return []
    if isinstance(sel.get("inline"), list):
        return [dict(r) for r in sel["inline"] if isinstance(r, dict)]
    tier, suite, quant = sel.get("tier"), sel.get("suite"), sel.get("quant")
    return [r for r in _read_rows(str(csv_path or ROWS_CSV))
            if (not tier or r.get("tier") == tier)
            and (not suite or suite in [x.strip() for x in str(r.get("suite") or "").split(";")])
            and (not quant or quant in (r.get("quant") or ""))]


def pool_rows(entry, caps, task_type=None, csv_path=None, prior_caps=None, later_caps=None) -> list[dict]:
    """Catalog rows of an entry's pool: structured `rows` selector (inline list, or tier exact / suite token / quant
    substring), then, for a feature-enable task with known features, only rows whose feature tags intersect them or that
    are untagged; for a model-enable epic stage (prior_caps not None) only rows whose tags are all enabled
    (epic_features). [] without a selector."""
    rows = _selector_rows(entry, csv_path)
    if task_type == "model-enable" and prior_caps is not None:
        enabled = epic_features(caps, prior_caps, later_caps)
        return [r for r in rows if row_tags(r) <= enabled]
    feats = task_features(task_type, caps)
    if feats is None:
        return rows
    return [r for r in rows if not row_tags(r) or row_tags(r) & feats]


def _pool_tags(entry: dict, csv_path=None):
    """Feature tags of an entry's pool, None when the entry has no feature source."""
    f = (entry.get("applies_to") or {}).get("features")
    if f:
        return set(f)
    if isinstance(entry.get("rows"), dict):
        return set().union(*[row_tags(r) for r in _selector_rows(entry, csv_path)])
    return None


def _applies(entry: dict, task_type, caps, platforms, parts=None) -> bool:
    a = entry.get("applies_to") or {}
    types = a.get("types") or []
    if types and task_type is not None and task_type not in types:
        return False
    ecaps = a.get("caps") or []
    if ecaps and not set(ecaps) & set(caps or []):
        return False
    eparts = a.get("parts") or []
    if eparts and not set(eparts) & set(parts or []):
        return False
    oses = a.get("os") or []
    if oses and not any(isinstance(p, dict) and p.get("os") in oses for p in platforms or []):
        return False
    return True


def _arch_ok(entry: dict, arch) -> bool:
    """arch None = no filtering; entry without archs or with `*` = all archs; else arch must match an archs item
    (case-insensitive fnmatch glob, e.g. `qwen*`; a plain string matches exactly)."""
    archs = (entry.get("applies_to") or {}).get("archs") or []
    if arch is None or not archs or "*" in archs:
        return True
    a = str(arch).lower()
    return any(fnmatch.fnmatchcase(a, str(p).lower()) for p in archs)


def guards(task_type, caps, arch=None, catalog_path=None) -> list[dict]:
    """Model-bound guards (catalog `guards` list) applicable to a task type, capability ids and arch (None = any)."""
    d = json.loads(Path(catalog_path or CATALOG_PATH).read_text(encoding="utf-8"))
    rows = d.get("guards") or [] if isinstance(d, dict) else []
    out = []
    for g in rows:
        if not _applies(g, task_type, caps, None):
            continue
        if not _arch_ok(g, arch):
            continue
        out.append(g)
    return out


def select(task_type, caps, platforms, user_tests=None, catalog=None, parts=None, level=None, arch=None, csv_path=None,
           prior_caps=None, later_caps=None) -> list[dict]:
    """Entries for a task type (None = untyped, heavy: every type), capability ids and scope platforms[] rows.

    user_tests {mode: override|extend, entries[]}: override replaces the built-in set, extend appends to it.
    level (1 functional/quality, 2 perf) keeps only built-in entries whose `level` equals it; None = no filter.
    arch (None = no filtering) drops built-in entries whose applies_to.archs lacks it (same rule as guards()); user_tests entries are never filtered.
    Built-in `optional` entries (bfcl) are never returned (opt-in via user_tests). For a feature-enable task whose capability ids
    map to catalog feature tags, an entry with a feature source (applies_to.features or a `rows` selector) is kept only when its
    pool tags intersect them. csv_path overrides workloads/tests_catalog.csv.
    Model-enable epic rule (prior_caps not None; later_caps None = []): enabled = epic_features(caps, prior_caps, later_caps);
    an entry with applies_to.features is kept when they are all enabled, a rows entry is dropped only when its selector
    has rows and none is enabled, other entries are kept. feature-enable ignores prior_caps / later_caps.
    """
    custom = [e for e in (user_tests or {}).get("entries") or [] if isinstance(e, dict)]
    if user_tests and user_tests.get("mode") == "override":
        return custom
    base = [e for e in (catalog if catalog is not None else load_catalog()) if _applies(e, task_type, caps, platforms, parts) and _arch_ok(e, arch)]
    if level is not None:
        base = [e for e in base if e.get("level") == level]
    base = [e for e in base if not e.get("optional")]
    feats = task_features(task_type, caps)
    if feats is not None:
        base = [e for e in base if (t := _pool_tags(e, csv_path)) is None or t & feats]
    if task_type == "model-enable" and prior_caps is not None:
        enabled = epic_features(caps, prior_caps, later_caps)
        keep = []
        for e in base:
            f = (e.get("applies_to") or {}).get("features")
            if f:
                if not set(f) <= enabled:
                    continue
            elif isinstance(e.get("rows"), dict):
                if _selector_rows(e, csv_path) and not pool_rows(e, caps, task_type, csv_path, prior_caps, later_caps):
                    continue
            keep.append(e)
        base = keep
    return base + custom


def unenabled_rows(task_type, caps, platforms, user_tests=None, catalog=None, parts=None, arch=None,
                   csv_path=None) -> list[tuple[str, list[str]]]:
    """Model-enable only: selected entries (today's path, no prior_caps) with rows or features that no cap of `caps`
    enables: (entry id, [row ids]) for a rows entry, (entry id, []) for a features entry; catalog order."""
    if task_type != "model-enable":
        return []
    enabled = epic_features(caps, [])
    out: list[tuple[str, list[str]]] = []
    for e in select(task_type, caps, platforms, user_tests, catalog, parts, arch=arch, csv_path=csv_path):
        f = (e.get("applies_to") or {}).get("features")
        if f:
            if not set(f) <= enabled:
                out.append((e["id"], []))
        elif isinstance(e.get("rows"), dict):
            bad = [str(r.get("id")) for r in _selector_rows(e, csv_path) if not row_tags(r) <= enabled]
            if bad:
                out.append((e["id"], bad))
    return out


def feature_entry(obj: dict) -> dict:
    """One feature acceptance entry from a {metric, expected, doc} object."""
    metric = str(obj.get("metric") or "").strip()
    if not metric:
        raise ValueError("feature_entry needs a metric")
    return {"id": f"feature-{metric}", "kind": "feature", "pool": "catalog/none",
            "applies_to": {"types": [], "caps": []}, "enumerate": str(obj.get("doc") or ""),
            "run_via": "plan", "rule": f"{metric}: {obj.get('expected') or ''}".strip(),
            "metric": metric, "expected": obj.get("expected"), "doc": obj.get("doc")}


def _norm(s) -> str:
    return " ".join(str(s).split())


def user_tests_findings(user_tests, prd_lines=None, request_lines=None, heavy=True) -> list[tuple[str, str]]:
    """D55 rules for scope.json user_tests; a light task (heavy False) is not checked."""
    if not heavy or not isinstance(user_tests, dict):
        return []
    out: list[tuple[str, str]] = []
    entries = [e for e in user_tests.get("entries") or [] if isinstance(e, dict)]
    waives = [w for w in user_tests.get("waive") or [] if isinstance(w, dict)]
    if not any(e.get("kind") in ("perf", "quality") for e in entries) and not waives:
        out.append(("scope-acceptance-missing", "user_tests has no perf or quality entry and no waive"))
    text = _norm("\n".join(list(prd_lines or []) + list(request_lines or [])))
    for w in waives:
        q = _norm(w.get("user_quote") or "")
        if not q or q not in text:
            out.append(("scope-acceptance-waive-noquote",
                        f"waive {w.get('kind')}: user_quote missing or not verbatim in prd.md / scope/request.md"))
    return out


def checklist(task_type, caps, platforms=None, level=None, catalog=None, arch=None, catalog_path=None) -> str:
    """Text checklist of the built-in set: feature, design link, ULT commands, e2e pool, optional flag."""
    rows = select(task_type, caps, platforms or [], catalog=catalog, level=level)
    out = ["acceptance checklist type=%s caps=%s level=%s" % (task_type, ",".join(caps or []) or "-", level or "all"),
           "hint: Level 1 = quality session, Level 2 = perf session (not enforced)"]
    for e in rows:
        out.append("- %s [level %s] feature=%s%s" % (e["id"], e.get("level", "-"), e.get("feature", "-"),
                                                     " OPTIONAL" if e.get("optional") else ""))
        out.append("    design: %s" % (e.get("design") or "-"))
        out.append("    ult: %s" % ("; ".join(e.get("ult") or []) or "none"))
        out.append("    e2e pool: %s via %s" % (e.get("pool", "-"), e.get("run_via", "-")))
        out.append("    rule: %s" % e.get("rule", ""))
    gs = guards(task_type, caps, arch, catalog_path)
    if gs:
        out.append("model-bound guards (first step: python tools/tok-conformance/new_model_guard.py "
                   "--key <key> --gguf <gguf> --hf-dir <hf>):")
        for g in gs:
            out.append("- %s: %s" % (g["id"], g.get("title", "")))
            out.append("    ult: %s" % g.get("ult", ""))
            out.append("    marker: %s" % g.get("marker", ""))
            out.append("    design: %s" % (g.get("design") or "-"))
    opt = [e["id"] for e in load_catalog(catalog_path) if e.get("optional")] if catalog is None else []
    if opt:
        out.append("opt-in (never auto-selected): %s" % ", ".join(opt))
    return "\n".join(out)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="acceptance_catalog.py")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("checklist", help="print the built-in acceptance set for a task type")
    c.add_argument("--type", dest="task_type", default=None)
    c.add_argument("--caps", default="", help="comma-separated capability ids")
    c.add_argument("--level", type=int, choices=(1, 2), default=None)
    c.add_argument("--os", dest="oses", default="", help="comma-separated platform os values")
    c.add_argument("--arch", default=None)
    g = sub.add_parser("guards", help="print the model-bound guards for a task type, caps and arch")
    g.add_argument("--type", dest="task_type", default=None)
    g.add_argument("--caps", default="", help="comma-separated capability ids")
    g.add_argument("--arch", default=None)
    r = sub.add_parser("rows", help="print the catalog rows of one e2e pool (feature column, profile = quant)")
    r.add_argument("--entry", required=True)
    r.add_argument("--caps", default="", help="comma-separated capability ids")
    r.add_argument("--type", dest="task_type", default=None)
    r.add_argument("--csv", default=None)
    r.add_argument("--prior-caps", default=None, help="model-enable epic stage: caps of earlier stages ('' = first stage)")
    r.add_argument("--later-caps", default=None, help="model-enable epic stage: caps of later stages")
    a = ap.parse_args(argv)
    caps = [x for x in a.caps.split(",") if x]
    if a.cmd == "guards":
        for r in guards(a.task_type, caps, a.arch):
            print("%s\t%s\t%s\t%s" % (r["id"], r.get("ult", ""), r.get("marker", ""), r.get("design", "")))
        return 0
    if a.cmd == "rows":
        ent = next((e for e in load_catalog() if e["id"] == a.entry), None)
        if ent is None:
            print("unknown entry %s" % a.entry, file=sys.stderr)
            return 2
        if not isinstance(ent.get("rows"), dict):
            print("rows: %s has no in-repo rows selector (pool selected by applies_to.features)" % ent["id"],
                  file=sys.stderr)
            return 0
        split = lambda s: None if s is None else [x for x in s.split(",") if x]
        for r in pool_rows(ent, caps, a.task_type, a.csv, split(a.prior_caps), split(a.later_caps)):
            print("%s\t%s\t%s" % (r.get("id"),r.get("feature") or "-", r.get("quant") or "-"))
        return 0
    plats = [{"os": x} for x in a.oses.split(",") if x]
    print(checklist(a.task_type, caps, plats, a.level, arch=a.arch))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
