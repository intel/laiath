#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Feature graph (`laiath.feature-graph/v1`): load, verify-ref resolution and lint.

A finding is `(rule, id, message)` plus a level (`error` or `warning`), kept as a 4-tuple
`(level, rule, id, message)`. CLI: `feature_graph.py lint <graph file|task dir> [--json]`
(exit 0 clean or warnings only, 1 on any error, 2 on a usage error or missing file).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

try:
    import jsonschema
except ImportError:  # optional: the structural check below always runs
    jsonschema = None

sys.path.insert(0, str(Path(__file__).resolve().parent))

import testset_modes  # noqa: E402

GRAPH_FILE = "feature-graph.json"
SCHEMA_ID = "laiath.feature-graph/v1"
SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / "feature-graph.schema.json"
TESTSET_FILE = "validation-testset.yaml"


def _die(msg: str) -> None:
    print(f"feature_graph: {msg}", file=sys.stderr)
    sys.exit(2)


def graph_path(arg) -> Path:
    p = Path(arg)
    return p / GRAPH_FILE if p.is_dir() else p


def read_graph(path) -> dict:
    """Read the graph JSON without exiting; raises ValueError (missing file, bad JSON).

    The file's directory is kept under the private key `_dir`."""
    p = graph_path(path)
    if not p.is_file():
        raise ValueError(f"no graph file at {p}")
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise ValueError(f"{p} is not valid JSON: {exc}") from exc
    if isinstance(doc, dict):
        doc["_dir"] = str(p.resolve().parent)
    return doc


def load(path) -> dict:
    """`read_graph`, but a failure prints and exits 2 (CLI use)."""
    try:
        return read_graph(path)
    except ValueError as exc:
        _die(str(exc))


def _lst(v) -> list:
    return v if isinstance(v, list) else []


def _is_str(v) -> bool:
    return isinstance(v, str) and bool(v)


def _public(doc: dict) -> dict:
    return {k: v for k, v in doc.items() if k not in ("_dir", "_index")}


# ---- testset access -------------------------------------------------------------------

def _testset_dirs(graph: dict) -> dict:
    base = Path(graph.get("_dir") or ".")
    names = graph.get("testsets")
    if not isinstance(names, dict) or not names:
        names = {"": "."}
    return {n: (base / str(d)) for n, d in names.items()}


def _case_ids(tdir: Path) -> set:
    p = tdir / TESTSET_FILE
    if not p.is_file():
        return set()
    try:
        ts = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError:
        return set()
    cases = ts.get("cases") if isinstance(ts, dict) else None
    if isinstance(cases, dict):
        return {str(k) for k in cases}
    return {str(c.get("id")) for c in _lst(cases) if isinstance(c, dict) and "id" in c}


def _index(graph: dict) -> dict:
    """Per testset name: case ids and expanded instances (cached on the graph dict)."""
    cache = graph.get("_index")
    if cache is None:
        cache = {}
        catalog = testset_modes.load_catalog()
        for name, tdir in _testset_dirs(graph).items():
            insts, _f = testset_modes.expand_testset(tdir, catalog)
            cache[name] = {"cases": _case_ids(tdir), "instances": {i["id"]: i for i in insts},
                           "catalog": catalog}
        graph["_index"] = cache
    return cache


def _split_ref(graph: dict, ref: str):
    """`[<testset>/]<case>[@<combo>]` -> (testset name, case, combo or None)."""
    names = graph.get("testsets") if isinstance(graph.get("testsets"), dict) else {"": "."}
    name, rest = "", ref
    if "/" in ref:
        head, tail = ref.split("/", 1)
        if head in names:
            name, rest = head, tail
    case, at, combo = rest.partition("@")
    return name, case, (testset_modes.combo_key(combo) if at else None)


def _lookup(graph: dict, ref: str):
    """(index entry, instance dict or None) when `ref` resolves, else None."""
    name, case, combo = _split_ref(graph, ref)
    entry = _index(graph).get(name)
    if entry is None or case not in entry["cases"]:
        return None
    if combo is None:
        return entry, None
    inst = entry["instances"].get(f"{case}@{combo}")
    return (entry, inst) if inst is not None else None


def resolve_ref(graph: dict, ref: str) -> bool:
    """True when the case exists and, for `@<combo>`, the expansion contains that combo."""
    return _lookup(graph, ref) is not None


# ---- structural check -----------------------------------------------------------------

def _structural_check(doc) -> list:
    errs: list = []

    def bad(i, m):
        errs.append(("error", "fg-schema", str(i), m))

    if not isinstance(doc, dict):
        bad("<root>", "top level is not an object")
        return errs
    if doc.get("schema") != SCHEMA_ID:
        bad("schema", f"`schema` must be {SCHEMA_ID!r}")
    feats = doc.get("features")
    if not isinstance(feats, list) or not feats or not all(isinstance(f, dict) for f in feats):
        bad("features", "`features` must be a non-empty list of objects")
    else:
        seen = set()
        contract_owner: dict = {}
        for f in feats:
            if not _is_str(f.get("id")):
                bad("features", "a feature has no string `id`")
                continue
            for c in _lst(f.get("contracts")):
                if not _is_str(c):
                    continue
                if c in contract_owner and contract_owner[c] != f["id"]:
                    bad(str(c), f"contract {c} listed by two features: {contract_owner[c]} and {f['id']}")
                contract_owner.setdefault(c, f["id"])
            if f["id"] in seen:
                bad(f["id"], "duplicate feature id")
            seen.add(f["id"])
            if "default" in f and f["default"] not in ("on", "off"):
                bad(f["id"], "`default` must be `on` or `off`")
    if "testsets" in doc and not isinstance(doc["testsets"], dict):
        bad("testsets", "`testsets` must be an object")
    for key in ("edges", "combos"):
        if key in doc and not isinstance(doc[key], list):
            bad(key, f"`{key}` must be a list")
    edge_ids: set = set()
    ob_ids: set = set()
    for e in _lst(doc.get("edges")):
        if not isinstance(e, dict):
            bad("edges", "an edge is not an object")
            continue
        eid = e.get("id") if _is_str(e.get("id")) else "<edge>"
        if _is_str(e.get("id")):
            if e["id"] in edge_ids:
                bad(eid, f"duplicate edge id {e['id']}")
            edge_ids.add(e["id"])
        for k in ("id", "from", "to"):
            if not _is_str(e.get(k)):
                bad(eid, f"edge has no string `{k}`")
        if e.get("kind") not in ("hard", "soft"):
            bad(eid, "edge `kind` must be `hard` or `soft`")
        if "obligations" in e and not isinstance(e["obligations"], list):
            bad(eid, "`obligations` must be a list")
        for o in _lst(e.get("obligations")):
            if not isinstance(o, dict):
                bad(eid, "an obligation is not an object")
                continue
            oid = o.get("id") if _is_str(o.get("id")) else "<obligation>"
            if _is_str(o.get("id")):
                if o["id"] in ob_ids:
                    bad(oid, f"duplicate obligation id {o['id']}")
                ob_ids.add(o["id"])
            for k in ("id", "owner"):
                if not _is_str(o.get(k)):
                    bad(oid, f"obligation has no string `{k}`")
            if "na" not in o and not ("wp" in o and isinstance(o.get("verify"), list)):
                bad(oid, "obligation needs `na` or both `wp` and a `verify` list")
    for c in _lst(doc.get("combos")):
        if not isinstance(c, dict) or not _is_str(c.get("id")) or not isinstance(c.get("supported"), bool):
            bad(c.get("id", "<combo>") if isinstance(c, dict) else "<combo>",
                "combo needs a string `id` and boolean `supported`")
    return errs


def _schema_check(doc: dict) -> list:
    if jsonschema is None:
        return [("warning", "fg-schema-skipped", "<root>",
                 "module `jsonschema` is not installed; only the in-code structural check ran")]
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    out = []
    for err in jsonschema.Draft202012Validator(schema).iter_errors(_public(doc)):
        where = "/".join(str(p) for p in err.absolute_path) or "<root>"
        out.append(("error", "fg-schema", where, err.message))
    return out


# ---- lint -----------------------------------------------------------------------------

def _find_cycle(nodes, edges) -> list | None:
    adj: dict = {n: [] for n in nodes}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, [])
    state: dict = {}
    stack: list = []

    def dfs(n):
        state[n] = 1
        stack.append(n)
        for m in adj[n]:
            if state.get(m) == 1:
                return stack[stack.index(m):] + [m]
            if m not in state:
                r = dfs(m)
                if r:
                    return r
        stack.pop()
        state[n] = 2
        return None

    for n in list(adj):
        if n not in state:
            r = dfs(n)
            if r:
                return r
    return None


def lint_doc(doc) -> list:
    """Findings `(level, rule, id, message)` for a loaded graph dict."""
    findings = _structural_check(doc)
    schema_part = _schema_check(doc) if isinstance(doc, dict) else []
    structural_ids = {(f[1], f[2], f[3]) for f in findings}
    findings += [f for f in schema_part if (f[1], f[2], f[3]) not in structural_ids]
    if any(f[0] == "error" for f in findings):
        return findings

    def err(rule, i, msg):
        findings.append(("error", rule, str(i), msg))

    feats = {f["id"]: f for f in doc["features"]}
    modes = {f.get("mode") or f["id"] for f in feats.values()}
    edges = _lst(doc.get("edges"))
    wp_dir = Path(doc.get("_dir") or ".") / "wp"
    check_wp = wp_dir.is_dir()

    def wp_exists(wp):
        return (wp_dir / f"{wp}.md").is_file()

    for f in feats.values():
        for wp in _lst(f.get("wps")):
            if check_wp and not wp_exists(wp):
                err("fg-unknown-ref", f["id"], f"wps entry {wp} has no wp/{wp}.md")
    for e in edges:
        for end in ("from", "to"):
            if e[end] not in feats:
                err("fg-unknown-ref", e["id"], f"edge `{end}` names unknown feature {e[end]}")
        if e["kind"] == "hard":
            if not e.get("contract"):
                err("fg-edge-contract", e["id"], "hard edge has no `contract`")
            elif e["from"] in feats and e["contract"] not in _lst(feats[e["from"]].get("contracts")):
                err("fg-edge-contract", e["id"],
                    f"contract {e['contract']} is not in feature {e['from']}'s `contracts`")
            if not _lst(e.get("obligations")) and not e.get("no_obligation"):
                err("fg-edge-obligation", e["id"], "hard edge has neither `obligations` nor `no_obligation`")
        for o in _lst(e.get("obligations")):
            if o["owner"] not in feats:
                err("fg-unknown-ref", o["id"], f"obligation owner {o['owner']} is an unknown feature")
            if "na" in o:
                continue
            if not o.get("wp"):
                err("fg-ob-wp", o["id"], "obligation has no `wp`")
            elif check_wp and not wp_exists(o["wp"]):
                err("fg-unknown-ref", o["id"], f"obligation wp {o['wp']} has no wp/{o['wp']}.md")
            refs = _lst(o.get("verify"))
            if not refs:
                err("fg-ob-verify", o["id"], "obligation has no verify ref")
            for ref in refs:
                if not isinstance(ref, str) or not resolve_ref(doc, ref):
                    err("fg-ob-verify", o["id"], f"verify ref {ref!r} does not resolve")

    cyc = _find_cycle(list(feats), [(e["from"], e["to"]) for e in edges if e["kind"] == "hard"])
    if cyc:
        err("fg-cycle", cyc[0], "hard-edge cycle: " + " -> ".join(cyc))

    idx = _index(doc)
    all_insts = [i for ent in idx.values() for i in ent["instances"].values()]
    for c in _lst(doc.get("combos")):
        if c["supported"] and not any(i.get("mode") == testset_modes.combo_key(c["id"]) for i in all_insts):
            err("fg-combo-instance", c["id"], "supported combo has no instance in any testset expansion")

    covered = {o.get("catalog") for e in edges for o in _lst(e.get("obligations")) if o.get("catalog")}
    try:
        catalog = testset_modes.load_catalog()
    except OSError:
        catalog = {}
    for pair in _lst(catalog.get("pairs")):
        pm = _lst(pair.get("modes"))
        if pm and all(m in modes for m in pm) and pair.get("id") not in covered:
            err("fg-catalog-uncovered", pair.get("id"),
                f"catalog pair {pair.get('id')} has no obligation with that `catalog` id "
                f"({pair.get('summary', '')})")

    for f in feats.values():
        di = f.get("default_instance")
        if not di:
            err("fg-default-instance", f["id"], "feature has no `default_instance`")
            continue
        hit = _lookup(doc, di) if isinstance(di, str) else None
        if hit is None:
            err("fg-default-instance", f["id"], f"default_instance {di!r} does not resolve")
            continue
        if hit[1] is not None:
            for msg in testset_modes.conflicts(hit[1], hit[0]["catalog"]):
                err("fg-default-conflict", f["id"], f"default_instance {di}: {msg}")
    return findings


def lint(path) -> list:
    return lint_doc(load(path))


# ---- CLI ------------------------------------------------------------------------------

def cmd_lint(args) -> int:
    findings = lint(args.path)
    if args.json:
        print(json.dumps([{"level": l, "rule": r, "id": i, "message": m} for l, r, i, m in findings]))
    else:
        for level, rule, fid, msg in findings:
            print(f"{level.upper()} {rule} {fid}: {msg}")
    return 1 if any(f[0] == "error" for f in findings) else 0


def _add_lint(sub) -> None:
    p = sub.add_parser("lint", help="lint a feature graph")
    p.add_argument("path", help="graph file or task directory")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_lint)


def cmd_subtasks(args) -> int:
    import feature_graph_state  # imported here: that module imports this one

    graph_path_ = graph_path(args.path)
    if not graph_path_.is_file():
        _die(f"no graph file at {graph_path_}")
    res = feature_graph_state.sync_subtasks(args.path)
    print(" ".join(f"{k}={res[k]}" for k in ("added", "adopted", "cancelled", "unchanged")))
    for line in res["errors"]:
        print(f"error: {line}", file=sys.stderr)
    return 1 if res["errors"] else 0


def _add_subtasks(sub) -> None:
    p = sub.add_parser("subtasks", help="write core, freeze and obligation items to the subtasks ledger")
    p.add_argument("path", help="graph file or task directory")
    p.set_defaults(func=cmd_subtasks)


def cmd_status(args) -> int:
    import feature_graph_state

    doc = feature_graph_state.status_doc(args.path)
    print(json.dumps(doc) if args.json else feature_graph_state.format_table(doc))
    return 0


def _add_status(sub) -> None:
    p = sub.add_parser("status", help="feature and obligation states from the ledger and validation records")
    p.add_argument("path", help="graph file or task directory")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_status)


# Subcommand table: name -> function that registers the parser. Later WPs append entries.
SUBCOMMANDS = {"lint": _add_lint, "subtasks": _add_subtasks, "status": _add_status}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd")
    for add in SUBCOMMANDS.values():
        add(sub)
    try:
        args = ap.parse_args(argv)
    except SystemExit as exc:
        return 2 if exc.code else 0
    if not getattr(args, "func", None):
        ap.print_usage(sys.stderr)
        return 2
    return args.func(args)


if __name__ == "__main__":
    if sys.platform == "win32":
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
