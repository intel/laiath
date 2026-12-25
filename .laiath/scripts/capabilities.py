#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Capability graph helper (stdlib only): load/validate docs/architecture/capability-graph.json
and derive a staged roadmap from capability rows."""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GRAPH_PATH = REPO_ROOT / "docs" / "architecture" / "capability-graph.json"
REGISTRY_PATH = REPO_ROOT / "docs" / "features" / "feature-registry.yaml"
SCHEMA = "laiath.capability-graph/v1"
LAYERS = ("core", "api", "cache", "spec", "concurrency", "spec_draft", "context", "kv", "vision", "offload")
# Stage order of scopes sealed before ROADMAP_RULES_SINCE (scope_validate.py); spec_draft is empty there.
LEGACY_LAYERS = ("core", "api", "cache", "concurrency", "spec", "context", "kv", "vision", "offload")
STAGE1_LAYERS = ("core", "api", "context")
_ID_RE = re.compile(r"^[a-z][a-z0-9_]*$")
PERF_SESSION = ("required", "skipped")
FEATURE_PATHS = ("ar", "spec_solo", "batch")
PATH_PARTS = {"ar": ("ar",), "spec_solo": ("spec_solo",), "batch": ("cb_ar", "cb_spec")}
PATH_TITLES = {"ar": "AR path", "spec_solo": "speculative decoding solo path", "batch": "batching path"}
SCORE_ROWS = ("basic_ar", "spec_decode", "prefix_cache", "concurrency", "offload", "kv_cache", "modality", "extra")


def _num(v) -> float | int:
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) else 0


def score_totals(score) -> dict:
    """Per-row engine+kernel sums and totals of a path stage `score`; malformed rows/values count as 0."""
    by_row: dict = {}
    for r in (score or {}).get("rows") or [] if isinstance(score, dict) else []:
        if isinstance(r, dict):
            by_row[r.get("row")] = r
    rows, eng, ker = {}, 0, 0
    for name in SCORE_ROWS:
        r = by_row.get(name, {})
        e, k = _num(r.get("engine")), _num(r.get("kernel"))
        rows[name] = e + k
        eng += e
        ker += k
    return {"rows": rows, "engine": eng, "kernel": ker, "total": eng + ker}


def load_graph(path: Path | None = None) -> dict:
    return json.loads(Path(path or GRAPH_PATH).read_text(encoding="utf-8"))


def _ids(graph: dict) -> list:
    return [n.get("id") for n in graph.get("nodes", [])]


CAPABILITY_IDS: tuple = tuple(_ids(load_graph())) if GRAPH_PATH.exists() else ()


def directions(graph: dict | None = None) -> dict:
    """direction name -> list of layers (top-level `directions` of the graph)."""
    graph = graph or load_graph()
    return {k: list(v) for k, v in graph.get("directions", {}).items()}


def direction_of(layer_or_node: str, graph: dict | None = None) -> str | None:
    """Direction of a layer name, or of a node id (via its layer); None if unknown."""
    graph = graph or load_graph()
    for n in graph.get("nodes", []):
        if n.get("id") == layer_or_node:
            layer_or_node = n.get("layer")
            break
    for d, layers in directions(graph).items():
        if layer_or_node in layers:
            return d
    return None


def perf_session(cid: str, row: dict | None = None, graph: dict | None = None) -> str:
    """Effective perf-session flag: row `perf_session`, else the node field, else `required`."""
    if row and row.get("perf_session") in PERF_SESSION:
        return row["perf_session"]
    graph = graph or load_graph()
    for n in graph.get("nodes", []):
        if n.get("id") == cid and n.get("perf_session") in PERF_SESSION:
            return n["perf_session"]
    return "required"


def stage_perf_session(stage: dict, rows: list, graph: dict | None = None) -> tuple:
    """(`skipped` only when the stage has capabilities and all are skipped, else `required`; {cid: flag}).
    A path stage skips its perf session only by its own `perf_session: skipped` key (flags `{"path:<path>": "skipped"}`)."""
    if "path" in stage:
        if stage.get("perf_session") == "skipped":
            return "skipped", {"path:%s" % stage.get("path"): "skipped"}
        graph = graph or load_graph()
        by_id = {r.get("id"): r for r in (rows or []) if isinstance(r, dict)}
        return "required", {c: perf_session(c, by_id.get(c), graph) for c in stage.get("capabilities") or []}
    graph = graph or load_graph()
    by_id = {r.get("id"): r for r in (rows or []) if isinstance(r, dict)}
    caps = stage.get("capabilities") or []
    flags = {c: perf_session(c, by_id.get(c), graph) for c in caps}
    skipped = bool(caps) and all(v == "skipped" for v in flags.values())
    return ("skipped" if skipped else "required"), flags


def roadmap_sessions(scope: dict) -> list:
    """Every roadmap session in `epic.cmd_create` handoff order: per stage a quality entry, then a perf entry
    (capabilities = the `required` flags, or [] with `skip_reason` = `cap=flag, ...` when the perf session is skipped)."""
    scope = scope if isinstance(scope, dict) else {}
    rows = scope.get("capabilities") or []
    out: list = []
    for s in scope.get("roadmap") or []:
        if not isinstance(s, dict):
            continue
        verdict, flags = stage_perf_session(s, rows)
        base = {"stage": s.get("id"), "title": s.get("title") or ""}
        out.append({**base, "session": "quality", "capabilities": list(s.get("capabilities") or []), "skip_reason": None})
        if verdict == "required":
            out.append({**base, "session": "perf", "capabilities": [c for c, f in flags.items() if f == "required"],
                        "skip_reason": None})
        else:
            out.append({**base, "session": "perf", "capabilities": [],
                        "skip_reason": ", ".join(f"{c}={f}" for c, f in flags.items())})
    return out


def validate_graph(graph: dict, repo_root: Path | None = None) -> list:
    root = Path(repo_root or REPO_ROOT)
    out: list = []
    if graph.get("schema") != SCHEMA:
        out.append(f"schema must be {SCHEMA}")
    nodes = graph.get("nodes", [])
    seen: set = set()
    for i in _ids(graph):
        if not isinstance(i, str) or not _ID_RE.match(i):
            out.append(f"bad id {i!r}")
        if i in seen:
            out.append(f"duplicate id {i}")
        seen.add(i)
    for n in nodes:
        nid = n.get("id")
        if n.get("layer") not in LAYERS:
            out.append(f"{nid}: bad layer {n.get('layer')!r}")
        if n.get("perf_session") not in PERF_SESSION:
            out.append(f"{nid}: perf_session must be one of {PERF_SESSION}, got {n.get('perf_session')!r}")
        for d in n.get("depends_on", []):
            if d not in seen:
                out.append(f"{nid}: depends_on unknown {d}")
        layer_of = {m.get("id"): m.get("layer") for m in nodes}
        for a in n.get("stage_after", []):
            if a not in seen:
                out.append(f"{nid}: stage_after unknown {a}")
            elif a == nid:
                out.append(f"{nid}: stage_after names itself")
            elif (layer_of.get(a) in LAYERS and n.get("layer") in LAYERS
                  and LAYERS.index(layer_of[a]) >= LAYERS.index(n["layer"])):
                out.append(f"{nid}: stage_after {a} must be in an earlier layer than {n.get('layer')}")
        pres = n.get("preconditions", [])
        if not pres:
            out.append(f"{nid}: no preconditions/anchors")
        for p in pres:
            path = str(p.get("anchor", "")).split(":")[0]
            if not path or not (root / path).is_file():
                out.append(f"{nid}: anchor file missing {path!r}")
    owner: dict = {}
    for d, layers in directions(graph).items():
        for ly in layers:
            owner.setdefault(ly, []).append(d)
    used = {n.get("layer") for n in nodes}
    for ly in sorted(set(LAYERS) | used | set(owner), key=str):
        if len(owner.get(ly, [])) != 1:
            out.append(f"layer {ly}: must be in exactly one direction, found {owner.get(ly, [])}")
    deps = {n.get("id"): list(n.get("depends_on", [])) for n in nodes}
    state: dict = {}

    def visit(x: str) -> bool:
        if state.get(x) == 1:
            return True
        if state.get(x) == 2 or x not in deps:
            return False
        state[x] = 1
        if any(visit(d) for d in deps[x]):
            return True
        state[x] = 2
        return False

    if any(visit(x) for x in list(deps)):
        out.append("depends_on cycle")
    return out


_REG_ID_RE = re.compile(r"^\s*(?:-\s+)?feature_id:\s*['\"]?([^\s'\"#]+)")
_REG_LEVEL_RE = re.compile(r"^\s*claimed_delivery_level:\s*['\"]?([^\s'\"#]+)")


def registry_levels(path: Path | None = None) -> dict:
    """feature_id -> claimed_delivery_level of docs/features/feature-registry.yaml (line scan, stdlib only)."""
    levels: dict = {}
    cur = None
    for line in Path(path or REGISTRY_PATH).read_text(encoding="utf-8").splitlines():
        m = _REG_ID_RE.match(line)
        if m:
            cur = m.group(1)
            levels.setdefault(cur, None)
            continue
        m = _REG_LEVEL_RE.match(line)
        if m and cur is not None:
            levels[cur] = m.group(1)
    return levels


def registry_warnings(graph: dict | None = None, registry_path: Path | None = None) -> list:
    """Warning-level lint, not part of validate_graph: a node with `status: planned` whose `registry_feature`
    maps to a registry feature claiming `implemented`, or a mapping to a feature the registry lacks. The registry
    claim may still be `audit_status: pending`, so a mismatch never blocks a graph edit."""
    graph = graph or load_graph()
    levels = registry_levels(registry_path)
    out: list = []
    for n in graph.get("nodes", []):
        feat = n.get("registry_feature")
        if not feat:
            continue
        if feat not in levels:
            out.append(f"{n.get('id')}: registry_feature {feat!r} is not in the feature registry")
        elif n.get("status") == "planned" and levels[feat] == "implemented":
            out.append(f"{n.get('id')}: graph status is planned but registry feature {feat} "
                       f"claims delivery level implemented")
    return out


def derive_roadmap(rows: list, graph: dict | None = None,
                   platform_ids: list | None = None, fit_verdict: str | None = None,
                   *, stage_rules: bool = True) -> list:
    """Stages from `include` and `deferred` rows (a deferred row is staged work): S1 = the core, api and
    context layers (a single session must work through the whole client API and at long context), then one
    stage per remaining layer in LAYERS order. n/a and excluded rows are listed as not-in-scope in the
    last stage's exit_criteria. `fit_verdict` no-fit only (unknown/fit change nothing): the `offload` layer rows join S1 (the only lever
    when the weights do not fit), so S1 can exit. `stage_after` ids of a node already staged are added to the
    stage's depends_on (soft order). `stage_rules=False` is the legacy derivation (LEGACY_LAYERS, no `stage_after`)."""
    graph = graph or load_graph()
    layers = LAYERS if stage_rules else LEGACY_LAYERS
    node = {n["id"]: n for n in graph["nodes"]}
    inc = [r["id"] for r in rows if r.get("state") in ("include", "deferred")]  # deferred rows still get a stage
    groups: list = []
    s1_layers = STAGE1_LAYERS + ("offload",) if fit_verdict == "no-fit" else STAGE1_LAYERS
    s1 = [i for i in node if i in inc and node[i]["layer"] in s1_layers]
    if s1:
        groups.append(("AR + client API + long context", s1))
    for layer in (x for x in layers if x not in STAGE1_LAYERS):
        ids = [i for i in node if i in inc and node[i]["layer"] == layer and i not in s1]
        if ids:
            groups.append((f"layer {layer}", ids))
    stages: list = []
    where: dict = {}
    for k, (title, ids) in enumerate(groups, 1):
        sid = f"S{k}"
        dep = sorted({where[d] for i in ids for d in node[i]["depends_on"] if d in where})
        if stage_rules:
            dep = sorted(set(dep) | {where[a] for i in ids for a in node[i].get("stage_after", []) if a in where})
        if not dep and stages:
            dep = [stages[-1]["id"]]
        crit = [f"capabilities pass: {', '.join(ids)}"]
        if platform_ids and any(node[i]["platform_sensitive"] for i in ids):
            crit.append("platforms: " + ", ".join(platform_ids))
        stages.append({"id": sid, "title": title, "depends_on": dep,
                       "exit_criteria": crit, "capabilities": list(ids)})
        for i in ids:
            where[i] = sid
    out_of_scope = [f"{r['id']}={r['state']}" for r in rows if r.get("state") not in ("include", "deferred")]
    if stages and out_of_scope:
        stages[-1]["exit_criteria"].append("not in scope: " + ", ".join(out_of_scope))
    return stages


def _roadmap_cli(argv: list) -> int:
    """`capabilities.py roadmap --task <dir>`: print derive_roadmap of the task's scope rows as JSON (exit 0); exit 2 on a
    usage error, exit 1 when scope.json is unreadable or holds no capability rows."""
    import sys
    if len(argv) != 2 or argv[0] != "--task":
        print("usage: capabilities.py roadmap --task <task dir>   (print the derived roadmap stages as JSON)", file=sys.stderr)
        return 2
    task = Path(argv[1])
    try:
        scope = json.loads((task / "scope" / "scope.json").read_text(encoding="utf-8"))
        rows = [r for r in scope["capabilities"] if isinstance(r, dict)]
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"capabilities.py roadmap: cannot read capability rows of {task}/scope/scope.json: {e}", file=sys.stderr)
        return 1
    plats = [p.get("id") for p in (scope.get("platforms") or []) if isinstance(p, dict) and p.get("id")]
    verdict = None
    try:
        v = json.loads((task / "weights-fit.json").read_text(encoding="utf-8"))
        verdict = v.get("verdict") if isinstance(v, dict) else None
    except (OSError, ValueError):
        pass
    print(json.dumps(derive_roadmap(rows, None, plats, verdict), indent=2))
    return 0


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["lint"]:
        for w in registry_warnings():
            print("WARN " + w)
        sys.exit(0)
    if sys.argv[1:2] == ["roadmap"]:
        sys.exit(_roadmap_cli(sys.argv[2:]))
    print("usage: capabilities.py lint | roadmap --task <dir>   (lint: print graph-versus-registry warnings, exit 0; "
          "roadmap: print the derived stages as JSON)", file=sys.stderr)
    sys.exit(2)
