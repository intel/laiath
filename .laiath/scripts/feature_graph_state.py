# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Feature graph state: generate subtask items from the graph and compute the status document.

`sync_subtasks(path)` writes the ledger only through `subtasks.main` and is idempotent by title
marker (`[fg:core:<feature>:<WP>]`, `[fg:freeze:<contract>]`, `[fg:ob:<obligation id>]`); a completed
item is never edited. `status_doc(path)` derives feature and obligation states from the ledger and
the validation records (`validation_status.status_now`); it is read-only.
"""
from __future__ import annotations

import io
import re
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import feature_graph  # noqa: E402
import subtasks  # noqa: E402
import testset_modes  # noqa: E402

STATUS_SCHEMA = "laiath.feature-graph-status/v1"
MARKER_RE = re.compile(r"^\[fg:[^\]]+\]")
OB_STATES = ("open", "wp-assigned", "implemented", "verified")


# ---- plan of nodes --------------------------------------------------------------------

def _est_calls(wp_file: Path):
    try:
        first = wp_file.read_text(encoding="utf-8").splitlines()[0]
    except (OSError, IndexError):
        return None
    m = re.match(r"est_calls:\s*(\d+)\s*$", first)
    return int(m.group(1)) if m and int(m.group(1)) >= 1 else None


def _brief(graph: dict, wp):
    """(repo-relative brief path, est_calls) when `wp/<wp>.md` exists inside the repo, else (None, None)."""
    if not wp:
        return None, None
    f = Path(graph.get("_dir") or ".") / "wp" / f"{wp}.md"
    if not f.is_file():
        return None, None
    try:
        return subtasks.normalize_brief(str(f)), _est_calls(f)
    except subtasks.SubtasksError:
        return None, None


def _plan(graph: dict) -> list:
    """Nodes in creation order: core, freeze, obligation. `deps` are markers of other nodes."""
    feats = {f["id"]: f for f in graph["features"]}
    nodes = []
    core_of: dict = {}
    for f in graph["features"]:
        for wp in f.get("wps") or []:
            marker = f"[fg:core:{f['id']}:{wp}]"
            brief, est = _brief(graph, wp)
            nodes.append({"kind": "core", "marker": marker, "title": f"{marker} {f['id']} core {wp}",
                          "wp": wp, "brief": brief, "est": est, "owner": "implement",
                          "item_kind": "implement", "deps": [], "feature": f["id"], "label": f"{f['id']}:{wp}"})
            core_of.setdefault(f["id"], []).append(marker)
    freeze_of: dict = {}
    for f in graph["features"]:
        for c in f.get("contracts") or []:
            if c in freeze_of:
                continue
            marker = f"[fg:freeze:{c}]"
            freeze_of[c] = marker
            nodes.append({"kind": "freeze", "marker": marker, "title": f"{marker} freeze contract {c}",
                          "wp": None, "brief": None, "est": None, "owner": "main", "item_kind": "validate",
                          "deps": list(core_of.get(f["id"], [])), "feature": f["id"], "label": c})
    for e in graph.get("edges") or []:
        for o in e.get("obligations") or []:
            if "na" in o or not o.get("wp"):
                continue  # na: covered; no wp: `open`, nothing to implement yet
            marker = f"[fg:ob:{o['id']}]"
            deps = [freeze_of[e["contract"]]] if e.get("contract") in freeze_of else []
            deps += core_of.get(o["owner"], []) if o["owner"] in feats else []
            brief, est = _brief(graph, o.get("wp"))
            nodes.append({"kind": "ob", "marker": marker, "title": f"{marker} {o['id']}",
                          "wp": o.get("wp"), "brief": brief, "est": est, "owner": "implement",
                          "item_kind": "implement", "deps": deps, "feature": o["owner"], "label": o["id"]})
    return nodes


def _ledger_path(graph: dict) -> Path:
    try:
        return subtasks.resolve_subtasks_file()
    except subtasks.SubtasksError:
        return Path(graph.get("_dir") or ".") / "subtasks.json"


def _find_item(data: dict, node: dict):
    """The ledger item of a node: marker title first, then the brief; cancelled items never match."""
    for item in data.get("items", {}).values():
        if item.get("status") != "cancelled" and (item.get("title") or "").startswith(node["marker"]):
            return item, "marker"
    if node["brief"]:
        item = subtasks.find_item_by_brief(data, node["brief"])
        if item is not None:
            return item, "brief"
    return None, None


def _cli(argv: list) -> tuple:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = subtasks.main(argv)
    return rc, out.getvalue().strip(), err.getvalue().strip()


# ---- sync -----------------------------------------------------------------------------

def sync_subtasks(path) -> dict:
    graph = feature_graph.load(path)
    nodes = _plan(graph)
    led = _ledger_path(graph)
    res = {"added": 0, "adopted": 0, "cancelled": 0, "unchanged": 0, "errors": []}
    ids: dict = {}  # marker -> item id of this run

    for node in nodes:
        data = subtasks.load_ledger(led)
        item, _how = _find_item(data, node)
        want = []
        for m in node["deps"]:
            dep = ids.get(m)
            if dep and dep not in want and (item is None or dep != item["id"]):
                want.append(dep)
        if item is None:
            argv = ["add", node["title"], "--owner", node["owner"], "--kind", node["item_kind"]]
            if want:
                argv += ["--depends-on", ",".join(want)]
            if node["brief"]:
                argv += ["--brief", node["brief"]]
                if node["est"]:
                    argv += ["--est-calls", str(node["est"])]
            rc, out, err = _cli(argv)
            if rc != 0 or not out:
                res["errors"].append(f"{node['marker']}: {err or 'add failed'}")
                continue
            ids[node["marker"]] = out.split()[-1]
            res["added"] += 1
            continue
        ids[node["marker"]] = item["id"]
        if item.get("status") in ("completed", "cancelled"):
            res["unchanged"] += 1
            continue
        missing = [d for d in want if d not in (item.get("depends_on") or [])]
        if not missing:
            res["unchanged"] += 1
            continue
        rc, _out, err = _cli(["edit", item["id"], "--add-depends-on", ",".join(missing)])
        if rc != 0:
            res["errors"].append(f"{node['marker']}: {err}")
        else:
            res["adopted"] += 1

    live = {n["marker"] for n in nodes}
    for item in subtasks.load_ledger(led).get("items", {}).values():
        m = MARKER_RE.match(item.get("title") or "")
        if not m or not m.group(0).startswith("[fg:") or m.group(0) in live:
            continue
        if item.get("status") in ("completed", "cancelled"):
            continue
        rc, _out, err = _cli(["set", item["id"], "cancelled", "--note",
                              f"feature graph: {m.group(0)[1:-1]} removed"])
        if rc != 0:
            res["errors"].append(f"{m.group(0)}: {err}")
        else:
            res["cancelled"] += 1
    return res


# ---- status ---------------------------------------------------------------------------

def _record_of(entry) -> str:
    if entry is None:
        return "no-record"
    state, outcome = entry.get("state"), entry.get("last_outcome")
    if state == "fresh" and outcome == "PASS":
        need = entry.get("passes_needed") or 1
        return "fresh-pass" if (entry.get("fresh_pass_count") or 0) >= need else "not-run"
    if state == "fresh" and outcome == "FAIL":
        return "fail"
    if state == "stale":
        return "stale"
    return "not-run"


def _load_records(graph: dict, lint: list) -> dict:
    """Per testset name: {case id: entry} or None (no testset or unreadable)."""
    import validation_status  # heavy module: imported only when a graph is read

    out: dict = {}
    for name, tdir in feature_graph._testset_dirs(graph).items():
        try:
            st = validation_status.status_now(tdir)
        except (SystemExit, Exception):  # malformed yaml makes _load_testset call sys.exit(2)
            lint.append({"level": "warning", "rule": "fg-status-unreadable", "id": name or ".",
                         "msg": f"validation status of testset {name or '.'} could not be read"})
            out[name] = None
            continue
        if st is None:
            out[name] = None
            continue
        entries: dict = {}
        for bucket in (st.get("taxonomy") or {}).values():
            for lst in (bucket or {}).values():
                for ent in lst or []:
                    if isinstance(ent, dict) and "id" in ent:
                        entries[str(ent["id"])] = ent
        out[name] = entries
    return out


def _ref_record(graph: dict, records: dict, ref) -> dict:
    hit = feature_graph._lookup(graph, ref) if isinstance(ref, str) else None
    if hit is None:
        return {"ref": ref, "resolved": False, "record": "no-record"}
    name, case, combo = feature_graph._split_ref(graph, ref)
    if combo is not None:  # instances are not runnable in step 1
        return {"ref": ref, "resolved": True, "record": "no-record"}
    ents = records.get(name)
    return {"ref": ref, "resolved": True, "record": _record_of(ents.get(case) if ents else None)}


def status_doc(path) -> dict:
    empty = {"schema": STATUS_SCHEMA, "present": False, "graph": None, "lint": [], "features": [],
             "contracts": [], "edges": [], "combos": [],
             "counts": {"features": {}, "obligations": {**dict.fromkeys(OB_STATES, 0), "na": 0}}}
    gp = feature_graph.graph_path(path)
    if not gp.is_file():
        return empty
    try:
        graph = feature_graph.read_graph(gp)
        raw_lint = feature_graph.lint_doc(graph)
    except (SystemExit, ValueError) as exc:
        graph, raw_lint = None, [("error", "fg-load", gp.name, str(exc))]
    except Exception as exc:  # a graph the structural check did not catch must not break status
        graph, raw_lint = None, [("error", "fg-schema", gp.name, f"graph could not be checked: {exc!r}")]
    lint = [{"level": l, "rule": r, "id": i, "msg": m} for l, r, i, m in raw_lint]
    if graph is None or any(x["level"] == "error" and x["rule"] in ("fg-schema", "fg-load") for x in lint):
        return {**empty, "present": True, "graph": gp.as_posix(), "lint": lint}
    nodes = _plan(graph)
    try:
        data = subtasks.load_ledger(_ledger_path(graph))
    except Exception:
        data = {"items": {}}
    node_item = {n["marker"]: _find_item(data, n)[0] for n in nodes}
    records = _load_records(graph, lint)
    if _ledger_path(graph).is_file():
        for f in graph["features"]:
            if not any(node_item[n["marker"]] for n in nodes if n["kind"] == "core" and n["feature"] == f["id"]):
                lint.append({"level": "warning", "rule": "fg-feature-untracked", "id": f["id"],
                             "msg": f"feature {f['id']} has no item in the subtasks ledger"})

    def item_status(marker):
        it = node_item.get(marker)
        return it["status"] if it else "pending"

    owned_obs: dict = {}
    edges_out = []
    for e in graph.get("edges") or []:
        obs = []
        for o in e.get("obligations") or []:
            ob = {"id": o["id"], "owner": o["owner"], "wp": o.get("wp", ""), "item": "",
                  "catalog": o.get("catalog", ""), "na": o.get("na"), "verify": []}
            if "na" in o:
                ob["state"] = "na"
            else:
                it = node_item.get(f"[fg:ob:{o['id']}]")
                ob["item"] = it["id"] if it else ""
                ob["verify"] = [_ref_record(graph, records, r) for r in o.get("verify") or []]
                if not o.get("wp"):
                    ob["state"] = "open"
                elif not it or it["status"] != "completed":
                    ob["state"] = "wp-assigned"
                elif ob["verify"] and all(v["record"] == "fresh-pass" for v in ob["verify"]):
                    ob["state"] = "verified"
                else:
                    ob["state"] = "implemented"
            owned_obs.setdefault(o["owner"], []).append(ob)
            obs.append(ob)
        edges_out.append({"id": e["id"], "from": e["from"], "to": e["to"], "kind": e["kind"],
                          "contract": e.get("contract", ""), "obligations": obs})

    contracts_out = []
    freeze_done: dict = {}
    for n in nodes:
        if n["kind"] == "freeze":
            it = node_item.get(n["marker"])
            done = bool(it and it["status"] == "completed")
            contracts_out.append({"id": n["label"], "owner": n["feature"], "item": it["id"] if it else "",
                                  "state": "frozen" if done else "open"})
            freeze_done.setdefault(n["feature"], []).append(done)

    feats_out = []
    feat_states = []
    for f in graph["features"]:
        core = [n for n in nodes if n["kind"] == "core" and n["feature"] == f["id"]]
        items = [{"wp": n["wp"], "item": (node_item[n["marker"]] or {}).get("id", ""),
                  "status": item_status(n["marker"])} for n in core]
        tracked = [i["status"] for i in items] + ["completed" if x else "pending"
                                                  for x in freeze_done.get(f["id"], [])]
        if not tracked or all(s == "pending" for s in tracked):
            state = "pending"
        elif all(s == "completed" for s in tracked):
            state = "contract-frozen"
        else:
            state = "in-progress"
        if state == "contract-frozen":
            obs_ok = all(o["state"] in ("verified", "na") for o in owned_obs.get(f["id"], []))
            di = f.get("default_instance")
            di_rec = _ref_record(graph, records, di) if isinstance(di, str) else None
            if obs_ok and di_rec and di_rec["record"] == "fresh-pass":
                state = "done"
        feat_states.append(state)
        feats_out.append({"id": f["id"], "mode": f.get("mode") or f["id"], "phase": f.get("phase", ""),
                          "default": f.get("default", ""), "state": state, "items": items})

    combos_out = []
    idx = feature_graph._index(graph)
    for c in graph.get("combos") or []:
        key = testset_modes.combo_key(c["id"])
        insts = sorted(i for ent in idx.values() for i, inst in ent["instances"].items()
                       if inst.get("mode") == key)
        combos_out.append({"id": c["id"], "supported": c["supported"], "reason": c.get("reason"),
                           "instances": insts})

    counts_f: dict = {}
    for s in feat_states:
        counts_f[s] = counts_f.get(s, 0) + 1
    counts_o = {**dict.fromkeys(OB_STATES, 0), "na": 0}
    for e in edges_out:
        for o in e["obligations"]:
            counts_o[o["state"]] += 1
    return {"schema": STATUS_SCHEMA, "present": True, "graph": gp.as_posix(), "lint": lint,
            "features": feats_out, "contracts": contracts_out, "edges": edges_out, "combos": combos_out,
            "counts": {"features": counts_f, "obligations": counts_o}}


def format_table(doc: dict) -> str:
    if not doc.get("present"):
        return "no feature graph"
    lines = [f"graph: {doc['graph']}", "FEATURE          STATE            PHASE  ITEMS"]
    for f in doc["features"]:
        its = ",".join(f"{i['item'] or '-'}:{i['status']}" for i in f["items"]) or "-"
        lines.append(f"{f['id']:<16} {f['state']:<16} {f['phase'] or '-':<6} {its}")
    lines.append("OBLIGATION                                STATE        VERIFY")
    for e in doc["edges"]:
        for o in e["obligations"]:
            v = ",".join(f"{r['ref']}={r['record']}" for r in o["verify"]) or "-"
            lines.append(f"{o['id']:<41} {o['state']:<12} {v}")
    lines.append("obligations: " + " ".join(f"{k}={v}" for k, v in doc["counts"]["obligations"].items()))
    for f in doc["lint"]:
        lines.append(f"{f['level'].upper()} {f['rule']} {f['id']}: {f['msg']}")
    return "\n".join(lines)
