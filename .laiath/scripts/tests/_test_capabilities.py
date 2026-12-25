#!/usr/bin/env python3
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for .laiath/scripts/capabilities.py (V01)."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import capabilities as cap  # noqa: E402


def row(name: str) -> None:
    print(f"capabilities {name} ok")


def main() -> int:
    g = cap.load_graph()
    assert len(cap.CAPABILITY_IDS) == 17, cap.CAPABILITY_IDS
    f = cap.validate_graph(g)
    assert f == [], f
    bad = copy.deepcopy(g)
    bad["nodes"][0]["depends_on"] = ["thinking"]
    assert any("cycle" in x for x in cap.validate_graph(bad))
    bad = copy.deepcopy(g)
    bad["nodes"][1]["depends_on"] = ["nope"]
    assert any("unknown" in x for x in cap.validate_graph(bad))
    bad = copy.deepcopy(g)
    bad["nodes"][1]["preconditions"][0]["anchor"] = "no/such/file.rs:1"
    assert any("anchor" in x for x in cap.validate_graph(bad))
    row("graph-valid")

    deps = {n["id"]: n["depends_on"] for n in g["nodes"]}
    assert "radix_cache" not in deps["batched_decode"]
    assert "batched_decode" not in deps["radix_cache"]
    row("no-batched-radix-edge")

    new = {"moe_expert_offload", "chunk_prefill", "cascaded_decode", "scheduler"}
    byid = {n["id"]: n for n in g["nodes"]}
    assert new <= set(byid) and all(byid[i]["api_gated"] is False for i in new)
    assert [i for i in byid if byid[i].get("status") == "planned"] == ["cascaded_decode"]
    assert cap.direction_of("scheduler", g) == "concurrency" and cap.direction_of("core", g) == "ar"
    assert cap.direction_of("offload", g) == "offload" and "offload" in cap.LAYERS
    for ly in cap.LAYERS:
        assert cap.direction_of(ly, g) is not None, ly
    bad = copy.deepcopy(g)  # negative: a layer missing from every direction
    bad["directions"]["ar"].remove("core")
    assert any("core" in x and "exactly one" in x for x in cap.validate_graph(bad))
    bad = copy.deepcopy(g)  # negative: a layer in two directions
    bad["directions"]["kv"].append("cache")
    assert any("cache" in x and "exactly one" in x for x in cap.validate_graph(bad))
    pos = copy.deepcopy(g)  # positive: add a direction + layer, no code change
    cap.LAYERS = cap.LAYERS + ("newlayer",)
    try:
        pos["directions"]["newdir"] = ["newlayer"]
        pos["nodes"].append(dict(copy.deepcopy(byid["scheduler"]), id="newnode", layer="newlayer"))
        assert cap.validate_graph(pos) == [], cap.validate_graph(pos)
        assert cap.directions(pos)["newdir"] == ["newlayer"] and cap.direction_of("newnode", pos) == "newdir"
    finally:
        cap.LAYERS = cap.LAYERS[:-1]
    row("directions graph")

    rows = [{"id": i, "state": "include"} for i in
            ("ar_decode", "thinking", "tool_calling", "logprobs", "long_context", "batched_decode", "radix_cache")]
    rows += [{"id": "vision", "state": "n/a"}, {"id": "mtp_spec", "state": "excluded"}]
    st = cap.derive_roadmap(rows, g, ["p1"])
    assert set(st[0]["capabilities"]) == {"ar_decode", "thinking", "tool_calling", "logprobs", "long_context"}, st[0]
    seen = set()
    for i, s in enumerate(st):
        if i:
            assert s["depends_on"] and set(s["depends_on"]) <= seen, s
        seen.add(s["id"])
    allc = [c for s in st for c in s["capabilities"]]
    assert "vision" not in allc and "mtp_spec" not in allc
    assert any("platforms: p1" in c for s in st for c in s["exit_criteria"])
    assert "vision=n/a" in st[-1]["exit_criteria"][-1]
    # deferred rows are staged work: a table already in stage-1 shape derives the same stages
    shaped = [dict(r, state="deferred") if r["id"] in ("batched_decode", "radix_cache") else r for r in rows]
    assert [s["capabilities"] for s in cap.derive_roadmap(shaped, g, ["p1"])] == [s["capabilities"] for s in st]
    row("derive-roadmap")
    # fit_verdict no-fit: offload ids join S1; None/fit/unknown unchanged
    orows = rows + [{"id": "moe_expert_offload", "state": "include"}]
    base = cap.derive_roadmap(orows, g, ["p1"])
    assert "moe_expert_offload" not in base[0]["capabilities"] and any(
        s_["capabilities"] == ["moe_expert_offload"] for s_ in base[1:]), base
    for v in ("fit", "unknown", None):
        assert cap.derive_roadmap(orows, g, ["p1"], v) == base, v
    for v in ("no-fit",):
        fs = cap.derive_roadmap(orows, g, ["p1"], v)
        assert "moe_expert_offload" in fs[0]["capabilities"], fs
        assert not any("moe_expert_offload" in s_["capabilities"] for s_ in fs[1:]), fs
        assert fs[0]["title"] == base[0]["title"] and len(fs) == len(base) - 1, fs
    row("derive-roadmap-fit-verdict")
    # perf_session flags (U-WP29a-1, U-WP29a-2)
    sk = sorted(n["id"] for n in g["nodes"] if n["perf_session"] == "skipped")
    assert sk == sorted(["thinking", "tool_calling", "streaming", "completions_api", "logprobs"]), sk
    rq = sorted(n["id"] for n in g["nodes"] if n["perf_session"] == "required")
    assert rq == sorted(["ar_decode", "batched_decode", "max_concurrency", "long_context", "mtp_spec",
                         "radix_cache", "turboquant_kv", "vision", "moe_expert_offload", "chunk_prefill",
                         "cascaded_decode", "scheduler"]), rq
    bad = copy.deepcopy(g)
    del bad["nodes"][0]["perf_session"]
    assert any("perf_session" in x for x in cap.validate_graph(bad))
    sps = cap.stage_perf_session
    assert sps({"capabilities": ["thinking", "tool_calling"]}, [], g)[0] == "skipped"
    assert sps({"capabilities": ["ar_decode", "thinking"]}, [], g)[0] == "required"
    assert sps({"capabilities": ["thinking", "ar_decode"]}, [], g)[0] == "required"
    assert sps({"capabilities": []}, [], g)[0] == "required"
    assert sps({}, [], g)[0] == "required"
    assert sps({"capabilities": ["unknown_cap"]}, [], g)[0] == "required"
    assert sps({"capabilities": ["radix_cache"]}, [{"id": "radix_cache", "perf_session": "skipped"}], g)[0] == "skipped"
    assert sps({"capabilities": ["streaming", "thinking"]}, [{"id": "thinking", "perf_session": "required"}], g)[0] == "required"
    assert sps({"capabilities": ["thinking", "ar_decode"]}, [], g)[1] == {"thinking": "skipped", "ar_decode": "required"}
    row("perf-session")
    assert cap.FEATURE_PATHS == ("ar", "spec_solo", "batch")
    assert cap.PATH_PARTS["batch"] == ("cb_ar", "cb_spec")
    assert cap.SCORE_ROWS[0] == "basic_ar" and cap.SCORE_ROWS[-1] == "extra" and len(cap.SCORE_ROWS) == 8
    fx = SCRIPTS.parents[1] / "skills" / "governance" / "harness-monitor" / "tests" / "fixtures" / "score_totals_cases.json"
    for c in json.loads(fx.read_text(encoding="utf-8")):
        assert cap.score_totals(c["score"])["total"] == c["total"], c["name"]
    assert cap.score_totals(None)["total"] == 0
    assert sps({"path": "ar", "capabilities": ["thinking", "tool_calling"]}, [], g)[0] == "required"
    row("path-vocabulary")
    assert sps({"path": "spec_solo", "perf_session": "skipped", "capabilities": ["ar_decode"]}, [], g) == ("skipped", {"path:spec_solo": "skipped"})
    assert sps({"path": "spec_solo", "capabilities": ["ar_decode"]}, [], g)[0] == "required"
    assert sps({"path": "ar"}, [], g) == ("required", {})
    assert sps({"capabilities": ["thinking", "tool_calling"]}, [], g)[0] == "skipped"
    rs = cap.roadmap_sessions({"roadmap": [{"id": "S1", "path": "spec_solo", "perf_session": "skipped", "capabilities": ["ar_decode"]}]})
    assert rs[1]["session"] == "perf" and rs[1]["skip_reason"] == "path:spec_solo=skipped" and rs[1]["capabilities"] == [], rs
    row("path-perf-skip")

    # R1: spec before concurrency, batched_decode stage_after mtp_spec (soft edge)
    assert cap.LAYERS.index("spec") < cap.LAYERS.index("concurrency") < cap.LAYERS.index("spec_draft")
    assert cap.LEGACY_LAYERS.index("concurrency") < cap.LEGACY_LAYERS.index("spec") and "spec_draft" not in cap.LEGACY_LAYERS
    assert byid["batched_decode"]["stage_after"] == ["mtp_spec"]
    assert cap.directions(g)["spec"] == ["spec", "spec_draft"]
    both = [{"id": i, "state": "include"} for i in ("ar_decode", "batched_decode", "mtp_spec")]
    new_st = cap.derive_roadmap(both, g)
    by_cap = {c: s for s in new_st for c in s["capabilities"]}
    sid = lambda s: int(s["id"][1:])  # noqa: E731
    assert sid(by_cap["mtp_spec"]) < sid(by_cap["batched_decode"]), new_st
    assert by_cap["mtp_spec"]["id"] in by_cap["batched_decode"]["depends_on"], new_st
    only = cap.derive_roadmap([r for r in both if r["id"] != "mtp_spec"], g)  # no mtp stage: no edge
    assert [s["capabilities"] for s in only] == [["ar_decode"], ["batched_decode"]] and only[1]["depends_on"] == ["S1"], only
    leg = cap.derive_roadmap(both, g, stage_rules=False)  # legacy: concurrency first, no stage_after edge
    lby = {c: s for s in leg for c in s["capabilities"]}
    assert sid(lby["batched_decode"]) < sid(lby["mtp_spec"]), leg
    assert lby["batched_decode"]["depends_on"] == ["S1"] and lby["mtp_spec"]["depends_on"] == ["S1"], leg
    row("stage-after")

    # R2: a dflash node of the empty spec_draft layer stages after the concurrency stage and depends on it
    dg = copy.deepcopy(g)
    dg["nodes"].append(dict(copy.deepcopy(byid["mtp_spec"]), id="dflash", layer="spec_draft",
                            stage_after=["batched_decode"], depends_on=["ar_decode"]))
    assert cap.validate_graph(dg) == [], cap.validate_graph(dg)
    drows = both + [{"id": "dflash", "state": "include"}]
    dst = cap.derive_roadmap(drows, dg)
    dby = {c: s for s in dst for c in s["capabilities"]}
    assert sid(dby["batched_decode"]) < sid(dby["dflash"]), dst
    assert dby["batched_decode"]["id"] in dby["dflash"]["depends_on"], dst
    assert not any(s["capabilities"] == [] for s in new_st)  # empty spec_draft layer makes no stage
    row("spec-draft-layer")

    # validate_graph negatives for stage_after
    bad = copy.deepcopy(g)
    next(n for n in bad["nodes"] if n["id"] == "batched_decode")["stage_after"] = ["nope"]
    assert any("stage_after unknown" in x for x in cap.validate_graph(bad))
    bad = copy.deepcopy(g)
    next(n for n in bad["nodes"] if n["id"] == "batched_decode")["stage_after"] = ["batched_decode"]
    assert any("itself" in x for x in cap.validate_graph(bad))
    bad = copy.deepcopy(g)  # forward layer: mtp_spec (spec) after vision (later layer)
    next(n for n in bad["nodes"] if n["id"] == "mtp_spec")["stage_after"] = ["vision"]
    assert any("earlier layer" in x for x in cap.validate_graph(bad))
    row("stage-after-negatives")

    # R3: opt-in nodes
    assert [n["id"] for n in g["nodes"] if n.get("opt_in")] == ["turboquant_kv"]
    row("opt-in-nodes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
