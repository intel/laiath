# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Graph versus feature registry (HG-011): a capability node marked `planned` whose mapped registry feature claims
`implemented` is reported as a warning by capabilities.registry_warnings, never as a validate_graph error (the registry
claim is still `audit_status: pending`). The node gets the mapping from its `registry_feature` field."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))
import capabilities as cap  # noqa: E402

REGISTRY = """schema_version: 1
features:
  - feature_id: alpha
    claimed_delivery_level: implemented
    audit_status: pending
  - feature_id: beta
    claimed_delivery_level: proposed
"""


def _graph(tmp_path, status="planned", feature="alpha"):
    reg = tmp_path / "registry.yaml"
    reg.write_text(REGISTRY, encoding="utf-8")
    g = copy.deepcopy(cap.load_graph())
    for n in g["nodes"]:
        n.pop("registry_feature", None)  # only the node under test carries a mapping
    node = g["nodes"][0]
    node["status"] = status
    if feature is None:
        node.pop("registry_feature", None)
    else:
        node["registry_feature"] = feature
    return g, node["id"], reg


def test_planned_node_with_an_implemented_registry_feature_warns(tmp_path):
    g, nid, reg = _graph(tmp_path)
    w = cap.registry_warnings(g, reg)
    assert len(w) == 1 and nid in w[0] and "alpha" in w[0] and "implemented" in w[0], w


def test_no_warning_for_other_states_or_unmapped_nodes(tmp_path):
    g, _, reg = _graph(tmp_path, status="implemented")
    assert cap.registry_warnings(g, reg) == []
    g, _, reg = _graph(tmp_path, feature="beta")
    assert cap.registry_warnings(g, reg) == []
    g, _, reg = _graph(tmp_path, feature=None)
    assert cap.registry_warnings(g, reg) == []


def test_mapping_to_an_unknown_registry_feature_warns(tmp_path):
    g, nid, reg = _graph(tmp_path, feature="gone")
    w = cap.registry_warnings(g, reg)
    assert len(w) == 1 and nid in w[0] and "gone" in w[0] and "not in" in w[0], w


def test_a_registry_mismatch_is_not_a_graph_error(tmp_path):
    g, _, _ = _graph(tmp_path)
    assert cap.validate_graph(g) == []


def test_the_real_graph_is_valid_and_every_registry_warning_names_a_graph_node():
    g = cap.load_graph()
    assert cap.validate_graph(g) == []
    ids = {n["id"] for n in g["nodes"]}
    for x in cap.registry_warnings(g):
        assert x.split(":")[0] in ids, x


def test_lint_command_prints_exactly_the_warnings_and_exits_zero():
    r = subprocess.run([sys.executable, "-I", str(SCRIPTS / "capabilities.py"), "lint"],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert r.stdout.splitlines() == ["WARN " + x for x in cap.registry_warnings()], r.stdout


def _registry_claiming(tmp_path, level):
    """A registry in which every feature a graph node maps to claims `level`."""
    feats = sorted({n["registry_feature"] for n in cap.load_graph()["nodes"] if n.get("registry_feature")})
    reg = tmp_path / "registry.yaml"
    reg.write_text("schema_version: 1\nfeatures:\n" + "".join(
        f"  - feature_id: {f}\n    claimed_delivery_level: {level}\n" for f in feats), encoding="utf-8")
    return reg


def _probe(tmp_path, monkeypatch, capsys, level):
    import capability_probe
    sys.path.insert(0, str(SCRIPTS / "tests"))
    import gguf_fixture as gf
    gguf = gf.minimal_dense(tmp_path / "m.gguf")
    monkeypatch.setattr(cap, "REGISTRY_PATH", _registry_claiming(tmp_path, level))
    assert capability_probe.main([str(gguf)]) == 0
    return capsys.readouterr()


def _graph_with_a_mapped_planned_node(tmp_path, monkeypatch):
    """Point the module at a copy of the real graph whose `planned` node carries a registry mapping, so the check does not
    depend on the committed graph holding such a node (the real graph has none: its only planned node is unmapped)."""
    g = copy.deepcopy(cap.load_graph())
    node = next(n for n in g["nodes"] if n.get("status") == "planned")
    node["registry_feature"] = "planned-feature-under-test"
    path = tmp_path / "graph.json"
    path.write_text(json.dumps(g), encoding="utf-8")
    monkeypatch.setattr(cap, "GRAPH_PATH", path)


def test_capability_probe_emits_the_warning_on_stderr_and_keeps_stdout_json(tmp_path, monkeypatch, capsys):
    _graph_with_a_mapped_planned_node(tmp_path, monkeypatch)
    planned = [n["id"] for n in cap.load_graph()["nodes"] if n.get("status") == "planned" and n.get("registry_feature")]
    assert planned, "the graph has no planned node with a registry mapping: this check has nothing to compare"
    out = _probe(tmp_path, monkeypatch, capsys, "implemented")
    warned = [ln for ln in out.err.splitlines() if ln.startswith("WARN ")]
    assert len(warned) == len(planned), out.err
    for nid in planned:
        assert any(ln.startswith(f"WARN {nid}:") for ln in warned), (nid, out.err)
    assert "capabilities" in json.loads(out.out)


def test_capability_probe_is_silent_when_the_registry_agrees(tmp_path, monkeypatch, capsys):
    out = _probe(tmp_path, monkeypatch, capsys, "proposed")
    assert "WARN" not in out.err, out.err
    assert "capabilities" in json.loads(out.out)
