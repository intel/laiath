# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Tests for feature_graph.py: one fixture per lint rule, refs, structural fallback, CLI."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest
import yaml

SCRIPTS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS))

import feature_graph as fg  # noqa: E402
import testset_modes  # noqa: E402

SUPPORTED = {"ar", "spec", "batch", "radix", "vision"}

CASES = [
    {"id": "T01", "run": {"cmd": "echo base"}},
    {"id": "T02", "modes": ["spec+batch"], "run": {"cmd": "echo sb"}},
    {"id": "T03", "modes": ["spec"], "server": {"argv": ["--no-mtp"]}, "run": {"cmd": "echo s"}},
]

VALID = {
    "schema": "laiath.feature-graph/v1",
    "testsets": {"": ".", "other": "other"},
    "features": [
        {"id": "ar", "phase": "P1", "default": "on", "contracts": ["C-AR"], "default_instance": "T01"},
        {"id": "spec", "phase": "P2", "default": "off", "contracts": ["C-SV"], "default_instance": "T01"},
        {"id": "batch", "phase": "P2", "default": "on", "wps": ["core-a"], "default_instance": "T01"},
    ],
    "edges": [
        {"id": "E1", "from": "spec", "to": "batch", "kind": "hard", "contract": "C-SV",
         "obligations": [{"id": "OB1", "owner": "batch", "summary": "verify batching", "wp": "core-a",
                          "verify": ["T02@spec+batch"], "catalog": "spec+batch/verify-batching"}]},
        {"id": "E2", "from": "ar", "to": "spec", "kind": "soft"},
    ],
    "combos": [{"id": "spec+batch", "supported": True},
               {"id": "vision+spec", "supported": False, "reason": "not built"}],
}


@pytest.fixture(autouse=True)
def stub_expand(monkeypatch):
    """Expansion without driver scanning: every mode is treated as supported."""
    def fake(tdir, catalog=None):
        p = Path(tdir) / "validation-testset.yaml"
        if not p.is_file():
            return [], []
        ts = yaml.safe_load(p.read_text(encoding="utf-8"))
        cat = catalog if catalog is not None else testset_modes.load_catalog()
        insts, finds = [], []
        for c in ts["cases"]:
            new, f = testset_modes.expand_case(c, cat, SUPPORTED)
            insts += new
            finds += f
        return insts, finds
    monkeypatch.setattr(testset_modes, "expand_testset", fake)


def make(tmp_path, graph=None, cases=None):
    ts = {"cases": CASES if cases is None else cases}
    (tmp_path / "validation-testset.yaml").write_text(yaml.safe_dump(ts), encoding="utf-8")
    (tmp_path / "feature-graph.json").write_text(json.dumps(graph or VALID), encoding="utf-8")
    return tmp_path


def run_lint(tmp_path, mutate=None, cases=None):
    g = copy.deepcopy(VALID)
    if mutate:
        mutate(g)
    make(tmp_path, g, cases)
    return fg.lint(tmp_path)


def rules(findings, level=None):
    return {f[1] for f in findings if level is None or f[0] == level}


def test_valid_example_is_clean(tmp_path):
    findings = run_lint(tmp_path)
    assert not [f for f in findings if f[0] == "error"], findings


def test_schema_file_accepts_example():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(fg.SCHEMA_PATH.read_text(encoding="utf-8"))
    v = jsonschema.Draft202012Validator(schema)
    assert not list(v.iter_errors(VALID))
    assert list(v.iter_errors({"schema": "x", "features": []}))


def test_jsonschema_present_reports_schema_error(tmp_path):
    pytest.importorskip("jsonschema")
    findings = run_lint(tmp_path, lambda g: g["features"][0].update(default="maybe"))
    assert "fg-schema" in rules(findings, "error")
    assert "fg-schema-skipped" not in rules(findings)


def test_jsonschema_absent_warns_and_stays_green(tmp_path, monkeypatch):
    monkeypatch.setattr(fg, "jsonschema", None)
    findings = run_lint(tmp_path)
    assert "fg-schema-skipped" in rules(findings, "warning")
    assert not rules(findings, "error")
    assert fg.main(["lint", str(make(tmp_path))]) == 0


@pytest.mark.parametrize("mutate", [
    lambda g: g.update(schema="other/v9"),
    lambda g: g.update(features=[]),
    lambda g: g["features"].append({"id": "ar"}),
    lambda g: g["features"][0].update(default="maybe"),
    lambda g: g.update(edges={"a": 1}),
    lambda g: g.update(combos="x"),
    lambda g: g.update(testsets=["a"]),
    lambda g: g["edges"][0].pop("from"),
    lambda g: g["edges"][0].update(kind="medium"),
    lambda g: g["edges"][0]["obligations"][0].pop("owner"),
    lambda g: g["edges"][0]["obligations"][0].pop("wp"),
    lambda g: g["edges"][0]["obligations"][0].update(verify="T01"),
    lambda g: g["combos"][0].update(supported="yes"),
    lambda g: g["combos"][0].pop("id"),
])
def test_structural_errors_without_jsonschema(tmp_path, monkeypatch, mutate):
    monkeypatch.setattr(fg, "jsonschema", None)
    findings = run_lint(tmp_path, mutate)
    assert "fg-schema" in rules(findings, "error")
    # later rules did not run on the malformed doc
    assert rules(findings, "error") == {"fg-schema"}


def test_top_level_not_object(monkeypatch):
    monkeypatch.setattr(fg, "jsonschema", None)
    assert rules(fg.lint_doc([1, 2]), "error") == {"fg-schema"}


def test_unknown_ref_feature_and_wp(tmp_path):
    f = run_lint(tmp_path, lambda g: g["edges"][1].update(to="nope"))
    assert "fg-unknown-ref" in rules(f, "error")
    (tmp_path / "wp").mkdir()
    f = run_lint(tmp_path)  # wp/ exists, core-a.md absent
    assert "fg-unknown-ref" in rules(f, "error")
    (tmp_path / "wp" / "core-a.md").write_text("x", encoding="utf-8")
    assert "fg-unknown-ref" not in rules(run_lint(tmp_path))


def test_cycle(tmp_path):
    def mut(g):
        g["edges"].append({"id": "E3", "from": "batch", "to": "spec", "kind": "hard", "contract": "C-B",
                           "no_obligation": "n/a"})
        g["features"][2]["contracts"] = ["C-B"]
    assert "fg-cycle" in rules(run_lint(tmp_path, mut), "error")
    assert "fg-cycle" not in rules(run_lint(tmp_path))


def test_soft_edges_may_cycle(tmp_path):
    def mut(g):
        g["edges"].append({"id": "E3", "from": "spec", "to": "ar", "kind": "soft"})
    assert "fg-cycle" not in rules(run_lint(tmp_path, mut))


def test_edge_contract(tmp_path):
    assert "fg-edge-contract" in rules(run_lint(tmp_path, lambda g: g["edges"][0].pop("contract")))
    f = run_lint(tmp_path, lambda g: g["edges"][0].update(contract="C-OTHER"))
    assert "fg-edge-contract" in rules(f, "error")
    assert "fg-edge-contract" not in rules(run_lint(tmp_path))


def test_edge_obligation(tmp_path):
    f = run_lint(tmp_path, lambda g: g["edges"][0].pop("obligations"))
    assert "fg-edge-obligation" in rules(f, "error")
    f = run_lint(tmp_path, lambda g: (g["edges"][0].pop("obligations"),
                                      g["edges"][0].update(no_obligation="pure type move")))
    assert "fg-edge-obligation" not in rules(f)


def test_ob_wp_empty(tmp_path):
    f = run_lint(tmp_path, lambda g: g["edges"][0]["obligations"][0].update(wp=""))
    assert "fg-ob-wp" in rules(f, "error")


def test_ob_na_skips_wp_and_verify(tmp_path):
    def mut(g):
        o = g["edges"][0]["obligations"][0]
        for k in ("wp", "verify"):
            o.pop(k)
        o["na"] = "judged not applicable"
    f = run_lint(tmp_path, mut)
    assert not rules(f, "error"), f


def test_ob_verify(tmp_path):
    f = run_lint(tmp_path, lambda g: g["edges"][0]["obligations"][0].update(verify=[]))
    assert "fg-ob-verify" in rules(f, "error")
    f = run_lint(tmp_path, lambda g: g["edges"][0]["obligations"][0].update(verify=["T99"]))
    assert "fg-ob-verify" in rules(f, "error")


def test_combo_instance(tmp_path):
    f = run_lint(tmp_path, lambda g: g["combos"].append({"id": "radix+spec", "supported": True}))
    assert "fg-combo-instance" in rules(f, "error")
    assert "fg-combo-instance" not in rules(run_lint(tmp_path))


def test_combo_order_insensitive(tmp_path):
    f = run_lint(tmp_path, lambda g: g["combos"].__setitem__(0, {"id": "batch+spec", "supported": True}))
    assert "fg-combo-instance" not in rules(f)


def test_catalog_uncovered(tmp_path):
    f = run_lint(tmp_path, lambda g: g["edges"][0]["obligations"][0].pop("catalog"))
    assert "fg-catalog-uncovered" in rules(f, "error")
    assert any(x[2] == "spec+batch/verify-batching" for x in f)
    assert "fg-catalog-uncovered" not in rules(run_lint(tmp_path))


def test_catalog_na_counts_as_covered(tmp_path):
    def mut(g):
        o = g["edges"][0]["obligations"][0]
        o.pop("wp"), o.pop("verify")
        o["na"] = "no shared state"
    assert "fg-catalog-uncovered" not in rules(run_lint(tmp_path, mut))


def test_catalog_pair_needs_all_modes_in_graph(tmp_path):
    def mut(g):
        g["features"].append({"id": "vision", "default": "off", "default_instance": "T01"})
    f = run_lint(tmp_path, mut)
    ids = {x[2] for x in f if x[1] == "fg-catalog-uncovered"}
    assert ids == {"vision+batch/encoder-batching"}


def test_default_instance(tmp_path):
    f = run_lint(tmp_path, lambda g: g["features"][0].pop("default_instance"))
    assert "fg-default-instance" in rules(f, "error")
    f = run_lint(tmp_path, lambda g: g["features"][0].update(default_instance="T77"))
    assert "fg-default-instance" in rules(f, "error")


def test_default_conflict(tmp_path):
    f = run_lint(tmp_path, lambda g: g["features"][1].update(default_instance="T03@spec"))
    assert "fg-default-conflict" in rules(f, "error")
    assert "fg-default-conflict" not in rules(run_lint(tmp_path))


def test_resolve_ref_prefix_and_combo(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "validation-testset.yaml").write_text(
        yaml.safe_dump({"cases": [{"id": "Z1", "modes": ["batch"], "run": {"cmd": "echo"}}]}), encoding="utf-8")
    make(tmp_path)
    g = fg.load(tmp_path)
    assert fg.resolve_ref(g, "T01")
    assert fg.resolve_ref(g, "T02@batch+spec") and fg.resolve_ref(g, "T02@spec+batch")
    assert not fg.resolve_ref(g, "T02@spec")
    assert fg.resolve_ref(g, "other/Z1@batch")
    assert not fg.resolve_ref(g, "other/T01")
    assert not fg.resolve_ref(g, "nope/T01")


def test_cli_missing_file_exit_2(tmp_path, capsys):
    with pytest.raises(SystemExit) as ei:
        fg.main(["lint", str(tmp_path)])
    assert ei.value.code == 2
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "feature_graph" in err[0]


def test_cli_exit_codes_and_json(tmp_path, capsys):
    g = copy.deepcopy(VALID)
    g["edges"][0]["obligations"][0].pop("catalog")
    make(tmp_path, g)
    assert fg.main(["lint", str(tmp_path / "feature-graph.json"), "--json"]) == 1
    out = json.loads(capsys.readouterr().out)
    assert any(r["rule"] == "fg-catalog-uncovered" for r in out)
    make(tmp_path)
    assert fg.main(["lint", str(tmp_path)]) == 0


def test_cli_no_subcommand_exit_2():
    assert fg.main([]) == 2


def test_duplicate_edge_obligation_and_contract_owner(monkeypatch):
    monkeypatch.setattr(fg, "jsonschema", None)

    def msgs(mutate):
        g = copy.deepcopy(VALID)
        mutate(g)
        return [f[3] for f in fg.lint_doc(g) if f[1] == "fg-schema"]

    assert any("duplicate edge id E1" in m for m in msgs(lambda g: g["edges"][1].update(id="E1")))
    assert any("duplicate obligation id OB1" in m for m in msgs(
        lambda g: g["edges"][1].update(obligations=[{"id": "OB1", "owner": "batch", "na": "x"}])))
    assert any("C-SV" in m and "two features" in m for m in msgs(
        lambda g: g["features"][2].update(contracts=["C-SV"])))
    assert msgs(lambda g: None) == []


def test_non_string_contract_entry_does_not_crash(tmp_path, monkeypatch, capsys):
    def bad(g):
        g["features"][0]["contracts"] = [{"x": 1}]

    g = copy.deepcopy(VALID)
    bad(g)
    try:
        import jsonschema  # noqa: F401
    except ImportError:
        jsonschema = None
    if jsonschema is not None:
        assert "fg-schema" in [f[1] for f in fg.lint_doc(g) if f[0] == "error"]
    path = tmp_path / "feature-graph.json"
    path.write_text(json.dumps(g), encoding="utf-8")
    if jsonschema is not None:
        assert fg.main(["lint", str(path)]) == 1
        assert "Traceback" not in capsys.readouterr().err
    monkeypatch.setattr(fg, "jsonschema", None)
    fg.lint_doc(copy.deepcopy(g))
