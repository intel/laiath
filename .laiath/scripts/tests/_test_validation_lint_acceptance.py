# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V02: level/acceptance lint rules in validation_lint (tiered acceptance R5). Run with pytest -rA."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import acceptance_catalog  # noqa: E402
from validation_lint import LEVEL1_FEATURES, RULES, _acceptance_findings, lint_testset  # noqa: E402

REPO = SCRIPTS_DIR.parent.parent
NEW_RULES = ("level1-feature-uncovered", "level1-na-noreason", "acceptance-perf-quality-missing",
             "value-source-first-run", "value-source-missing", "algorithm-no-design-case",
             "epic-item-unmapped", "epic-defer-mismatch", "epic-light-rung", "epic-waive-forbidden",
             "epic-tier-scope", "epic-bound-light")
GOOD_NA = "supports_tools_for(arch)=false, 422 tools_unsupported_for_model"


def _case(cid: str, **ov) -> dict:
    c = {"id": cid, "title": "t", "provenance": {"pool": "new", "pid": f"harness/unit/{cid}", "anchors": []},
         "new": True, "prompt_source": "n/a - synthetic", "tier": "tier0", "est_min": 1,
         "run": {"cmd": "echo ok; exit 0"}, "pass": "exit 0"}
    c.update(ov)
    return c


def _task_dir(tmp_path: Path, prd: str = "") -> Path:
    (tmp_path / "task.json").write_text(json.dumps({"createdTs": "2026-12-01T00:00:00Z"}), encoding="utf-8")
    (tmp_path / "prd.md").write_text(prd, encoding="utf-8")
    return tmp_path


def _full_features(**override) -> dict:
    f = {fid: "C1" for fid in LEVEL1_FEATURES}
    f.update(override)
    return f


def _ts(types, **kw) -> dict:
    ts = {"schema": "validation-testset/v2", "task_type": types,
          "cases": [_case("C1"), _case("P1", provenance={"pool": "perf-sweep", "pid": "suite/perf/x", "anchors": []})],
          "mandatory": {"features": _full_features(), "quality": {"not_included": "covered by features map only"}}}
    ts.update(kw)
    return ts


def _rules(items) -> set:
    return {r for r, _c, _m in items}


def test_rules_registered():
    assert set(NEW_RULES) <= set(RULES)


def test_level1_feature_uncovered(tmp_path):
    td = _task_dir(tmp_path)
    ts = _ts(["ME"])
    del ts["mandatory"]["features"]["longbench"]
    errors, _w = lint_testset(ts, task_dir=td)
    hits = [m for r, _c, m in errors if r == "level1-feature-uncovered"]
    assert len(hits) == 1 and "longbench" in hits[0]
    errors, warnings = lint_testset(_ts(["ME"]), task_dir=td)
    assert "level1-feature-uncovered" not in _rules(errors) | _rules(warnings)
    # no task_dir -> degrades to a warning
    errors, warnings = lint_testset(ts)
    assert "level1-feature-uncovered" in _rules(warnings) and "level1-feature-uncovered" not in _rules(errors)


def test_na_needs_reason(tmp_path):
    td = _task_dir(tmp_path)
    ts = _ts(["ME"])
    ts["mandatory"]["features"]["tool_call"] = {"not_applicable": "x" * 14}
    errors, _w = lint_testset(ts, task_dir=td)
    assert "level1-na-noreason" in _rules(errors)
    ts["mandatory"]["features"]["tool_call"] = {"not_applicable": GOOD_NA}
    errors, warnings = lint_testset(ts, task_dir=td)
    assert not {"level1-na-noreason", "level1-feature-uncovered"} & (_rules(errors) | _rules(warnings))


def test_perf_quality_or_waiver(tmp_path):
    quote = "perf is not needed for this task"
    td = _task_dir(tmp_path, prd="The user said: perf is not needed for this task, ok.\n")
    ts = _ts(["FE"])
    ts["cases"] = [_case("C1")]
    errors, _w = lint_testset(ts, task_dir=td)
    assert "acceptance-perf-quality-missing" in _rules(errors)
    ts["mandatory"]["perf_sweep"] = {"not_included": "no hot path is touched by this feature"}
    errors, _w = lint_testset(ts, task_dir=td)
    assert "acceptance-perf-quality-missing" in _rules(errors)  # FE needs user_quote
    ts["mandatory"]["perf_sweep"]["user_quote"] = "invented words nowhere in prd"
    errors, _w = lint_testset(ts, task_dir=td)
    assert "acceptance-perf-quality-missing" in _rules(errors)
    ts["mandatory"]["perf_sweep"]["user_quote"] = quote
    errors, _w = lint_testset(ts, task_dir=td)
    assert "acceptance-perf-quality-missing" not in _rules(errors)
    # BF is exempt
    bf = _ts(["BF"])
    bf["cases"] = [_case("C1")]
    errors, warnings = lint_testset(bf, task_dir=td)
    assert not set(NEW_RULES) & (_rules(errors) | _rules(warnings))


def test_quality_not_satisfied_by_all_na_features(tmp_path):
    td = _task_dir(tmp_path)
    ts = _ts(["ME"])
    ts["cases"] = [_case("C1"), ts["cases"][1]]
    ts["mandatory"] = {"features": {fid: {"not_applicable": GOOD_NA} for fid in LEVEL1_FEATURES}}
    errors, _w = lint_testset(ts, task_dir=td)
    assert any(r == "acceptance-perf-quality-missing" and m.startswith("quality") for r, _c, m in errors)
    ts["mandatory"]["features"]["smoke"] = "C1"
    errors, _w = lint_testset(ts, task_dir=td)
    assert not any(r == "acceptance-perf-quality-missing" and m.startswith("quality") for r, _c, m in errors)


def test_value_source_first_run():
    ts = {"schema": "validation-testset/v2", "task_type": ["BF"], "cases": [
        _case("C1", value_source="first-run"),
        _case("C2", value_source="first-run", **{"pass": "exit 0; no threshold set"}),
        _case("P1", provenance={"pool": "perf-sweep", "pid": "suite/perf/x", "anchors": []}),
        _case("P2", provenance={"pool": "perf-sweep", "pid": "suite/perf/x", "anchors": []}, value_source="baseline")]}
    errors, warnings = lint_testset(ts)
    assert [c for r, c, _m in errors if r == "value-source-first-run"] == ["C1"]
    assert sorted(c for r, c, _m in warnings if r == "value-source-missing") == ["P1"]


def test_algorithm_needs_design_case():
    base = {"schema": "validation-testset/v2", "task_type": ["BF"], "cases": [_case("C1")]}
    errors, _w = lint_testset(dict(base, change_class="algorithm"))
    assert "algorithm-no-design-case" in _rules(errors)
    ok = dict(base, change_class="algorithm", cases=[_case("C1", design="docs/x.md#anchor")])
    errors, _w = lint_testset(ok)
    assert "algorithm-no-design-case" not in _rules(errors)
    errors, _w = lint_testset(dict(base, change_class="extension"))
    assert "algorithm-no-design-case" not in _rules(errors)


KEY, ARCH = "qwen36_a3b", "qwen35moe"
_RENDER_CMD = "cargo test -p laiath-model --test gguf_guard registry_models_render_match -- --nocapture"
_RENDER_PAT = r"COMPARED key=qwen36_a3b family=render rows=1"
_REAL_GUARDS = json.loads(Path(acceptance_catalog.CATALOG_PATH).read_text(encoding="utf-8"))["guards"]
_TOOLS_CMD = "cargo test -p laiath-api --test tool_registry_test"


def _cat(tmp_path: Path, monkeypatch, ids=("g-render",), extra=()) -> None:
    """Point the lint at a catalog holding only the named real guard rows plus synthetic `extra` rows."""
    rows = [g for g in _REAL_GUARDS if g["id"] in ids] + list(extra)
    p = tmp_path / "_cat.json"
    p.write_text(json.dumps({"entries": [], "guards": rows}), encoding="utf-8")
    monkeypatch.setattr(acceptance_catalog, "CATALOG_PATH", p)


def _set_task(td: Path, created="2026-12-01T00:00:00Z", **kw) -> None:
    (td / "task.json").write_text(json.dumps(dict({"createdTs": created}, **kw)), encoding="utf-8")


def _guard_scope(td: Path, caps=(), state="include", **extra) -> None:
    (td / "scope").mkdir(parents=True, exist_ok=True)
    (td / "scope" / "scope.json").write_text(json.dumps(
        dict({"capabilities": [{"id": c, "state": state} for c in caps]}, **extra)), encoding="utf-8")


def _guard_ts(case_over=None, mapping=None, guard=None, types=("ME",), **tgt) -> dict:
    case = _case("G1", run={"cmd": _RENDER_CMD}, evidence_required=[{"pattern": _RENDER_PAT, "why": "render compared"}])
    case.update(case_over or {})
    ts = _ts(list(types))
    ts["cases"].append(case)
    ts["mandatory"]["guards"] = mapping if mapping is not None else {"g-render": "G1"}
    g = {"arch": ARCH, "registry_key": KEY} if guard is None else guard
    ts["target"] = dict(tgt, **({"guard": g} if g else {}))
    return ts


def _guard_errs(ts: dict, td: Path) -> list:
    errors, _w = lint_testset(ts, task_dir=td)
    return [(r, m) for r, _c, m in errors if r.startswith("guard-")]


def test_guard_uncovered(tmp_path, monkeypatch):
    td = _task_dir(tmp_path)
    _cat(tmp_path, monkeypatch)
    assert _guard_errs(_guard_ts(), td) == []  # covering case
    assert any(r == "guard-uncovered" for r, _m in _guard_errs(_guard_ts(mapping={}), td))  # no mapping
    assert any(r == "guard-uncovered" for r, _m in _guard_errs(_guard_ts(mapping={"g-render": "NOPE"}), td))  # unknown case
    bad_cmd = {"run": {"cmd": "cargo test -p laiath-model --test gguf_guard other_test"}}
    assert any("filter" in m for _r, m in _guard_errs(_guard_ts(bad_cmd), td))  # filter missing
    other = {"evidence_required": [{"pattern": r"COMPARED key=other family=render rows=1"}]}
    assert any("pattern" in m for _r, m in _guard_errs(_guard_ts(other), td))  # pattern not matching the marker
    loose = {"evidence_required": [{"pattern": r"COMPARED key=qwen36_a3b family=render rows=\d"}]}
    assert any("rows=0" in m for _r, m in _guard_errs(_guard_ts(loose), td))  # admits rows=0
    why_only = {"evidence_required": [{"pattern": "x", "why": _RENDER_PAT}]}
    assert any("pattern" in m for _r, m in _guard_errs(_guard_ts(why_only), td))  # marker only in a why
    # before the cutoff -> warning only
    _set_task(td, created="2020-01-01T00:00:00Z")
    errors, warnings = lint_testset(_guard_ts(mapping={}), task_dir=td)
    assert "guard-uncovered" in _rules(warnings) and "guard-uncovered" not in _rules(errors)


def test_guard_marker_instantiated(tmp_path, monkeypatch):
    td = _task_dir(tmp_path)
    _cat(tmp_path, monkeypatch)
    wrong_key = {"evidence_required": [{"pattern": r"COMPARED key=\{key\} family=render rows=1"}]}
    assert _guard_errs(_guard_ts(wrong_key), td)  # uninstantiated placeholder text does not cover
    generic = {"evidence_required": [{"pattern": r"COMPARED key=\w+ family=render rows=1"}]}
    assert _guard_errs(_guard_ts(generic), td) == []  # a regex matching the instantiated line covers
    # a pattern that also matches a GUARD-SKIPPED line would pass a skipped run
    skipping = {"evidence_required": [{"pattern": r"(COMPARED key=qwen36_a3b family=render rows=1|GUARD-SKIPPED .*)"}]}
    assert any("GUARD-SKIPPED" in m for _r, m in _guard_errs(_guard_ts(skipping), td))
    # alternation marker: g-tools `state=(ok|waived)` takes its first branch
    _cat(tmp_path, monkeypatch, ids=("g-tools",))
    _guard_scope(td, caps=["tool_calling"])
    tools = {"run": {"cmd": _TOOLS_CMD}, "evidence_required": [{"pattern": rf"TOOLS-ROW {KEY} state=(ok|waived)"}]}
    assert _guard_errs(_guard_ts(tools, {"g-tools": "G1"}), td) == []
    # target.guard lacks the registry_key the marker needs
    _cat(tmp_path, monkeypatch)
    assert any("registry_key" in m for _r, m in _guard_errs(_guard_ts(guard={"arch": ARCH, "registry_key": ""}), td))


def test_guard_missing_created_ts_is_error(tmp_path):
    td = _task_dir(tmp_path)
    (td / "task.json").write_text(json.dumps({}), encoding="utf-8")
    errors, _w = lint_testset(_ts(["ME"]), task_dir=td)
    assert "guard-target-missing" in _rules(errors)
    (td / "task.json").unlink()
    errors, _w = lint_testset(_ts(["ME"]), task_dir=td)
    assert "guard-target-missing" in _rules(errors)
    _set_task(td, created="2020-01-01T00:00:00Z")
    errors, warnings = lint_testset(_ts(["ME"]), task_dir=td)
    assert "guard-target-missing" in _rules(warnings) and "guard-target-missing" not in _rules(errors)


def test_guard_target_missing(tmp_path):
    td = _task_dir(tmp_path)
    no_target = _ts(["ME"])
    assert "guard-target-missing" in _rules(lint_testset(no_target, task_dir=td)[0])
    half = _guard_ts(guard={"arch": ARCH})
    assert "guard-target-missing" in _rules(lint_testset(half, task_dir=td)[0])
    empty_key = _guard_ts(guard={"arch": ARCH, "registry_key": ""})
    assert "guard-target-missing" in _rules(lint_testset(empty_key, task_dir=td)[0])
    fe = _ts(["FE"], target={"feature_gguf": "x.gguf"})
    assert "guard-target-missing" in _rules(lint_testset(fe, task_dir=td)[0])
    errors, warnings = lint_testset(_ts(["FE"]), task_dir=td)
    assert "guard-target-missing" not in _rules(errors) | _rules(warnings)  # FE without own weights
    assert "guard-target-missing" not in _rules(lint_testset(_guard_ts(), task_dir=td)[0])
    # the gguf_analysis mark in scope.json gates a task whose own type is FE
    _guard_scope(td, gguf_analysis="gguf-analysis.md")
    assert "guard-target-missing" in _rules(lint_testset(_ts(["FE"]), task_dir=td)[0])
    # before the cutoff -> warning only
    _set_task(td, created="2020-01-01T00:00:00Z")
    errors, warnings = lint_testset(_ts(["ME"]), task_dir=td)
    assert "guard-target-missing" in _rules(warnings) and "guard-target-missing" not in _rules(errors)


def test_guard_unknown_id(tmp_path, monkeypatch):
    td = _task_dir(tmp_path)
    _cat(tmp_path, monkeypatch, ids=("g-render", "g-tools"),
         extra=[{"id": "g-other-arch", "applies_to": {"types": ["model-enable"], "caps": [], "archs": ["no_such_arch"]},
                 "bound_to": "registry-row", "ult": "cargo test synth", "marker": "SYNTH {key}"}])
    base = {"g-render": "G1"}
    assert not any(r == "guard-unknown-id" for r, _m in _guard_errs(_guard_ts(mapping=base), td))
    for bad in ("g-nope",  # absent from the catalog
                "g-tools",  # in the catalog, its capability is not included
                "g-other-arch"):  # in the catalog, not applicable for target.guard.arch
        errs = _guard_errs(_guard_ts(mapping=dict(base, **{bad: "G1"})), td)
        assert any(r == "guard-unknown-id" and bad in m for r, m in errs), bad


def test_guard_na_rules(tmp_path, monkeypatch):
    prd = "The user said: tokenizer checks are out of scope here, ok.\n"
    td = _task_dir(tmp_path, prd=prd)
    _cat(tmp_path, monkeypatch)

    def na(**v):
        return [m for r, m in _guard_errs(_guard_ts(mapping={"g-render": v}), td) if r == "guard-na-reason"]

    assert na(not_applicable="x" * 14)
    assert na(not_applicable="x" * 15, user_quote="invented words nowhere in the docs")
    assert na(not_applicable="x" * 15) == []
    assert na(not_applicable="x" * 15, user_quote="tokenizer checks are out of scope here") == []
    # a capability-bound guard cannot be not_applicable while its capability is include
    _cat(tmp_path, monkeypatch, ids=("g-tools",))
    _guard_scope(td, caps=["tool_calling"])
    ts = _guard_ts(mapping={"g-tools": {"not_applicable": "x" * 20}})
    assert any(r == "guard-na-reason" for r, _m in _guard_errs(ts, td))
    _guard_scope(td, caps=["tool_calling"], state="deferred")
    assert not any(r == "guard-na-reason" for r, _m in _guard_errs(ts, td))


def test_guard_selection_by_caps_tag(tmp_path, monkeypatch):
    synth = {"id": "g-synth", "applies_to": {"types": ["model-enable"], "caps": ["unused_cap"], "archs": ["*"]},
             "bound_to": "registry-row", "ult": "cargo test synth_test", "marker": "SYNTH {key}"}
    _cat(tmp_path, monkeypatch, ids=(), extra=[synth])
    td = _task_dir(tmp_path)
    _set_task(td, meta={"task_type": "model-enable"})
    ts = _guard_ts(mapping={})

    def demanded() -> bool:
        errors: list = []
        _acceptance_findings(ts, ["ME"], ts["cases"], {c["id"]: c for c in ts["cases"]}, td, errors, [])
        return any(r == "guard-uncovered" and "g-synth" in m for r, _c, m in errors)

    _guard_scope(td, caps=["unused_cap"], state="include")
    assert demanded()
    for state in ("deferred", "excluded"):
        _guard_scope(td, caps=["unused_cap"], state=state)
        assert not demanded(), state
    (td / "scope" / "scope.json").unlink()
    assert not demanded()


_ROWS_CHAIN = [{"id": "S1", "capabilities": ["ar_decode_cap"], "depends_on": []},
               {"id": "S2", "capabilities": ["tool_calling"], "depends_on": ["S1"]}]
_ROWS_ROOTS = [{"id": "S1", "capabilities": ["ar_decode_cap"], "depends_on": []},
               {"id": "S2", "capabilities": ["tool_calling"], "depends_on": []},
               {"id": "S3", "capabilities": [], "depends_on": ["S1"]}]


def test_guard_first_stage_table(tmp_path, monkeypatch):
    _cat(tmp_path, monkeypatch, ids=("g-render", "g-tools"))
    R, T = {"g-render"}, {"g-tools"}
    # (name, stage_id, parent roadmap (None = key absent, "noparent" = no parent task), expected, unresolved, model-bound is first)
    table = [
        ("unset", None, None, R | T, False, True),
        ("chain-root", "S1", _ROWS_CHAIN, R, False, True),
        ("chain-nonroot", "S2", _ROWS_CHAIN, T, False, False),
        ("roots-first", "S1", _ROWS_ROOTS, R, False, True),
        ("roots-second", "S2", _ROWS_ROOTS, T, False, False),
        ("no-roadmap", "S1", None, R | T, False, True),
        ("absent-id", "S9", _ROWS_CHAIN, set(), True, False),
        ("no-parent", "S1", "noparent", set(), True, False),
    ]
    for name, stage, roadmap, expected, unresolved, first in table:
        base = tmp_path / name
        child = base / "child"
        child.mkdir(parents=True)
        (child / "prd.md").write_text("", encoding="utf-8")
        meta = {"task_type": "model-enable"}
        if stage:
            meta["stage_id"] = stage
        tj = {"createdTs": "2026-12-01T00:00:00Z", "meta": meta}
        if stage is None:
            _guard_scope(child, caps=["tool_calling"])
        elif roadmap != "noparent":
            tj["parent"] = "parent"
            parent = base / "parent"
            sc = {"capabilities": [{"id": "tool_calling", "state": "include"}]}
            if roadmap is not None:
                sc["roadmap"] = roadmap
            parent.mkdir()
            (parent / "scope").mkdir()
            (parent / "scope" / "scope.json").write_text(json.dumps(sc), encoding="utf-8")
        (child / "task.json").write_text(json.dumps(tj), encoding="utf-8")
        errors, _w = lint_testset(_guard_ts(mapping={}), task_dir=child)
        picked = {m.split("`")[1] for r, _c, m in errors if r == "guard-uncovered" and m.startswith("applicable guard")}
        assert picked == expected, (name, picked)
        assert ("guard-stage-unresolved" in _rules(errors)) == unresolved, name
        # a model-bound id mapped: unknown in a non-root stage, accepted in the root stage
        errors, _w = lint_testset(_guard_ts(mapping={"g-render": "G1"}), task_dir=child)
        unknown = any(r == "guard-unknown-id" and "g-render" in m for r, _c, m in errors)
        assert unknown == (not first), name


def test_guard_obligation_gate_table(tmp_path, monkeypatch):
    _cat(tmp_path, monkeypatch)
    # (task type, testset types, target extras, scope.json extras, gate)
    table = [
        ("model-enable", ["ME"], {}, {}, True),
        ("feature-enable", ["FE"], {"feature_gguf": "x.gguf"}, {}, True),
        ("feature-enable", ["FE"], {}, {"gguf_analysis": "gguf-analysis.md"}, True),
        ("feature-enable", ["FE"], {}, {}, False),
    ]
    for i, (ttype, types, tgt, scope, gate) in enumerate(table):
        td = tmp_path / f"t{i}"
        td.mkdir()
        (td / "prd.md").write_text("", encoding="utf-8")
        _set_task(td, meta={"task_type": ttype})
        if scope:
            _guard_scope(td, **scope)
        ts = _guard_ts(mapping={}, guard={}, types=types, **tgt)
        errs = _rules(lint_testset(ts, task_dir=td)[0])
        assert ("guard-target-missing" in errs) == gate, i
        assert ("guard-uncovered" in errs) == gate, i
        # gate off: an unknown id is still reported, a valid mapped id is not demanded
        ts = _guard_ts(mapping={"g-nope": "G1"}, guard={}, types=types, **tgt)
        assert "guard-unknown-id" in _rules(lint_testset(ts, task_dir=td)[0]), i
    # a stage child is gated by its own task.json type and the parent's gguf_analysis mark
    base = tmp_path / "epic"
    parent, child = base / "parent", base / "child"
    parent.mkdir(parents=True)
    child.mkdir()
    (child / "prd.md").write_text("", encoding="utf-8")
    _guard_scope(parent, gguf_analysis="gguf-analysis.md", roadmap=[{"id": "S1", "capabilities": [], "depends_on": []}])
    _set_task(child, parent="parent", meta={"task_type": "feature-enable", "stage_id": "S1"})
    errs = _rules(lint_testset(_guard_ts(mapping={}, guard={}, types=["FE"]), task_dir=child)[0])
    assert {"guard-target-missing", "guard-uncovered"} <= errs
    _guard_scope(parent, roadmap=[{"id": "S1", "capabilities": [], "depends_on": []}])  # no mark
    errs = _rules(lint_testset(_guard_ts(mapping={}, guard={}, types=["FE"]), task_dir=child)[0])
    assert not {"guard-target-missing", "guard-uncovered"} & errs


def test_guard_key_points_missing(tmp_path, monkeypatch):
    td = _task_dir(tmp_path)
    _cat(tmp_path, monkeypatch)
    ts = _guard_ts()

    def rules(plan: str | None) -> set:
        f = td / "plan.md"
        if plan is None:
            f.unlink(missing_ok=True)
        else:
            f.write_text(plan, encoding="utf-8")
        return _rules(lint_testset(ts, task_dir=td)[0])

    head = "## Guard key points\n\n| guard | site | finding | WP |\n|---|---|---|---|\n"
    ok = head + "| g-render | laiath/src/a.rs:12 | thinking omitted | WP1 |\n| g-stop | none | none found: read eos_stop.md, config.rs | WP1 |\n"
    assert "guard-key-points-missing" not in rules(ok)
    assert "guard-key-points-missing" not in rules(None)  # no plan.md: skipped
    assert "guard-key-points-missing" in rules("# Plan\n\nno section here\n")
    assert "guard-key-points-missing" in rules(head + "| g-render | somewhere | looked fine | WP1 |\n")


def test_guards_since_severity(tmp_path, monkeypatch):
    import validation_lint
    assert validation_lint.GUARDS_SINCE == "2026-10-28T07:15:22Z"
    td = _task_dir(tmp_path)
    _cat(tmp_path, monkeypatch)
    errors, warnings = lint_testset(_guard_ts(mapping={}), task_dir=td)
    assert "guard-uncovered" in _rules(errors) and "guard-uncovered" not in _rules(warnings)
    _set_task(td, created="2026-10-01T00:00:00Z")
    errors, warnings = lint_testset(_guard_ts(mapping={}), task_dir=td)
    assert "guard-uncovered" in _rules(warnings) and "guard-uncovered" not in _rules(errors)


def test_guard_no_hardcoded_ids():
    import inspect
    import validation_lint
    src = inspect.getsource(validation_lint._guard_findings) + inspect.getsource(validation_lint._guard_epic_context)
    graph = json.loads((REPO / "docs" / "architecture" / "capability-graph.json").read_text(encoding="utf-8"))
    ids = [g["id"] for g in _REAL_GUARDS] + [n["id"] for n in graph["nodes"]]
    assert len(ids) >= 10
    assert [i for i in ids if i in src] == []


def _epic_td(tmp_path: Path, **em) -> Path:
    base = {"tiers": ["tier0", "tier1"], "run": [], "defer": []}
    base.update(em)
    (tmp_path / "task.json").write_text(json.dumps({"createdTs": "2026-12-01T00:00:00Z",
                                                    "meta": {"epic_tests": base}}), encoding="utf-8")
    (tmp_path / "prd.md").write_text("", encoding="utf-8")
    return tmp_path


def _defer(item: str, to: str = "S3/quality", light: str = "run") -> dict:
    return {"item": item, "to": to, "light": light}


def _no_perf_ts(**kw) -> dict:
    ts = _ts(["ME"], **kw)
    ts["cases"] = [_case("C1")]
    return ts


def _no_quality_ts(**kw) -> dict:
    ts = _ts(["ME"], **kw)
    ts["mandatory"] = {"features": {fid: {"not_applicable": GOOD_NA} for fid in LEVEL1_FEATURES}}
    return ts


def _pq(errors, kind) -> bool:
    return any(r == "acceptance-perf-quality-missing" and m.startswith(kind) for r, _c, m in errors)


def test_epic_codes_registered():
    assert {"epic-item-unmapped", "epic-defer-mismatch", "epic-light-rung", "epic-waive-forbidden",
            "epic-tier-scope", "epic-bound-light"} <= set(RULES)


def test_epic_bound_light(tmp_path):
    def _n(errors) -> int:
        return sum(1 for r, _c, _m in errors if r == "epic-bound-light")

    ts = _ts(["ME"], epic_items={"unit-t1": ["C1"]})
    ts["cases"][0]["tier"] = "tier0"
    bound_td = _epic_td(tmp_path, run=["unit-t1"], bound=["unit-t1"])
    # canary only -> one finding
    ts["cases"][0]["rung"] = "canary"
    errors, _w = lint_testset(ts, task_dir=bound_td)
    assert _n(errors) == 1
    # scale_of only -> one finding
    del ts["cases"][0]["rung"]
    ts["cases"][0]["scale_of"] = "P1"
    errors, _w = lint_testset(ts, task_dir=bound_td)
    assert _n(errors) == 1
    # full case -> none
    del ts["cases"][0]["scale_of"]
    errors, _w = lint_testset(ts, task_dir=bound_td)
    assert _n(errors) == 0
    # canary + full -> none
    ts["cases"].append(_case("C2"))
    ts["cases"][1]["tier"] = "tier0"
    ts["cases"][0]["rung"] = "canary"
    ts["epic_items"]["unit-t1"] = ["C1", "C2"]
    errors, _w = lint_testset(ts, task_dir=bound_td)
    assert _n(errors) == 0
    # no `bound` key -> none, even for a canary-only mapping
    ts["epic_items"]["unit-t1"] = ["C1"]
    plain = tmp_path / "plain"
    plain.mkdir()
    errors, _w = lint_testset(ts, task_dir=_epic_td(plain, run=["unit-t1"]))
    assert _n(errors) == 0


def test_epic_no_meta_no_epic_code(tmp_path):
    td = _task_dir(tmp_path)
    ts = _ts(["ME"], epic_items={"quality-me-2a": {"deferred_to": "S3/quality"}})
    errors, warnings = lint_testset(ts, task_dir=td)
    assert not {r for r in RULES if r.startswith("epic-")} & (_rules(errors) | _rules(warnings))
    errors, warnings = lint_testset(ts)
    assert not {r for r in RULES if r.startswith("epic-")} & (_rules(errors) | _rules(warnings))


def test_epic_item_unmapped(tmp_path):
    td = _epic_td(tmp_path, run=["unit-t1"])
    errors, _w = lint_testset(_ts(["ME"]), task_dir=td)
    assert "epic-item-unmapped" in _rules(errors)
    errors, _w = lint_testset(_ts(["ME"], epic_items={"unit-t1": ["NOPE"]}), task_dir=td)
    assert "epic-item-unmapped" in _rules(errors)
    errors, _w = lint_testset(_ts(["ME"], epic_items={"unit-t1": ["C1"]}), task_dir=td)
    assert "epic-item-unmapped" not in _rules(errors)


def test_epic_tier_scope(tmp_path):
    td = _epic_td(tmp_path, run=["unit-t1"])
    ts = _ts(["ME"], epic_items={"unit-t1": ["C1"]})
    ts["cases"][0]["tier"] = "tier2"
    errors, _w = lint_testset(ts, task_dir=td)
    assert "epic-tier-scope" in _rules(errors)
    ts["cases"][0]["tier"] = "prep"
    errors, _w = lint_testset(ts, task_dir=td)
    assert "epic-tier-scope" not in _rules(errors)


def test_epic_defer_illegal_still_fires_legal_silences(tmp_path):
    ts = _no_perf_ts(epic_items={"fe-path-spec-solo-speedup": {"deferred_to": "S9/quality", "light": "none"}})
    td = _epic_td(tmp_path, defer=[_defer("fe-path-spec-solo-speedup")])
    errors, _w = lint_testset(ts, task_dir=td)
    assert _pq(errors, "perf") and "epic-defer-mismatch" in _rules(errors)
    ts["epic_items"]["fe-path-spec-solo-speedup"]["deferred_to"] = "S3/quality"
    ts["epic_items"]["fe-path-spec-solo-speedup"]["light"] = ["C1"]
    ts["cases"][0]["rung"] = "canary"
    errors, _w = lint_testset(ts, task_dir=td)
    assert not _pq(errors, "perf") and "epic-defer-mismatch" not in _rules(errors)
    # a run item marked deferred is a mismatch and keeps the slot firing
    td2 = _epic_td(tmp_path, run=["fe-path-spec-solo-speedup"], defer=[_defer("fe-path-spec-solo-speedup")])
    errors, _w = lint_testset(ts, task_dir=td2)
    assert _pq(errors, "perf") and "epic-defer-mismatch" in _rules(errors)


def test_epic_slot_by_kind(tmp_path):
    td = _epic_td(tmp_path, defer=[_defer("fe-path-spec-solo-speedup"), _defer("unit-t1")])
    errors, _w = lint_testset(_no_perf_ts(), task_dir=td)
    assert _pq(errors, "perf")
    ts = _no_perf_ts(epic_items={"fe-path-spec-solo-speedup": {"deferred_to": "S3/quality", "light": "none"}})
    errors, _w = lint_testset(ts, task_dir=td)
    assert not _pq(errors, "perf")
    errors, _w = lint_testset(_no_quality_ts(), task_dir=td)
    assert _pq(errors, "quality")
    ts = _no_quality_ts(epic_items={"unit-t1": {"deferred_to": "S3/quality", "light": "none"}})
    errors, _w = lint_testset(ts, task_dir=td)
    assert not _pq(errors, "quality")
    # a perf deferral does not skip the quality slot
    ts = _no_quality_ts(epic_items={"fe-path-spec-solo-speedup": {"deferred_to": "S3/quality", "light": "none"}})
    errors, _w = lint_testset(ts, task_dir=td)
    assert _pq(errors, "quality")


def test_epic_slot_unmapped(tmp_path):
    td = _epic_td(tmp_path, defer=[_defer("l1-eos-stop-spec"), _defer("no-such-catalog-id")])
    ts = _no_perf_ts(epic_items={"l1-eos-stop-spec": {"deferred_to": "S3/quality", "light": "none"},
                                 "no-such-catalog-id": {"deferred_to": "S3/quality", "light": "none"}})
    del ts["mandatory"]["features"]["eos_stop"]
    errors, _w = lint_testset(ts, task_dir=td)
    assert _pq(errors, "perf")
    assert any(r == "level1-feature-uncovered" and "eos_stop" in m for r, _c, m in errors)


def test_epic_slot_feature_and_guard(tmp_path):
    td = _epic_td(tmp_path, defer=[_defer("l1-eos-stop")])
    ts = _ts(["ME"], epic_items={"l1-eos-stop": {"deferred_to": "S3/quality", "light": "none"}})
    del ts["mandatory"]["features"]["eos_stop"]
    errors, _w = lint_testset(ts, task_dir=td)
    assert not any(r == "level1-feature-uncovered" and "eos_stop" in m for r, _c, m in errors)
    ts = _ts(["ME"], epic_items={"l1-eos-stop": ["C1"]})
    del ts["mandatory"]["features"]["eos_stop"]
    errors, _w = lint_testset(ts, task_dir=td)
    assert any(r == "level1-feature-uncovered" and "eos_stop" in m for r, _c, m in errors)
    # guard slot (ME: gate on, mandatory.guards names no case); other applicable guards stay unmapped,
    # so only this guard's own guard-uncovered line is checked
    gid = next(iter(g["id"] for g in _REAL_GUARDS))
    td = _epic_td(tmp_path, defer=[_defer(gid)])
    ts = _ts(["ME"], mandatory={"features": _full_features(), "guards": {gid: "NOPE"}})

    def _gid_uncovered(errs) -> bool:
        return any(r == "guard-uncovered" and (f"`{gid}`" in m or f"guards.{gid} " in m) for r, _c, m in errs)

    errors, _w = lint_testset(dict(ts), task_dir=td)
    assert _gid_uncovered(errors)
    ts["epic_items"] = {gid: {"deferred_to": "S3/quality", "light": "none"}}
    errors, _w = lint_testset(ts, task_dir=td)
    assert not _gid_uncovered(errors)


def test_epic_waive_forbidden(tmp_path):
    td = _epic_td(tmp_path, defer=[_defer("unit-t1")])
    ts = _ts(["ME"], epic_items={"unit-t1": {"deferred_to": "S3/quality", "light": "none"}})
    ts["mandatory"]["quality"] = {"not_included": "covered by features map only"}
    errors, _w = lint_testset(ts, task_dir=td)
    assert "epic-waive-forbidden" in _rules(errors)
    del ts["mandatory"]["quality"]
    errors, _w = lint_testset(ts, task_dir=td)
    assert "epic-waive-forbidden" not in _rules(errors)


def test_epic_light_rung(tmp_path):
    td = _epic_td(tmp_path, defer=[_defer("unit-t1")])
    ts = _ts(["ME"], epic_items={"unit-t1": {"deferred_to": "S3/quality", "light": ["C1"]}})
    errors, _w = lint_testset(ts, task_dir=td)
    assert "epic-light-rung" in _rules(errors)
    ts["cases"][0]["scale_of"] = "P1"
    errors, _w = lint_testset(ts, task_dir=td)
    assert "epic-light-rung" not in _rules(errors)
    ts["epic_items"]["unit-t1"]["light"] = "none"
    errors, _w = lint_testset(ts, task_dir=td)
    assert "epic-light-rung" in _rules(errors)


def test_epic_light_rung_omitted(tmp_path):
    td = _epic_td(tmp_path, defer=[_defer("unit-t1")])

    def _n(errors) -> int:
        return sum(1 for r, _c, _m in errors if r == "epic-light-rung")

    # frozen light: run, item absent from epic_items -> one error
    errors, _w = lint_testset(_ts(["ME"]), task_dir=td)
    assert _n(errors) == 1
    # a light case list of a canary case -> no epic-light-rung
    ts = _ts(["ME"], epic_items={"unit-t1": {"deferred_to": "S3/quality", "light": ["C1"]}})
    ts["cases"][0]["rung"] = "canary"
    errors, _w = lint_testset(ts, task_dir=td)
    assert _n(errors) == 0
    # explicit none still fires, exactly once
    ts["epic_items"]["unit-t1"]["light"] = "none"
    errors, _w = lint_testset(ts, task_dir=td)
    assert _n(errors) == 1
    # no `deferred_to`: the light ids are still checked (MED-4)
    ts2 = _ts(["ME"], epic_items={"unit-t1": {"light": ["C1"]}})
    errors, _w = lint_testset(ts2, task_dir=td)
    assert [c for r, c, _m in errors if r == "epic-light-rung"] == ["C1"]
    ts2["epic_items"]["unit-t1"]["light"] = ["NOPE"]
    errors, _w = lint_testset(ts2, task_dir=td)
    assert _n(errors) == 1
    ts2["epic_items"]["unit-t1"]["light"] = ["C1"]
    ts2["cases"][0]["rung"] = "canary"
    errors, _w = lint_testset(ts2, task_dir=td)
    assert _n(errors) == 0


def test_existing_testsets_no_new_errors():
    files = sorted((REPO / ".laiath" / "tasks").glob("*/validation-testset.yaml"))
    assert files
    for f in files:
        ts = yaml.safe_load(f.read_text(encoding="utf-8"))
        errors, _w = lint_testset(ts, task_dir=f.parent)
        bad = [(r, c, m) for r, c, m in errors if r in NEW_RULES]
        assert not bad, (f.parent.name, bad)
