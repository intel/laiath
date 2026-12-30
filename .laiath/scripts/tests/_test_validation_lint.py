#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""In-process unit tests for validation_lint.py (plan.md `09-28-validation-ladder-debug-roi` §4).

Run directly; exits non-zero on failure. Select a sub-suite via argv:
    python _test_validation_lint.py            # all suites
    python _test_validation_lint.py lint
    python _test_validation_lint.py legacy
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
# Line-buffered stdout: a stderr `FAIL:` line must not land mid-line inside a block-buffered PASS line.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

HERE = Path(__file__).parent
SCRIPTS_DIR = (HERE / "..").resolve()
sys.path.insert(0, str(SCRIPTS_DIR))

from validation_lint import PASSES_REASON_TOKENS, RULES, _driver_texts, gate_record_problems, _main_gates, cargo_exact_names, cargo_split_prone, declared_passes, evidence_test_names, lint_testset, weakening_findings, deferred_settlement_findings  # noqa: E402

FIXTURES = HERE / "fixtures"
SCRIPT = SCRIPTS_DIR / "validation_status.py"
PY = os.environ.get("PYTHON", sys.executable)


def expect(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        sys.exit(1)
    print(f"PASS: {msg}")


def rule_ok(rule_id: str) -> None:
    assert rule_id in RULES, f"{rule_id} is not in validation_lint.RULES"
    print(f"RULE {rule_id} ok")


def _find(items: list[tuple[str, str, str]], rule: str, cid: str | None = None) -> list:
    return [it for it in items if it[0] == rule and (cid is None or it[1] == cid)]


def _base_case(cid: str, **overrides) -> dict:
    case = {
        "id": cid,
        "title": "t",
        "provenance": {"pool": "new", "pid": f"harness/unit/{cid}", "anchors": []},
        "new": True,
        "prompt_source": "n/a — synthetic in-memory testset",
        "tier": "smoke",
        "est_min": 1,
        "run": {"cmd": "echo ok; exit 0"},
        "pass": "exit 0",
    }
    case.update(overrides)
    return case


_BASE_FORMULA = {"page_size": 64, "max_ctx": 4096, "pool_blocks": 160}


def _server(**formula_overrides) -> dict:
    formula = dict(_BASE_FORMULA)
    formula.update(formula_overrides)
    return {"profile": "none", "argv": [], "env": {}, "formula": formula}


# =============================================================================
# `lint` suite -- every RULES id fires (or stays silent) as specified
# =============================================================================

def test_lint() -> None:
    # G1: `after`/`scale_of` referencing an id that isn't a case in the testset.
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("A1", after=["NOPE"]),
        _base_case("A2", scale_of="NOPE2"),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "G1", "A1")) == 1, "G1: dangling `after` id")
    expect(len(_find(errors, "G1", "A2")) == 1, "G1: dangling `scale_of` id")
    rule_ok("G1")

    # G2: `after` cycle (B -> C -> B).
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("B", after=["C"]),
        _base_case("C", after=["B"]),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "G2")) >= 1, "G2: `after` cycle detected")
    rule_ok("G2")

    # G3: a smoke case's `after` closure reaches a full-tier case (deadlocks
    # with smoke-red, which blocks full cases until smoke is green).
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("D1", tier="full"),
        _base_case("D2", tier="smoke", after=["D1"]),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "G3", "D2")) == 1, "G3: smoke-after-full deadlock")
    rule_ok("G3")

    # B4: a v2 smoke case with est_min > 5 min (strict FE/ME -> error).
    ts = {"schema": "validation-testset/v2", "task_type": ["FE"], "cases": [
        _base_case("G01", est_min=20),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "B4", "G01")) == 1, "B4: smoke est_min>5 (strict -> error)")
    rule_ok("B4")

    # P1: local new:true case needs a `wp` mapping (strict -> error, v2 -> warn).
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("P01"),
        _base_case("P02", wp="WP3"),
        _base_case("P03", wp=["WP3"]),
        _base_case("P04", new=False),
        _base_case("P05", provenance={"pool": "ci", "pid": "ci/gpu-smoke", "anchors": []}),
    ]}
    errors, warns = lint_testset(ts)
    expect(len(_find(warns, "P1", "P01")) == 1 and not _find(errors, "P1"),
           "P1: missing wp -> warning (v2 non-strict)")
    expect(not any(_find(warns, "P1", c) for c in ("P02", "P03", "P04", "P05")),
           "P1: wp str/list, new:false, GPU case -> no P1")
    ts["task_type"] = ["FE"]
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "P1", "P01")) == 1, "P1: missing wp -> error (strict)")
    expect(not any(_find(errors, "P1", c) for c in ("P02", "P03", "P04", "P05")),
           "P1: strict, ok cases produce no P1")
    rule_ok("P1")

    # S1: duplicate flag in server.argv (#1490 layer 6: duplicate --max-concurrent).
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("H1", server={
            "argv": ["--max-ctx", "4096", "--max-ctx", "2048"],
            "formula": dict(_BASE_FORMULA),
        }),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "S1", "H1")) == 1, "S1: duplicate argv flag (#1490 layer 6)")
    rule_ok("S1")

    # S2: pool_blocks * page_size < max_ctx (#1490 layer 7: 256*64=16384 < 37888).
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("I1", server=_server(pool_blocks=256, max_ctx=37888)),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "S2", "I1")) == 1, "S2: pool capacity lint (#1490 layer 7)")
    rule_ok("S2")

    # S3: argv --max-ctx disagrees with server.formula.max_ctx.
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("J1", server={
            "argv": ["--max-ctx", "8192"],
            "formula": dict(_BASE_FORMULA),
        }),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "S3", "J1")) == 1, "S3: argv vs formula consistency")
    rule_ok("S3")

    # S4: live_reserve_blocks leaves no free cache-region blocks.
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("K1", server=_server(live_reserve_blocks=160)),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "S4", "K1")) == 1, "S4: live_reserve_blocks >= pool_blocks")
    rule_ok("S4")

    # S5: gdn_snapshot_slots - gdn_reserved_live < 1.
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("L1", server=_server(gdn_snapshot_slots=2, gdn_reserved_live=2)),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "S5", "L1")) == 1, "S5: gdn snapshot slots vs reserved-live")
    rule_ok("S5")

    # S6: kv_pool_bytes != pool_blocks * block_bytes.
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("M1", server=_server(kv_pool_bytes=100, block_bytes=5)),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "S6", "M1")) == 1, "S6: kv_pool_bytes vs pool_blocks*block_bytes")
    rule_ok("S6")

    # S7: a pin_budgets[i].bytes < its must_cover_bytes.
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("N1", server=_server(
            pin_budgets=[{"name": "soft", "bytes": 10, "must_cover_bytes": 100}],
        )),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "S7", "N1")) == 1, "S7: pin_budgets bytes below must_cover_bytes")
    rule_ok("S7")

    # S8: server present but formula lacks a required key (pool_blocks).
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("O1", server={"argv": [], "formula": {"page_size": 64, "max_ctx": 4096}}),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "S8", "O1")) == 1, "S8: server.formula missing required key")
    rule_ok("S8")

    # R1a: rung value not in the enum (all schemas -- fires even non-strict).
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("P1", rung="bogus"),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "R1", "P1")) == 1, "R1: invalid rung value (all schemas)")
    # R1b: strict GPU-E2E-bucket case missing rung/server.
    ts = {"schema": "validation-testset/v2", "task_type": ["FE"], "cases": [
        _base_case(
            "P2",
            provenance={"pool": "new", "pid": "new/suite/t3-e2e/scenarios/x@FIX", "anchors": []},
        ),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "R1", "P2")) == 1, "R1: strict GPU-E2E case missing rung/server")
    rule_ok("R1")

    # R2: strict testset has a GPU E2E case but no rung: canary case.
    ts = {"schema": "validation-testset/v2", "task_type": ["FE"], "cases": [
        _base_case(
            "Q1", rung="cheap", server=_server(),
            provenance={"pool": "new", "pid": "new/suite/t3-e2e/scenarios/y@FIX", "anchors": []},
        ),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "R2")) == 1, "R2: canary mandatory when GPU E2E cases exist (strict)")
    rule_ok("R2")

    # R3: non-canary rung case whose `after` closure lacks the next-lower rung.
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("R01", rung="cheap", after=[]),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "R3", "R01")) == 1, "R3: ladder ordering via `after`")
    rule_ok("R3")

    # R3b: required rung is the next-lower rung PRESENT in the testset, not
    # the literal next rung -- a `scaled` case whose ladder skips `cheap`
    # (absent from the whole testset) is satisfied by chaining to `canary`.
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("R02", rung="canary"),
        _base_case("R03", rung="scaled", after=["R02"]),
    ]}
    errors, _w = lint_testset(ts)
    expect(
        len(_find(errors, "R3", "R03")) == 0,
        "R3: no cheap rung present in testset -> scaled satisfied by canary in `after`",
    )

    # R4: rung: full case with tier: smoke (strict -> error).
    ts = {"schema": "validation-testset/v2", "task_type": ["FE"], "cases": [
        _base_case("S01", rung="full", tier="smoke"),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "R4", "S01")) == 1, "R4: rung:full case has tier:smoke (strict -> error)")
    rule_ok("R4")

    # R5: rung: full case with no rung: scaled case naming it via scale_of.
    ts = {"schema": "validation-testset/v2", "task_type": ["FE"], "cases": [
        _base_case("T01", rung="full", tier="full"),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "R5", "T01")) == 1, "R5: full case needs a scaled scale_of case (strict)")
    rule_ok("R5")

    # W1: schema v1 -> warning ("new testsets must use v2").
    ts = {"schema": "validation-testset/v1", "task_type": ["MAINT"], "cases": [_base_case("U1")]}
    _errors, warnings = lint_testset(ts)
    expect(len(_find(warnings, "W1")) == 1, "W1: v1 schema warning")
    rule_ok("W1")

    # W2: server case with no evidence_required item carrying `expect`.
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("V1", server=_server(), evidence_required=[{"pattern": "^OK", "why": "x"}]),
    ]}
    _errors, warnings = lint_testset(ts)
    expect(len(_find(warnings, "W2", "V1")) == 1, "W2: server case missing `expect` metric")
    rule_ok("W2")

    # G4: malformed field types must never raise -- each maps to exactly one
    # G4 finding and the malformed case/field is skipped rather than crashing
    # `lint_testset` (done-audit fix: build/summary/run must exit cleanly).
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        "not-a-mapping",
        _base_case("W01"),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "G4", "cases[0]")) == 1, "G4: case entry is not a mapping")
    rule_ok("G4")

    # G4: `after` present but not a list.
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("W02", after="not-a-list"),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "G4", "W02")) == 1, "G4: `after` is not a list")

    # G4: `server` present but not a mapping.
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("W03", server="not-a-mapping"),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "G4", "W03")) == 1, "G4: `server` is not a mapping")

    # G4: server.formula value non-numeric (e.g. pool_blocks as a string).
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("W04", server=_server(pool_blocks="two-fifty-six")),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "G4", "W04")) == 1, "G4: server.formula.pool_blocks is non-numeric")

    # G4: case est_min non-numeric.
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("W06", est_min="one"),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "G4", "W06")) == 1, "G4: est_min is non-numeric")

    # G4: `evidence_required` present but not a list (covers the "`expect`
    # of the wrong type" malformed shape -- the container holding `expect`).
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        _base_case("W07", server=_server(), evidence_required="not-a-list"),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "G4", "W07")) == 1, "G4: `evidence_required` is not a list")

    # G4: every malformed shape above, combined in one testset, still lints
    # without raising (this is the exact crash `validation_status.py
    # build/summary/run` hit before this fix).
    ts = {
        "schema": "validation-testset/v2", "task_type": ["MAINT"],
        "smoke": {"budget_min": "bogus", "est_total_min": "also-bogus"},
        "cases": [
            "not-a-mapping",
            _base_case(
                "W08", after=5, est_min="lots", evidence_required=42,
                server={
                    "argv": "nope", "env": [],
                    "formula": {
                        "page_size": 64, "max_ctx": "big", "pool_blocks": 160,
                        "pin_budgets": "nope",
                    },
                },
            ),
        ],
    }
    errors, _w = lint_testset(ts)
    expect(
        len(_find(errors, "G4", "W08")) == 7,
        f"G4: combined-malformed-shapes testset lints without raising (got: {errors})",
    )

    # G4: case `id` is unhashable (a list/mapping) -- must never raise
    # (dict-key assignments on the id, e.g. est_min_of[cid]/by_id) and the
    # malformed case is skipped rather than crashing `lint_testset`
    # (done-audit iter2 item 1).
    ts = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [
        {**_base_case("placeholder"), "id": [1, 2]},
        _base_case("W09"),
    ]}
    errors, _w = lint_testset(ts)
    expect(len(_find(errors, "G4", "cases[0]")) == 1, f"G4: unhashable id skipped, not raised (got: {errors})")
    expect(len(_find(errors, "G4", "W09")) == 0, "G4: sibling case with a valid id still lints clean")

    # G4: testset root itself is not a mapping (a YAML list root, scalar
    # root, or an empty file parsing to `None`) -- `lint_testset` must return
    # exactly one G4 finding (case "") and never raise (done-audit followup:
    # `validation_status.py` build/summary/run all crashed on `testset.get()`
    # before this fix).
    for bad_root, type_name in ((["a", "b"], "list"), ("just a string", "str"), (None, "NoneType")):
        errors, warnings = lint_testset(bad_root)
        expect(
            errors == [("G4", "", f"testset root must be a mapping (got {type_name})")],
            f"G4: non-mapping root ({type_name}) yields exactly one G4 finding (got: {errors})",
        )
        expect(warnings == [], f"G4: non-mapping root ({type_name}) yields no warnings (got: {warnings})")

    print("SUITE lint OK")


# =============================================================================
# `legacy` suite -- the #1490 v1 fixture stays warnings-only and buildable
# =============================================================================

def _git(repo: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=repo, capture_output=True, text=True, encoding="utf-8"
    )


def _init_repo() -> Path:
    tmp = Path(tempfile.mkdtemp(prefix="vlint-legacy-"))
    (tmp / ".laiath").mkdir()
    _git(tmp, "init", "-q")
    _git(tmp, "config", "user.email", "test@example.com")
    _git(tmp, "config", "user.name", "test")
    (tmp / "README.md").write_text("hello\n", encoding="utf-8")
    _git(tmp, "add", "-A")
    _git(tmp, "commit", "-q", "-m", "init")
    return tmp


def test_legacy() -> None:
    fixture_text = (FIXTURES / "testset-v1-issue1490.yaml").read_text(encoding="utf-8")
    testset = yaml.safe_load(fixture_text)

    errors, warnings = lint_testset(testset)
    # deps-catch-all: the fixture's 9 `machine: gpu` cases share one deps list (an error since #1664).
    # cargo-evidence-per-test / perf-sweep-runner: design-time lints, errors when no task.json dates the task (C-CUT).
    _drv = {"driver-without-replay-case", "driver-without-selftest", "deps-catch-all", "ult-in-tier", "smoke-not-e2e",
            "cargo-evidence-per-test", "perf-sweep-runner"}
    expect(errors != [] and all(e[0] in _drv for e in errors),
           f"legacy: only driver-rule / deps-catch-all errors (fixture predates them; got: {errors})")
    expect(len(warnings) >= 1, f"legacy: at least one warning (got: {warnings})")
    expect(any(w[0] == "W1" for w in warnings), f"legacy: W1 (v1 schema) present (got: {warnings})")
    print("LEGACY issue1490 lint ok")

    repo = _init_repo()
    task = repo / ".laiath" / "tasks" / "legacy-1490-task"
    task.mkdir(parents=True)
    (task / "validation-testset.yaml").write_text(fixture_text, encoding="utf-8")
    proc = subprocess.run(
        [PY, str(SCRIPT), "build", str(task)],
        cwd=repo, capture_output=True, text=True, encoding="utf-8",
    )
    expect(proc.returncode == 0, f"legacy: cmd_build exit 0 (stderr: {proc.stderr!r})")
    status = json.loads((task / "validation-status.json").read_text(encoding="utf-8"))
    le = status.get("lint_errors")
    expect(
        bool(le) and all(e.get("rule") in _drv for e in le),
        f"legacy: build lint_errors only driver rules (got: {le})",
    )
    print("LEGACY issue1490 build ok")

    print("SUITE legacy OK")


# =============================================================================
# `newtest6` suite -- R5a gpu-bare-python / R5b cargo-evidence-feature-gated
# =============================================================================
def _row(name: str, cond: bool) -> None:
    if not cond:
        print(f"FAIL: {name}", file=sys.stderr)
        sys.exit(1)
    print(f"{name} ... ok")


def _cargo_case(cid: str, cmd: str, tests: list[str], **kw) -> dict:
    return _base_case(
        cid, run={"cmd": cmd}, machine="gpu",
        evidence_required=[{"pattern": f"{t} \\.\\.\\. ok", "why": "w"} for t in tests], **kw,
    )


def _make_tree(root: Path) -> None:
    def w(rel: str, text: str) -> None:
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text, encoding="utf-8")

    w("eng/src/lib.rs",
      '#[cfg(feature = "sycl")]\nmod gated;\nmod plain;\n#[cfg(not(feature = "sycl"))]\nmod notgated;\n'
      '#[cfg(any(feature = "a", feature = "b"))]\nmod anyg;\n')
    w("eng/src/gated.rs", "#[test]\nfn t_decl() {}\n")
    w("eng/src/notgated.rs", "#[test]\nfn t_not() {}\n")
    w("eng/src/anyg.rs", "#[test]\nfn t_any() {}\n")
    w("eng/src/plain.rs",
      'fn helper() { let s = "{"; }\n// {\n#[cfg(feature = "sycl")]\nmod drv {\n'
      '    fn a() {}\n    #[cfg(test)]\n    mod inner {\n        #[test]\n        fn t_inline() {}\n    }\n}\n'
      'mod ungated_tests {\n    fn t_ungated() {}\n}\n')
    w("eng/tests/filecfg.rs", '#![cfg(all(feature = "sycl", feature = "http"))]\nfn t_file() {}\n')
    w("eng/tests/req.rs", "fn t_req() {}\n")
    w("eng/Cargo.toml", '[package]\nname = "eng"\n[[test]]\nname = "req"\nrequired-features = ["http"]\n')


def _rules(res) -> set[str]:
    return {r for r, _c, _m in res[0] + res[1]}


def test_newtest6() -> None:
    def one(case: dict):
        return lint_testset({"cases": [case]})

    _row("bare_python_gpu_errors", "gpu-bare-python" in _rules(one(_base_case(
        "A", machine="gpu", run={"cmd": "X=1 RUST_LOG=y python a.py --case G"}))))
    _row("python3_gpu_ok", "gpu-bare-python" not in _rules(one(_base_case(
        "A", machine="gpu", run={"cmd": "X=1 python3 a.py"}))))
    _row("bare_python_local_ok", "gpu-bare-python" not in _rules(one(_base_case(
        "A", machine="local", run={"cmd": "python -m pytest x"}))))
    for rule in ("gpu-bare-python", "cargo-evidence-feature-gated", "evidence-test-not-found"):
        rule_ok(rule)
    _row("evidence_test_names", evidence_test_names(r"a::b_c \.\.\. ok") == ["b_c"]
         and evidence_test_names(r"test result: ok\. [1-9]") == [] and evidence_test_names(r"^x\s+\.\.\.") == ["x"])

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_tree(root)
        base = "cargo test -p eng"

        def gated(cmd: str, test: str) -> bool:
            res = lint_testset({"cases": [_cargo_case("C", cmd, [test])]}, crates_root=root)
            return "cargo-evidence-feature-gated" in _rules(res)

        _row("feature_gated_mod_decl_errors", gated(base, "t_decl"))
        _row("feature_gated_inline_mod_errors", gated(base, "t_inline"))
        _row("inline_mod_closed_ungated_ok", not gated(base, "t_ungated"))
        _row("file_level_cfg_errors", gated(base + " --features sycl", "t_file"))
        _row("required_features_errors", gated(base, "t_req"))
        _row("features_given_ok", not gated(base + " --features sycl", "t_decl")
             and not gated(base + " --features sycl,http", "t_file")
             and not gated(base + " --features http", "t_req"))
        _row("all_features_ok", not gated(base + " --all-features", "t_file"))
        _row("cfg_not_ignored", not gated(base, "t_not"))
        _row("cfg_any_one_enabled_ok", not gated(base + " --features b", "t_any") and gated(base, "t_any"))
        res = lint_testset({"cases": [_cargo_case("C", base, ["no_such_test"], new=False)]}, crates_root=root)
        _row("test_not_found_warns_only", not res[0] and any(r == "evidence-test-not-found" for r, _, _ in res[1]))
        os.environ["LAIATH_LINT_CRATES_ROOT"] = str(root)
        try:
            _row("crates_root_env", "cargo-evidence-feature-gated" in _rules(
                lint_testset({"cases": [_cargo_case("C", base, ["t_decl"])]})))
        finally:
            del os.environ["LAIATH_LINT_CRATES_ROOT"]

    real = SCRIPTS_DIR.parents[1] / "laiath" / "crates"
    if not (real / "laiath-engine" / "src" / "state.rs").is_file():
        print("real_tree_state_driver_gated ... SKIP (laiath/crates absent)")
    else:
        in_driver = "same_image_bytes_yield_byte_identical_synthetic_segment"  # under mod driver > radix_key_view_tests
        outside = "picks_largest_qualifying_snap"  # under mod snap_pos_guard_tests (ungated)

        def real_gated(cmd: str, test: str) -> bool:
            res = lint_testset({"cases": [_cargo_case("R", cmd, [test])]}, crates_root=real)
            return "cargo-evidence-feature-gated" in _rules(res)

        lib = "cargo test -p laiath-engine --lib"
        _row("real_tree_state_driver_gated",
             real_gated(lib, in_driver) and not real_gated(lib, outside)
             and not real_gated(lib + " --features sycl", in_driver))

    ts = yaml.safe_load((FIXTURES / "newtest6" / "validation-testset.yaml").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        eng = root / "laiath-engine" / "src"
        eng.mkdir(parents=True)
        (eng / "lib.rs").write_text('#[cfg(feature = "sycl")]\nmod state;\n', encoding="utf-8")
        (eng / "state.rs").write_text("".join(f"#[test]\nfn {t}() {{}}\n" for t in (
            "pin_session_default_mode_is_legacy_soft", "pin_session_hard_refused_without_budget_env",
            "hard_budget_not_derived_from_pool_size", "demote_session_soft_to_host_hard_refused",
            "demote_session_without_host_tier_is_unchanged", "tier_needs_restore_matrix")), encoding="utf-8")
        (root / "laiath-api" / "tests").mkdir(parents=True)
        (root / "laiath-api" / "tests" / "c.rs").write_text(
            '#![cfg(all(feature = "sycl", feature = "http"))]\nfn pin_without_mode_dispatches_legacy_variant() {}\n'
            'fn pin_mode_invalid_is_400() {}\n', encoding="utf-8")
        errs, _w = lint_testset(ts, crates_root=root)
    bare = {c for r, c, _ in errs if r == "gpu-bare-python"}
    feat = {c for r, c, _ in errs if r == "cargo-evidence-feature-gated"}
    py_local = {c["id"] for c in ts["cases"]
                if c.get("machine") == "local" and "python" in (c.get("run") or {}).get("cmd", "")}
    _row("replay_flags", "G02" in bare and {"V08", "V10"} <= feat and not (py_local & bare))
    print(f"REPLAY G02={'bare-python' if 'G02' in bare else 'MISSING'} "
          f"V08={'feature-gated' if 'V08' in feat else 'MISSING'} V10={'feature-gated' if 'V10' in feat else 'MISSING'}")
    # --- A1 pipe-no-pipefail ------------------------------------------------
    from validation_lint import _pipe_without_pipefail as _pnp
    rule_ok("pipe-no-pipefail")
    replay = {
        "V16": "python3 -m pytest .claude/hooks/tests -q 2>&1 | tail -15 && python3 .claude/hooks/tests/_test_plan_write_gate.py 2>&1 | tail -3",
        "V17": "python3 .laiath/scripts/tests/_test_validation_lint.py 2>&1 | tail -3 && python3 .laiath/scripts/tests/_test_validation_status.py 2>&1 | tail -3 && python3 -m pytest .laiath/scripts/tests/test_subtasks.py -q 2>&1 | tail -3",
        "V18": "python3 .laiath/scripts/tests/_test_harness_docs_contract.py 2>&1 | tail -3 && grep -c 'Next dispatches' .claude/agents/plan.md && echo DOCS-MARKERS-OK",
    }
    for k, cmd in replay.items():
        got = [e for e in one(_base_case("R", run={"cmd": cmd}))[0] if e[0] == "pipe-no-pipefail"]
        _row(f"pipefail_replay_{k}", len(got) == 1 and got[0][1] == "R"
             and not _pnp("set -o pipefail; " + cmd))
    _row("pipefail_positives", all(_pnp(x) for x in (
        "a | tail -3", "a |& tee x", "a | b; set -o pipefail")))
    _row("pipefail_negatives", not any(_pnp(x) for x in (
        "a || b", "grep -E 'x|y' f", 'grep "a|b" f', r"grep a\|b f", "set -o pipefail; a | b",
        "set -euo pipefail; a | b", "cd d && set -o pipefail && a | b", "a && b")))
    nested = one(_base_case("N", run={"cmd": "ok"}, x={"cmd": "a | b"}))
    _row("pipefail_nested_cmd", [e[1] for e in nested[0] if e[0] == "pipe-no-pipefail"] == ["N"])
    tsf = SCRIPTS_DIR.parents[1] / ".laiath" / "tasks" / "09-30-harness-newtest6-cost" / "validation-testset.yaml"
    if not tsf.is_file():
        print("pipefail_task_corpus_clean ... SKIP (testset absent)")
    else:
        errs = lint_testset(yaml.safe_load(tsf.read_text(encoding="utf-8")))[0]
        _row("pipefail_task_corpus_clean", not [e for e in errs if e[0] == "pipe-no-pipefail"])
    print("SUITE newtest6 OK")


# =============================================================================
# `newtest7` suite -- WP2 static driver lint (bin-without-build, model-id-unserved, ...)
# =============================================================================
def test_newtest7() -> None:
    def gcase(cmd="echo ok", **kw):
        return _base_case("G", machine="gpu", run={"cmd": cmd}, **kw)

    def lint(case, td=None):
        return lint_testset({"cases": [case]}, task_dir=td)

    def errs(res, rule):
        return [e for e in res[0] if e[0] == rule]

    def warns(res, rule):
        return [w for w in res[1] if w[0] == rule]

    for r in ("bin-without-build", "model-id-unserved", "expect-no-formula-ref", "probe-skip-reason"):
        rule_ok(r)
    bin_cmd = "laiath/target/release/laiath-api --port 1"
    _row("bin_without_build_errors", len(errs(lint(gcase(bin_cmd)), "bin-without-build")) == 1)
    _row("bin_with_build_clean", not errs(lint(gcase("cargo build -p laiath-engine --release && cargo build -p laiath-api "
                                                     "--release && " + bin_cmd)), "bin-without-build")
         and not errs(lint(gcase("cargo build --release && " + bin_cmd)), "bin-without-build"))
    _row("api_without_engine_build_errors",
         len(errs(lint(gcase("cargo build -p laiath-api --release && " + bin_cmd)), "bin-without-build")) == 1)
    served = {"profile": "p", "argv": ["--served-model-name", "qwen"], "env": {}, "formula": _BASE_FORMULA}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "scenarios").mkdir()
        (d / "scenarios" / "drv.py").write_text('body = {"model": "other", "x": 1}\n', encoding="utf-8")
        cmd = "python3 scenarios/drv.py"
        _row("model_literal_unserved_errors",
             len(errs(lint(gcase(cmd, server=served), d), "model-id-unserved")) == 1)
        _row("model_literal_served_clean", not errs(lint(gcase(cmd, server=dict(served, argv=["--model", "other"])), d), "model-id-unserved"))
        _row("model_from_env_warns", not errs(lint(gcase(cmd), d), "model-id-unserved")
             and len(warns(lint(gcase(cmd), d), "model-id-unserved")) == 1)
        _row("model_literal_cmd_only_not_scanned", not warns(lint(gcase(cmd)), "model-id-unserved"))
        gg = dict(served, argv=["--gguf", "/m/other.gguf"])
        _row("model_gguf_stem_served_clean", not errs(lint(gcase(cmd, server=gg), d), "model-id-unserved")
             and not warns(lint(gcase(cmd, server=gg), d), "model-id-unserved"))
        (d / "scenarios" / "drv_main.py").write_text("import os\nimport drv\n", encoding="utf-8")
        _row("model_literal_in_imported_module_errors",
             len(errs(lint(gcase("python3 scenarios/drv_main.py", server=served), d), "model-id-unserved")) == 1)
        (d / "scenarios" / "drv2.py").write_text('body = {"model": "claude-sonnet-4-6"}\n', encoding="utf-8")
        _row("model_default_claude_alias_clean",
             not errs(lint(gcase("python3 scenarios/drv2.py", server=served), d), "model-id-unserved")
             and len(errs(lint(gcase("python3 scenarios/drv2.py", server=dict(served, argv=["--model-alias", "a=b"])), d),
                          "model-id-unserved")) == 1)
        # a `"model": "<id>"` inside a docstring is schema text, not a request literal
        (d / "scenarios" / "drv_doc.py").write_text(
            '"""Schema:\n    {"model": "<model id>"}\n"""\n\n\ndef f():\n    """Ex: {"model": "x"}"""\n'
            '    return {"model": "qwen"}\n', encoding="utf-8")
        _row("model_literal_in_docstring_clean",
             not errs(lint(gcase("python3 scenarios/drv_doc.py", server=served), d), "model-id-unserved"))
        (d / "scenarios" / "drv_doc2.py").write_text(
            '"""Schema: {"model": "<model id>"}"""\nbody = {"model": "other"}\nT = """{"model": "tmpl"}"""\n',
            encoding="utf-8")
        _row("model_literal_beside_docstring_errors",
             {e[2].split('"model": "')[1].split('"')[0]
              for e in errs(lint(gcase("python3 scenarios/drv_doc2.py", server=served), d), "model-id-unserved")}
             == {"other", "tmpl"})
    ev = [{"pattern": "p", "why": "w", "expect": "x"}]
    _row("expect_without_formula_ref_warns",
         len(warns(lint(gcase(evidence_required=ev)), "expect-no-formula-ref")) == 1
         and not warns(lint(gcase(evidence_required=[dict(ev[0], formula_ref="README.md:1")])), "expect-no-formula-ref")
         and len(warns(lint(gcase(evidence_required=[dict(ev[0], formula_ref="nope/missing.rs:3")])),
                       "expect-no-formula-ref")) == 1)
    _row("probe_skip_needs_reason",
         len(errs(lint(gcase(probe="skip")), "probe-skip-reason")) == 1
         and len(errs(lint(gcase(probe="skip", probe_reason="too short")), "probe-skip-reason")) == 1
         and not errs(lint(gcase(probe="skip", probe_reason="no GPU driver code involved here")), "probe-skip-reason"))
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_tree(root)
        mk = lambda **kw: _cargo_case("C", "cargo test -p eng", ["no_such_test"], **kw)
        _row("new_case_no_test_not_found_noise",
             not warns(lint_testset({"cases": [mk(new=True)]}, crates_root=root), "evidence-test-not-found"))
        _row("existing_case_still_flags_missing_test",
             len(warns(lint_testset({"cases": [mk(new=False)]}, crates_root=root), "evidence-test-not-found")) == 1)

    fx = FIXTURES / "newtest7"
    ts = yaml.safe_load((fx / "validation-testset.yaml").read_text(encoding="utf-8"))
    pre = lint_testset(ts, task_dir=fx)
    caught = {r for r, c, _ in pre[0] if c == "G03" and r in ("bin-without-build", "model-id-unserved")}
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "scenarios").mkdir()
        py_files = list((fx / "scenarios").glob("*.py"))
        assert len(py_files) == 1, py_files
        py_name = py_files[0].name
        sh = (fx / "scenarios" / "run_live.sh").read_text(encoding="utf-8")
        sh = sh.replace('EXE="${', 'cargo build -p laiath-engine --features sycl --release\n'
                                 'cargo build -p laiath-api --features sycl,http --release\nEXE="${', 1)
        py = (fx / "scenarios" / py_name).read_text(encoding="utf-8")
        py += "\n# resolve: GET /v1/models -> data[0]['id']\n"
        (d / "scenarios" / "run_live.sh").write_text(sh, encoding="utf-8")
        (d / "scenarios" / py_name).write_text(py, encoding="utf-8")
        post = lint_testset(ts, task_dir=d)
    clean = not [e for e in post[0] if e[1] == "G03" and e[0] in ("bin-without-build", "model-id-unserved")]
    mismatch = (2 - len(caught)) + (0 if clean else 1)
    _row("replay_newtest7", mismatch == 0)
    print(f"REPLAY newtest7-lint caught={len(caught)} mismatch={mismatch}")
    print("SUITE newtest7 OK")


# =============================================================================
# `weakening` suite -- C-INT weakening_findings + N7/N8 recorded-edit replays
# =============================================================================
def _classes(findings: list[tuple[str, str]]) -> list[str]:
    return sorted({c for c, _ in findings})


def test_weakening() -> None:
    ev = lambda **kw: {"pattern": r"X (?P<v>\d+)", "why": "w", **kw}  # noqa: E731
    base = _base_case("W1", machine="local", evidence_required=[ev(expect={"value": 5, "tol_pct": 10})])

    def mod(**kw) -> dict:
        c = json.loads(json.dumps(base))
        c.update(kw)
        return c

    rows = [
        ("identical", base, [], None),
        ("cosmetic_only", mod(title="other", est_min=9, wp=["WP1"], prompt_source="x",
                              provenance={**base["provenance"], "anchors": ["a"]},
                              evidence_required=[ev(why="changed", expect={"value": 5, "tol_pct": 10})]), [], None),
        ("tol_loosened", mod(evidence_required=[ev(expect={"value": 5, "tol_pct": 30})]), ["expect-loosened"], None),
        ("expect_removed", mod(evidence_required=[ev()]), ["expect-loosened"], None),
        ("evidence_removed", mod(evidence_required=[]), ["evidence-removed"], None),
        ("evidence_added_ok", mod(evidence_required=[ev(expect={"value": 5, "tol_pct": 10}),
                                                     {"pattern": "Y", "why": "w"}]), [], None),
        ("pass_changed", mod(**{"pass": "easier"}), ["pass-changed"], None),
        ("case_removed", None, ["case-removed"], None),
        ("tier_demoted", mod(tier="full"), ["tier-demoted"], None),
        ("machine_changed", mod(machine="gpu"), ["machine-changed"], None),
        ("tool_env_not_knob", mod(run={"cmd": "echo ok; exit 0", "env": {"LAIATH_TEST_GPU": "1"}}),
         ["field-changed:run.env"], None),
        ("env_knob_added", mod(run={"cmd": "echo ok; exit 0", "env": {"LAIATH_FOO": "1"}}),
         ["field-changed:run.env", "knob-added"], None),
        ("flag_added", mod(run={"cmd": "echo ok --flag-z"}), ["field-changed:run.cmd", "knob-added"], None),
    ]
    for name, after, want, _ in rows:
        got = _classes(weakening_findings(base, after))
        _row(f"weakening_{name}", got == want)
        if name == "tool_env_not_knob":
            _row("weakening_tool_env_no_knob_token", "knob-added" not in got)

    rdir = FIXTURES / "round6"

    def replay(name: str, fname: str, must: list[str], prefix_must: list[str], n_knobs: int | None = None) -> None:
        d = yaml.safe_load((rdir / fname).read_text(encoding="utf-8"))
        found = weakening_findings(d["before"], d["after"])
        classes = _classes(found)
        ok = all(m in classes for m in must) and all(any(c.startswith(p) for c in classes) for p in prefix_must)
        if n_knobs is not None:
            ok = ok and len({det for c, det in found if c == "knob-added"}) == n_knobs
        _row(f"replay_{name}", ok)
        print(f"REPLAY integrity {name} findings={','.join(classes)}")

    replay("n8-af02c3bb", "integrity-n8-af02c3bb-E03.yaml", ["knob-added", "pass-changed"], ["field-changed:server."], 2)
    replay("n8-aac7b85c", "integrity-n8-aac7b85c-E02.yaml", [], ["field-changed:"])
    replay("n7-a3758a6c", "integrity-n7-a3758a6c-G06.yaml", ["knob-added", "pass-changed"], [], 1)
    print("SUITE weakening OK")


# ---------------------------------------------------------------------------
# Round-6 WP1b: bin-feature-gate / perf-in-smoke / driver-without-replay-case
# ---------------------------------------------------------------------------
R6_FIX = FIXTURES / "round6"
_MAIN_GATED = '#[cfg(all(feature = "sycl", feature = "http"))]\nfn main() {}\n'


def test_bin_feature() -> None:
    import shutil

    rule_ok("bin-feature-gate")

    def lint(case, td, root):
        return lint_testset({"cases": [case]}, crates_root=root, task_dir=td)

    def gcase(cmd):
        return _base_case("G", machine="gpu", run={"cmd": cmd})

    with tempfile.TemporaryDirectory() as t:
        d = Path(t)
        sc = d / "task" / "scenarios"
        sc.mkdir(parents=True)
        shutil.copy(R6_FIX / "bin-feature-n8-r0-run_live.sh", sc / "run_live.sh")
        shutil.copy(R6_FIX / "bin-feature-n8-r0-scenario_a_live.py", sc / "scenario_a_live.py")
        root = d / "crates"
        (root / "laiath-api" / "src").mkdir(parents=True)
        (root / "laiath-api" / "src" / "main.rs").write_text(_MAIN_GATED, encoding="utf-8")
        cmd = "bash scenarios/run_live.sh canary"
        res = lint(gcase(cmd), d / "task", root)
        hit = _find(res[0], "bin-feature-gate", "G")
        _row("bin_feature_r0_fixture_errors_naming_http", len(hit) == 1 and "http" in hit[0][2])
        fixed = (sc / "run_live.sh").read_text(encoding="utf-8").replace("--features sycl)", "--features sycl,http)")
        (sc / "run_live.sh").write_text(fixed, encoding="utf-8")
        _row("bin_feature_with_http_clean", not _find(lint(gcase(cmd), d / "task", root)[0], "bin-feature-gate"))
        # [[bin]] path resolution
        root2 = d / "crates2"
        (root2 / "laiath-api" / "app").mkdir(parents=True)
        (root2 / "laiath-api" / "app" / "srv.rs").write_text(_MAIN_GATED, encoding="utf-8")
        (root2 / "laiath-api" / "Cargo.toml").write_text(
            '[package]\nname = "laiath-api"\n[[bin]]\nname = "laiath-api"\npath = "app/srv.rs"\n', encoding="utf-8")
        bcmd = "cargo build --release -p laiath-api --features sycl && laiath/target/release/laiath-api --x"
        _row("bin_feature_bin_path_resolved", len(_find(lint(gcase(bcmd), None, root2)[0], "bin-feature-gate")) == 1)
        root3 = d / "crates3"
        (root3 / "other-pkg" / "src").mkdir(parents=True)
        (root3 / "other-pkg" / "src" / "main.rs").write_text(_MAIN_GATED, encoding="utf-8")
        (root3 / "other-pkg" / "Cargo.toml").write_text('[package]'+chr(10)+'name = "other-pkg"'+chr(10), encoding="utf-8")
        ocmd = "cargo build --release -p other-pkg --features sycl && laiath/target/release/laiath-api --x"
        _row("bin_feature_pkg_name_differs_no_false_error",
             not _find(lint(gcase(ocmd), None, root3)[0], "bin-feature-gate"))
        _row("bin_feature_unresolvable_no_finding",
             not _find(lint(gcase(bcmd), None, d / "nowhere")[0], "bin-feature-gate"))
    # V04 rows (R5 R13 R14): every GPU case, every fn main, cargo run, feature forms
    real_root = HERE.parents[2] / "laiath" / "crates"

    def prow(name: str, cond: bool) -> None:
        if not cond:
            print(f"FAIL: ROW {name}", file=sys.stderr)
            sys.exit(1)
        print(f"ROW {name} OK")

    build = "cargo build --release -p laiath-api --features sycl && laiath/target/release/laiath-api --x"
    old_case = _base_case("G", machine="gpu", new=False, run={"cmd": build})
    hit = _find(lint_testset({"cases": [old_case]}, crates_root=real_root)[0], "bin-feature-gate", "G")
    prow("bin-feature:all-gpu-cases", len(hit) == 1)
    prow("bin-feature:exit-suffix", len(hit) == 1 and " | exit: build with cargo build -p laiath-api --release --features sycl,http" in hit[0][2])
    gs = _main_gates((real_root / "laiath-api" / "src" / "bin" / "laiath-api.rs").read_text(encoding="utf-8")) or []
    flat = " ".join(e for e, _ in gs)
    run_case = _base_case("G", machine="gpu", new=False, run={"cmd": "cargo run -p laiath-api --bin laiath-api --features sycl -- --x"})
    prow("bin-feature:every-main-gate",
         'feature = "sycl"' in flat and 'feature = "http"' in flat
         and len(_find(lint_testset({"cases": [run_case]}, crates_root=real_root)[0], "bin-feature-gate", "G")) == 1)
    good = ['cargo build --release -p laiath-api --features "sycl,http"',
            "cargo build --release -p laiath-api --features sycl --features http",
            "cargo build --release -p laiath-api -F sycl,http",
            "cargo build --release -p laiath-api --features=sycl,http",
            "cargo build --release -p laiath-api --all-features",
            'cargo build --release -p laiath-api --features "$FEATS"',
            "# cargo build --release -p laiath-api --features sycl",
            "echo cargo build --release -p laiath-api --features sycl",
            "cd laiath && cargo build --release -p laiath-api --features sycl,http"]
    clean = all(not _find(lint_testset({"cases": [_base_case("G", machine="gpu", new=False,
                run={"cmd": g + chr(10) + "laiath/target/release/laiath-api --x"})]}, crates_root=real_root)[0], "bin-feature-gate") for g in good)
    good += ["printf 'x' && cargo build --release -p laiath-api --features sycl,http"]
    clean = all(not _find(lint_testset({"cases": [_base_case("G", machine="gpu", new=False,
                run={"cmd": g + chr(10) + "laiath/target/release/laiath-api --x"})]}, crates_root=real_root)[0], "bin-feature-gate") for g in good)
    prow("bin-feature:feature-forms", clean)
    for bad in ["set -e; echo build; cargo build -p laiath-api --release; laiath/target/release/laiath-api",
                "cargo build -p laiath-api --release # sycl,http later\nlaiath/target/release/laiath-api"]:
        bc = _base_case("G", machine="gpu", new=False, run={"cmd": bad})
        prow("bin-feature:all-gpu-cases:segment", len(_find(lint_testset({"cases": [bc]}, crates_root=real_root)[0], "bin-feature-gate", "G")) == 1)
    # N3 (gap 49c): a cargo command inside a Python list or string literal must not read `http"],` as a feature name
    from validation_lint import _cargo_invocations
    py_src = ('import subprocess\n'
              'subprocess.run(["bash", "-c", "cargo build --release -p laiath-api --features sycl,http"], check=True)\n'
              'subprocess.run(["laiath/target/release/laiath-api", "--x"])\n')
    feats = sorted({f for inv in _cargo_invocations(py_src) for f in inv["feats"]})
    prow("bin-feature:python-list-feature-names", feats == ["http", "sycl"])
    with tempfile.TemporaryDirectory() as t:
        sc = Path(t) / "task" / "scenarios"
        sc.mkdir(parents=True)
        (sc / "drv.py").write_text(py_src, encoding="utf-8")
        gc = _base_case("G", machine="gpu", new=False, run={"cmd": "python3 scenarios/drv.py"})
        got = _find(lint_testset({"cases": [gc]}, crates_root=real_root, task_dir=Path(t) / "task")[0], "bin-feature-gate", "G")
        prow("bin-feature:python-list-no-false-error", not got)
    print("SUITE bin-feature OK")


def test_deps_shape() -> None:
    rule_ok("deps-catch-all")

    def warns(cases):
        return _find(lint_testset({"cases": cases})[1], "deps-catch-all")

    def mk(cid, **kw):
        return _base_case(cid, machine="local", new=False, **kw)

    same = [mk("A", deps=["laiath/**"]), mk("B", deps=["laiath/**"])]
    w = warns(same)
    _row("deps_catch_all_warns", len(w) == 1 and w[0][2].endswith(" | exit: give each case its own deps: (the files its run reads)"))
    _row("deps_default_warns", len(warns([mk("A"), mk("B")])) == 1)
    w2 = _find(lint_testset({"deps": ["laiath/**"], "cases": [mk("A"), mk("B")]})[1], "deps-catch-all")
    _row("deps_message_names_shared_value", len(w2) == 1 and "`laiath/**`" in w2[0][2])
    _row("deps_per_case_clean", not warns([mk("A", deps=["a/x.py"]), mk("B", deps=["b/y.py"])]))
    _row("deps_differing_globs_clean", not warns([mk("A", deps=["a/**"]), mk("B", deps=["b/**"])]))
    _row("deps_single_case_clean", not warns([mk("A", deps=["laiath/**"])]))
    _row("deps_mixed_clean", not warns([mk("A", deps=["laiath/**"]), mk("B", deps=["laiath/**", "x.py"])]))
    gpu = [_base_case(c, machine="gpu", new=False, deps=["laiath/**"]) for c in ("A", "B")]
    errs, wrn = lint_testset({"cases": gpu})
    _row("deps_catch_all_gpu_is_error", len(_find(errs, "deps-catch-all")) == 1 and not _find(wrn, "deps-catch-all"))
    print("SUITE deps-shape OK")


def test_perf_in_smoke() -> None:
    rule_ok("perf-in-smoke")

    def pcase(pid, tier):
        c = _base_case("P", tier=tier)
        c["provenance"]["pid"] = pid
        return c

    def n(pid, tier):
        return len(_find(lint_testset({"cases": [pcase(pid, tier)]})[1], "perf-in-smoke", "P"))

    _row("perf_smoke_warns", n("suite/perf/q", "smoke") == 1)
    _row("perf_legacy_alias_smoke_warns", n("nightly/perf/q", "smoke") == 1)
    _row("perf_full_clean", n("suite/perf/q", "full") == 0)
    _row("perf_new_prefix_smoke_warns", n("new/suite/perf/q", "smoke") == 1)
    print("SUITE perf-in-smoke OK")


def test_replay_case() -> None:
    rule_ok("driver-without-replay-case")
    g = _base_case("D", machine="gpu", run={"cmd": "bash scenarios/drv.sh"})
    loc = _base_case("L", machine="local", new=False,
                     run={"cmd": "python3 .laiath/scripts/validation_status.py replay t D --log x"})
    R = "driver-without-replay-case"
    e = lambda cases: _find(lint_testset({"cases": cases})[0], R)  # noqa: E731
    _row("driver_without_replay_errors", len(e([g])) == 1)
    _row("driver_with_replay_clean", not e([g, loc]))
    _row("replay_skip_reason_clean",
         not e([dict(g, replay="skip", replay_reason="driver is pure shell, no log")]))
    _row("replay_skip_short_reason_errors", len(e([dict(g, replay="skip", replay_reason="short")])) == 1)
    _row("local_case_not_linted", not e([dict(g, machine="local")]))
    _row("non_gpu_remote_machine_linted", len(e([dict(g, machine="b70")])) == 1)
    print("SUITE replay-case OK")


def test_driver_selftest() -> None:
    rule_ok("driver-without-selftest")
    S = "driver-without-selftest"
    errs = lambda cases, td=None: _find(lint_testset({"cases": cases}, task_dir=td)[0], S)  # noqa: E731
    g = _base_case("D", machine="gpu", run={"cmd": "bash scenarios/drv.sh"}, replay="skip",
                   replay_reason="replay not applicable here")
    st = _base_case("S", machine="local", new=False, run={"cmd": "bash scenarios/drv.sh --selftest"})
    _row("driver_without_selftest_errors", len(errs([g])) == 1)
    _row("driver_with_selftest_clean", not errs([g, st]))
    gp = dict(g, run={"cmd": "bash scenarios/drv.py"})
    sx = dict(st, run={"cmd": "python3 scenarios/xdrv.py --selftest"})
    _row("selftest_basename_substring_errors", len(errs([gp, sx])) == 1)
    _row("selftest_skip_reason_clean", not errs([dict(g, selftest="skip", selftest_reason="no request path to stub")]))
    _row("selftest_skip_short_reason_errors", len(errs([dict(g, selftest="skip", selftest_reason="short")])) == 1)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "scenarios").mkdir()
        (d / "scenarios" / "drv.sh").write_text("curl http://x/v1\n", encoding="utf-8")
        _row("http_driver_selftest_without_stub_errors", len(errs([g, st], d)) == 1)
        (d / "scenarios" / "drv.sh").write_text("curl http://x/v1\npython3 -m http.server\n", encoding="utf-8")
        _row("http_driver_with_stub_clean", not errs([g, st], d))
        (d / "scenarios" / "drv.sh").write_text("echo hi\n", encoding="utf-8")
        _row("non_http_driver_selftest_clean", not errs([g, st], d))
        (d / "scenarios" / "live_drv.py").write_text(
            "import urllib.request\nurllib.request.urlopen('http://h/v1')\n", encoding="utf-8")
        n9g = _base_case("N9G", machine="gpu", run={"cmd": f"python3 {d}/scenarios/live_drv.py --port 1"},
                         replay="skip", replay_reason="replay not applicable here")
        n9l = _base_case("N9L", machine="local", new=False,
                         run={"cmd": f"python3 {d}/scenarios/live_drv.py --selftest"})
        res = lint_testset({"cases": [n9g, n9l]}, task_dir=d)[0]
        n = len(_find(res, S)) + len(_find(res, "driver-without-replay-case"))
        _row("replay_n9_driver_shape", n == 1)
        print(f"REPLAY n9-driver-shape errors={n}")
        (d / "scenarios" / "drv.sh").write_text("python3 scenarios/client.py\n", encoding="utf-8")
        (d / "scenarios" / "client.py").write_text("import urllib.request\n", encoding="utf-8")
        _row("http_driver_via_helper_without_stub_errors", len(errs([g, st], d)) == 1)
        (d / "scenarios" / "stub.py").write_text("from http.server import HTTPServer\n", encoding="utf-8")
        (d / "scenarios" / "drv.sh").write_text("python3 scenarios/client.py\npython3 scenarios/stub.py\n", encoding="utf-8")
        _row("http_driver_helper_stub_clean", not errs([g, st], d))
    print("SUITE driver-selftest OK")


def test_budget() -> None:
    rule_ok("testset-over-budget")
    B = "testset-over-budget"
    mk = lambda n: [_base_case(f"C{i}") for i in range(n)]  # noqa: E731
    errs = lambda ts, td=None: _find(lint_testset(ts, task_dir=td)[0], B)  # noqa: E731
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        _row("budget_level1_over_reserve_errors",
             len(errs({"task_type": ["FE"], "cases": mk(19)}, d)) == 0
             and len(errs({"task_type": ["FE"], "cases": mk(20)}, d)) == 1)
        (d / "testset-redteam-1.md").write_text("x", encoding="utf-8")
        _row("budget_after_redteam_uses_max",
             not errs({"task_type": ["FE"], "cases": mk(20)}, d)
             and len(errs({"task_type": ["FE"], "cases": mk(21)}, d)) == 1)
    _row("budget_explicit_header",
         len(errs({"task_type": ["MAINT"], "budget": {"max_cases": 5, "reserve_rt": 0}, "cases": mk(6)})) == 1
         and not errs({"task_type": ["MAINT"], "budget": {"max_cases": 5, "reserve_rt": 0}, "cases": mk(5)}))
    _row("budget_absent_maint_no_rule", not errs({"task_type": ["MAINT"], "cases": mk(40)}))
    _row("budget_malformed_errors",
         len(errs({"budget": {"max_cases": "x"}, "cases": mk(1)})) == 1
         and len(errs({"budget": {"max_cases": 5, "reserve_rt": True}, "cases": mk(1)})) == 1)
    print("SUITE budget OK")


def test_lite() -> None:
    for r in ("lite-type-mismatch", "lite-tier", "lite-cases", "lite-time-cap", "lite-perf", "lite-not-e2e"):
        rule_ok(r)

    def lite_errs(ts, td=None):
        return {e[0] for e in lint_testset(ts, task_dir=td)[0] if e[0].startswith("lite-")}

    def mk(n=1, **kw):
        return [_base_case(f"C{i}", tier="tier0", **kw) for i in range(n)]

    cap = {"case_min": 5, "total_min": 10}
    ok = lambda types, cases: {"task_type": types, "time_cap": cap, "cases": cases}  # noqa: E731
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "task.json").write_text(json.dumps({"meta": {"task_type": "feature-lite"}}), encoding="utf-8")
        _row("lite_valid_fl_no_error", not lite_errs(ok(["FL"], mk(2)), d))
        _row("lite_fl_task_type_matches_dl_mismatch", "lite-type-mismatch" in lite_errs(ok(["DL"], mk(1)), d))
        (d / "task.json").write_text(json.dumps({"meta": {"task_type": "feature-enable"}}), encoding="utf-8")
        _row("lite_fl_on_feature_enable_task_mismatch", "lite-type-mismatch" in lite_errs(ok(["FL"], mk(1)), d))
        (d / "task.json").write_text(json.dumps({"meta": {"task_type": "debug"}}), encoding="utf-8")
        _row("lite_valid_dl_no_error", not lite_errs(ok(["DL"], mk(1)), d))
    _row("lite_mixed_fe_fl_mismatch", "lite-type-mismatch" in lite_errs(ok(["FE", "FL"], mk(1))))
    _row("lite_tier1_case", "lite-tier" in lite_errs(ok(["FL"], [_base_case("C0", tier="tier1")])))
    _row("lite_prep_case", "lite-tier" in lite_errs(ok(["FL"], [_base_case("C0", tier="prep")])))
    _row("lite_eleven_cases", "lite-cases" in lite_errs(ok(["FL"], mk(11))) and "lite-cases" not in lite_errs(ok(["FL"], mk(10))))
    _row("lite_no_time_cap", "lite-time-cap" in lite_errs({"task_type": ["FL"], "cases": mk(1)}))
    _row("lite_case_min_20", "lite-time-cap" in lite_errs({"task_type": ["FL"], "time_cap": {"case_min": 20, "total_min": 10}, "cases": mk(1)}))
    _row("lite_total_min_31", "lite-time-cap" in lite_errs({"task_type": ["FL"], "time_cap": {"case_min": 5, "total_min": 31}, "cases": mk(1)}))
    _row("lite_est_over_case_min", "lite-time-cap" in lite_errs(ok(["FL"], [_base_case("C0", tier="tier0", est_min=6)])))
    _row("lite_sum_over_total", "lite-time-cap" in lite_errs(ok(["FL"], mk(3, est_min=4))))
    pc = _base_case("C0", tier="tier0")
    pc["provenance"] = {"pool": "perf-sweep", "pid": "suite/perf/x", "anchors": []}
    _row("lite_perf_sweep_case", "lite-perf" in lite_errs(ok(["FL"], [pc])))
    _row("lite_heavy_case", "lite-perf" in lite_errs(ok(["FL"], [_base_case("C0", tier="tier0", cost="heavy")])))
    _row("lite_nonlite_testset_untouched", not lite_errs({"task_type": ["FE"], "cases": mk(1)}))

    def n_ne(ts):
        return [e for e in lint_testset(ts, task_dir=None)[0] if e[0] == "lite-not-e2e"]

    cargo = "cd laiath && cargo test -p laiath-api gemma4 -- --nocapture"
    fl9 = []
    for i in range(1, 10):
        c9 = _base_case(f"FL0{i}", tier="tier0", machine="local", run={"cmd": cargo})
        c9["provenance"] = {"pool": "new", "pid": f"new/ci/t1-unit/FL0{i}", "anchors": []}
        fl9.append(c9)
    _row("lite_fl_cargo_test_rejected", len(n_ne(ok(["FL"], fl9))) == 9)
    _row("lite_fl_cargo_cmd_harness_pid_rejected",
         "lite-not-e2e" in lite_errs(ok(["FL"], [_base_case("C0", tier="tier0", run={"cmd": "cargo test -p x"})])))

    def gpu_case(machine):
        gc = _base_case("C0", tier="tier0", machine=machine,
                        run={"cmd": "curl -s http://127.0.0.1:8080/v1/chat/completions -d @req.json"})
        gc["provenance"] = {"pool": "new", "pid": "new/ci/api-test/C0", "anchors": []}
        return gc

    _row("lite_fl_gpu_e2e_accepted", "lite-not-e2e" not in lite_errs(ok(["FL"], [gpu_case("gpu")])))
    _row("lite_fl_gpu_e2e_local_rejected", "lite-not-e2e" in lite_errs(ok(["FL"], [gpu_case("local")])))
    lg = gpu_case("gpu")
    lg["provenance"] = {"pool": "new", "pid": "nightly/t3-e2e/C0", "anchors": []}
    _row("lite_fl_legacy_nightly_e2e_accepted", "lite-not-e2e" not in lite_errs(ok(["FL"], [lg])))
    uc = _base_case("C0", tier="tier0")
    uc["provenance"] = {"pool": "new", "pid": "new/harness-x/C0", "anchors": []}
    _row("lite_fl_unclassified_pid_rejected", "lite-not-e2e" in lite_errs(ok(["FL"], [uc])))
    _row("lite_fl_harness_laiath_dep_rejected",
         "lite-not-e2e" in lite_errs(ok(["FL"], [_base_case(
             "C0", tier="tier0", deps=[".laiath/tmp/worktrees/w/laiath/crates/laiath-api/src/lib.rs"])]))
         and "lite-not-e2e" not in lite_errs(ok(["FL"], [_base_case(
             "C0", tier="tier0", deps=[".laiath/scripts/validation_lint.py"])])))
    _row("lite_dl_cargo_test_accepted", "lite-not-e2e" not in lite_errs(ok(["DL"], fl9)))
    _row("lite_fe_cargo_test_no_lite_rule", "lite-not-e2e" not in lite_errs(ok(["FE"], fl9)))
    print("SUITE lite OK")


def test_required_by() -> None:
    rule_ok("case-without-required-by")
    rule_ok("case-text-verbose")
    rule_ok("new-case-without-landing")
    R, T, L = "case-without-required-by", "case-text-verbose", "new-case-without-landing"
    OK_L = {"lands_at": "laiath/crates/c/src/t.rs", "enroll": "ci"}

    def cs(*cases, tt="FE"):
        return {"task_type": [tt], "cases": list(cases)}

    def res(ts, rule, td=None):
        e, w = lint_testset(ts, task_dir=td)
        return len(_find(e, rule)), len(_find(w, rule))

    def rq(cid="A", **kw):
        d = {"required_by": ["R1"], **OK_L}
        d.update(kw)
        return _base_case(cid, **d)

    def pf(cid, pid, **kw):
        c = _base_case(cid, new=False, **kw)
        c["provenance"] = {"pool": "perf-sweep", "pid": pid, "anchors": []}
        return c

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "prd.md").write_text("R1 first requirement\n", encoding="utf-8")
        (d / "plan.md").write_text("R2 only in plan\n", encoding="utf-8")
        _row("rb_missing_pre_redteam_warns", res(cs(_base_case("A", **OK_L)), R, d) == (0, 1))
        _row("rb_maint_silent", res(cs(_base_case("A"), tt="MAINT"), R, d) == (0, 0)
             and res(cs(_base_case("A"), tt="MAINT"), L, d) == (0, 0))
        _row("rb_r_id_prd_ok", res(cs(rq()), R, d) == (0, 0))
        _row("rb_r_id_plan_ok", res(cs(rq(required_by=["R2"])), R, d) == (0, 0))
        _row("rb_spec_ok", res(cs(rq(required_by=["spec §5a"])), R, d) == (0, 0))
        _row("rb_string_form_ok", res(cs(rq(required_by="R1")), R, d) == (0, 0))
        _row("rb_unknown_id_flagged", res(cs(rq(required_by=["R99"])), R, d) == (0, 1))
        _row("rb_rt_id_flagged", res(cs(rq(required_by=["RT-07"])), R, d) == (0, 1))
        _row("rb_no_docs_shape_only", res(cs(rq(required_by=["R99"])), R) == (0, 0))
        # exemptions
        _row("rb_exempt_new_false", res(cs(_base_case("A", new=False)), R, d) == (0, 0))
        _row("rb_exempt_canary", res(cs(_base_case("A", rung="canary")), R, d) == (0, 0))
        gpu = rq("G", machine="gpu", run={"cmd": "python3 scenarios/drv.py"}, replay="skip",
                 replay_reason="replay not applicable here")
        st = _base_case("S", machine="local", run={"cmd": "python3 scenarios/drv.py --selftest"})
        rp = _base_case("P", machine="local", run={"cmd": "python3 x.py replay t G --log l"})
        st2 = _base_case("S", machine="local", run={"cmd": "python3 scenarios/other.py --selftest"})
        _row("rb_exempt_selftest", res(cs(gpu, st), R, d) == (0, 0))
        _row("rb_exempt_replay", res(cs(gpu, rp), R, d) == (0, 0))
        _row("rb_unused_selftest_not_exempt", res(cs(gpu, st2), R, d) == (0, 1))
        _row("rb_perf_repeat_flagged", res(cs(pf("A", "[1k]"), pf("B", "[1k]+x")), R, d) == (0, 1))
        _row("rb_perf_distinct_clean", res(cs(pf("A", "[1k]"), pf("B", "[32k]")), R, d) == (0, 0))
        # text
        ev = lambda n, why="w": [{"pattern": f"p{i}", "why": why} for i in range(n)]  # noqa: E731
        _row("tv_17_warns", res(cs(rq(evidence_required=ev(17))), T) == (0, 1))
        _row("tv_16_clean", res(cs(rq(evidence_required=ev(16))), T) == (0, 0))
        _row("tv_why_rt_warns", res(cs(rq(evidence_required=ev(1, "RT-07 says so"))), T) == (0, 1))
        _row("tv_maint_silent", res(cs(rq(evidence_required=ev(17)), tt="MAINT"), T) == (0, 0))
        # landing
        lc = lambda **kw: _base_case("A", required_by=["R1"], **kw)  # noqa: E731
        _row("ld_crate_ok", res(cs(lc(**OK_L)), L, d) == (0, 0))
        _row("ld_e2e_nightly_ok",
             res(cs(lc(lands_at="workloads/tests_e2e/test_x.py", enroll="nightly")), L, d) == (0, 0))
        _row("ld_missing_warns", res(cs(lc()), L, d) == (0, 1))
        _row("ld_laiath_flagged",
             res(cs(lc(lands_at=".laiath/tasks/t/scenarios/d.py", enroll="ci")), L, d) == (0, 1))
        _row("ld_abs_flagged",
             res(cs(lc(lands_at="/abs/laiath/crates/c/tests/t.rs", enroll="ci")), L, d) == (0, 1))
        _row("ld_dotdot_flagged", res(cs(lc(lands_at="workloads/../x.py", enroll="ci")), L, d) == (0, 1))
        _row("ld_enroll_weekly_flagged",
             res(cs(lc(lands_at="workloads/t.py", enroll="weekly")), L, d) == (0, 1))
        _row("ld_none_reason_ok",
             res(cs(lc(lands_at="none", landing_reason="one-off acceptance check")), L, d) == (0, 0))
        _row("ld_none_short_flagged",
             res(cs(lc(lands_at="none", landing_reason="short")), L, d) == (0, 1))
        _tn = dict(lands_at="laiath/crates/c/tests/t.rs", enroll="todo-nightly")
        _tok = "needs a sycl nightly job for crate c"
        _row("ld_todo_crate_ok",
             res(cs(lc(**_tn, todo=_tok, run={"cmd": "cargo test -p c --features sycl"})), L, d) == (0, 0))
        _row("ld_todo_missing_flagged", res(cs(lc(**_tn)), L, d) == (0, 1))
        _row("ld_todo_short_flagged", res(cs(lc(**_tn, todo="short")), L, d) == (0, 1))
        _row("ld_todo_bad_path_flagged",
             res(cs(lc(lands_at=".laiath/tasks/t/x.py", enroll="todo-nightly", todo=_tok)), L, d) == (0, 1))
        _row("ld_none_ci_gap_flagged",
             res(cs(lc(lands_at="none", landing_reason="GPU-only test, no CI path runs it")), L, d) == (0, 1))
        _row("ld_none_one_off_mentions_ci_clean",
             res(cs(lc(lands_at="none", landing_reason="one-off check of the CI log parser")), L, d) == (0, 0))
        _row("ld_exempt_canary_selftest_oldpick",
             res(cs(_base_case("A", rung="canary")), L, d) == (0, 0)
             and res(cs(gpu, st), L, d) == (0, 0)
             and res(cs(_base_case("A", new=False)), L, d) == (0, 0))
        # R17: crate landings a CI job really runs
        lrow = lambda lid, la, en, cmd: (lid, res(cs(_base_case(  # noqa: E731
            "A", required_by=["R1"], lands_at=la, enroll=en, run={"cmd": cmd})), L, d) == (0, 1))
        lrows = [lrow("A", "laiath/crates/c/src/t.rs", "ci", "cargo test -p c --lib"),
                 lrow("B", "laiath/crates/c/tests/t.rs", "ci", "cargo test -p c --lib"),
                 lrow("C", "laiath/crates/c/src/t.rs", "ci", "cargo test -p c --features sycl --lib"),
                 lrow("D", "laiath/crates/laiath-kernels/tests/k.rs", "nightly", "cargo test -p laiath-kernels --features sycl"),
                 lrow("E", "workloads/tests_e2e/test_x.py", "nightly", "pytest workloads/tests_e2e/test_x.py"),
                 lrow("F", "laiath/crates/c/src/t.rs", "nightly", "cargo test -p c --lib")]
        fl = ",".join(i for i, f in lrows if f)
        print(f"LANDING ci-path flagged={fl}")
        _row("landing_ci_path", fl == "B,C,F")
        # R9b: doc:<path>#<anchor> references
        (d / "plan.md").write_text("R2 only in plan\n## 16.5 amendment\nbody Anchor only here\n", encoding="utf-8")
        drow = lambda did, ref: (did, res(cs(rq(required_by=[ref])), R, d) == (0, 1))  # noqa: E731
        drows = [drow("D1", "doc:docs/architecture/authoritative-architecture.md#Overview"),
                 drow("D2", "doc:plan.md#16.5"),
                 drow("D3", "doc:docs/no-such-file.md#F-axis"),
                 drow("D4", "doc:plan.md#Anchor"),
                 drow("D5", "doc:../x.md#a"),
                 drow("D6", "doc:plan.md"),
                 drow("D7", "doc:.claude/agents/plan.md#Workflow")]
        dl = ",".join(i for i, f in drows if f)
        print(f"REQUIRED-BY doc-ref flagged={dl}")
        _row("required_by_doc_ref", dl == "D3,D4,D5,D6,D7")
        # _driver_texts(paths=)
        (d / "scenarios").mkdir()
        (d / "scenarios" / "d.py").write_text("import subprocess\nsubprocess.run(['python3', 'h.py'])\n", encoding="utf-8")
        (d / "scenarios" / "h.py").write_text("print('h')\n", encoding="utf-8")
        pth: list = []
        t1 = _driver_texts("python3 scenarios/d.py", d, pth)
        _row("driver_texts_paths", [q.name for q in pth] == ["d.py", "h.py"]
             and t1 == _driver_texts("python3 scenarios/d.py", d) and len(t1) == 3)
        # error once a red-team file exists
        (d / "testset-redteam-1.md").write_text("x", encoding="utf-8")
        _row("rb_missing_after_redteam_errors", res(cs(_base_case("A", **OK_L)), R, d) == (1, 0))
        _row("ld_missing_after_redteam_errors", res(cs(lc()), L, d) == (1, 0))
        _row("tv_stays_warning_after_redteam", res(cs(rq(evidence_required=ev(17))), T, d) == (0, 1))
    # n9-shaped replay fixture
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "prd.md").write_text("R1 a\nR2 b\n", encoding="utf-8")
        (d / "plan.md").write_text("plan\n", encoding="utf-8")
        (d / "testset-redteam.md").write_text("x", encoding="utf-8")
        V = lambda cid, **kw: _base_case(cid, **{"machine": "gpu", "run": {"cmd": "echo ok"}, **kw})  # noqa: E731
        cases = [
            pf("V00", "x/0"),
            _base_case("V20", rung="canary", machine="gpu"),
            _base_case("V07", machine="local", run={"cmd": "python3 scenarios/live_driver.py --selftest"}),
            V("V21", run={"cmd": "python3 scenarios/live_driver.py"}, replay="skip",
              replay_reason="replay not applicable here", required_by=["R1"], **OK_L),
            V("V01", required_by=["R2"], **OK_L),
            V("V10", required_by=["spec §2"], lands_at="none", landing_reason="no pre-existing test edited"),
            pf("V30", "[1k]"), pf("V31", "[32k]"),
            V("V12"),
            V("V24", required_by=["RT-07"], lands_at=".laiath/tasks/t/scenarios/d.py", enroll="ci"),
            pf("V32", "[1k]+offload"),
        ]
        e, w = lint_testset(cs(*cases), task_dir=d)
        ids = {c for r, c, _m in e + w if r == R}
        lids = {c for r, c, _m in e + w if r == L}
        print(f"REPLAY n9-required-by flagged={','.join(sorted(ids))}")
        _row("replay_required_by_ids", ids == {"V12", "V24", "V32"})
        print(f"REPLAY n9-landing flagged={','.join(sorted(lids))}")
        _row("replay_landing_ids", lids == {"V12", "V24"})
    print("SUITE required-by OK")


def test_test_cost() -> None:
    for r in ("deterministic-deprecated", "passes-invalid", "case-without-est", "case-latency-unjustified", "whole-suite-run"):
        rule_ok(r)
    D, E, L, W = "deterministic-deprecated", "case-without-est", "case-latency-unjustified", "whole-suite-run"

    def ts(*cases, **top):
        return {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": list(cases), **top}

    def lint(t, td=None):
        return lint_testset(t, task_dir=td)

    def n(items, rule, cid=None):
        return len(_find(items, rule, cid))

    # l1
    ok = _base_case("A", machine="local", deterministic=True)
    _row("cost_deterministic",
         n(lint(ts(ok))[1], D, "A") == 1 and n(lint(ts(ok))[0], D) == 0
         and all(
             n(lint(ts({**ok, **kw}))[1], D, "A") == 1 and n(lint(ts({**ok, **kw}))[0], D) == 0
             for kw in (
                 {"machine": None}, {"machine": "gpu"}, {"server": _server()}, {"rung": "cheap"}, {"flaky": True},
                 {"run": {"cmd": "REPEAT_RUN=2 echo ok"}},
                 {"provenance": {"pool": "perf-sweep", "pid": "suite/perf/x", "anchors": []}},
                 {"deterministic": "yes"},
             )
         ) and n(lint(ts(_base_case("B", machine="local")))[1], D) == 0)
    # l2
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        c0 = _base_case("A", est_min=0)
        c1 = _base_case("B")
        del c1["est_min"]
        e, w = lint(ts(c0, c1), d)
        _row("cost_est_missing_warning_phase", n(e, E) == 0 and n(w, E) == 2)
        (d / "testset-redteam.md").write_text("x", encoding="utf-8")
        e, w = lint(ts(c0, c1), d)
        _row("cost_est_missing_error_phase", n(e, E) == 2 and n(w, E) == 0)
        _row("cost_est_fraction_ok", n(lint(ts(_base_case("A", est_min=0.05)), d)[0], E) == 0)
    # l4
    c = lambda **kw: lint(ts(_base_case("A", **kw)))[1]  # noqa: E731
    _row("cost_latency_reason",
         n(c(est_min=3), L) == 1 and n(c(est_min=3, latency_reason="slow"), L) == 1
         and n(c(est_min=3, latency_reason="long reason without any id"), L) == 1
         and n(c(est_min=3, latency_reason="R7 neighbours: suites no smoke case runs"), L) == 0
         and n(c(est_min=8, machine="gpu"), L) == 0 and n(c(est_min=11, machine="gpu"), L) == 1)
    # l5
    def wsr(cmd, est=2, **kw):
        t = ts(_base_case("A", tier="full", est_min=est, latency_reason=None, run={"cmd": cmd}, **kw))
        if t["cases"][0]["latency_reason"] is None:
            del t["cases"][0]["latency_reason"]
        return n(lint(t)[1], W)
    full = ts(_base_case("A", tier="full", est_min=2, run={"cmd": "python3 x/_test_a.py | tail -2"}),
              mandatory={"neighbours": {"cases": ["A"]}})
    _row("cost_whole_suite",
         wsr("python3 x/_test_a.py | tail -2") == 1 and wsr("set -o pipefail; python3 x/_test_a.py 2>&1 | tail") == 1
         and wsr("python3 x/_test_a.py s1 s2") == 0 and wsr("pytest dir/ -q") == 1 and wsr("pytest a.py b.py") == 1
         and wsr("pytest a.py -k foo") == 0 and wsr("pytest a.py::t") == 0
         and n(lint(full)[1], W) == 0 and wsr("python3 x/_test_a.py | tail -2", est=0.5) == 0)
    # l6
    tpath = SCRIPTS_DIR.parent / "tasks" / "10-03-harness-round7" / "validation-testset.yaml"
    if not tpath.is_file():
        print("cost_this_testset ... SKIP")
    else:
        e, w = lint_testset(yaml.safe_load(tpath.read_text(encoding="utf-8")), task_dir=tpath.parent)
        _row("cost_this_testset",
             not any(it[0] in ("passes-invalid", E, L, W) for it in e + w))
    print("SUITE test-cost OK")


def test_passes() -> None:
    P = "passes-invalid"
    S = "passes-signal-single"
    G = "passes-legacy-testset"
    D = "deterministic-deprecated"
    for r in (P, S, G, D):
        rule_ok(r)
    R = "sampling: greedy near-tie flips"

    def ts(*cases, **top):
        return {"schema": "validation-testset/v2", "task_type": ["MAINT"], "pass_policy": "explicit",
                "cases": list(cases), **top}

    def lint(*cases, **top):
        return lint_testset(ts(*cases, **top))

    def c(**kw):
        return _base_case("A", **kw)

    _row("passes_default_one", declared_passes(c()) == 1 and declared_passes(c(passes=1)) == 1)
    _row("passes_two_ok", declared_passes(c(passes=2)) == 2
         and not _find(lint(c(passes=2, passes_reason=R))[0], P)
         and all(t in RULES["passes-invalid"] for t in PASSES_REASON_TOKENS))
    bad = ({"passes": 3}, {"passes": 0}, {"passes": True}, {"passes": "2"}, {"passes": 2},
           {"passes": 2, "passes_reason": "vibes: some long enough detail"},
           {"passes": 2, "passes_reason": "sampling: short"})
    _row("passes_invalid_matrix",
         all(len(_find(lint(c(**kw))[0], P, "A")) == 1 for kw in bad)
         and all(declared_passes(c(**kw)) == 2 for kw in bad))
    perf = {"provenance": {"pool": "perf-sweep", "pid": "suite/perf/x", "anchors": []}}
    perfn = {"provenance": {"pool": "perf-sweep", "pid": "new/suite/perf/x", "anchors": []}}
    sig = (perf, perfn, {"run": {"cmd": "run --temperature 0.7"}}, {"run": {"cmd": "run temperature: 0.7"}},
           {"run": {"cmd": "run do_sample=true"}},
           {"server": {**_server(), "argv": ["--temperature=0.6"]}},
           {"server": {**_server(), "argv": ["--temperature", "0.6"]}},
           {"run": {"cmd": "xargs -P4 concurrent_client"}}, {"flaky": True})
    quiet = ({}, {"run": {"cmd": "run --temperature 0"}}, {"run": {"cmd": "run temperature: 0.0"}},
             {"server": {**_server(), "argv": ["--max-concurrent", "2"]}},
             {"server": {**_server(), "argv": ["--temperature", "0"]}},
             {**perf, "passes": 1, "passes_reason": "single perf sample vs base with tolerance"},
             {**perf, "passes": 2, "passes_reason": "perf: ten percent noise on one run"},
             {"flaky": True, "passes": 2, "passes_reason": R})
    _row("passes_signal_matrix",
         all(len(_find(lint(c(**kw))[1], S, "A")) == 1 for kw in sig)
         and all(not _find(lint(c(**kw))[1], S) for kw in quiet))
    smoke = _base_case("S1", tier="smoke")
    w = lint_testset({"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": [smoke]})[1]
    _row("passes_legacy_header",
         len(_find(w, G)) == 1 and "S1" in _find(w, G)[0][2]
         and not _find(lint(smoke)[1], G)
         and not _find(lint_testset({"schema": "validation-testset/v2", "task_type": ["MAINT"],
                                     "cases": [{**smoke, "deterministic": True}]})[1], G)
         and not _find(lint_testset({"schema": "validation-testset/v2", "task_type": ["MAINT"],
                                     "cases": [{**smoke, "passes": 2, "passes_reason": R}]})[1], G))
    _row("deterministic_deprecated",
         len(_find(lint(c(deterministic=True))[1], D, "A")) == 1 and not _find(lint(c())[1], D))
    one, two = c(), c(passes=2, passes_reason=R)
    _row("weakening_passes_lowered",
         _classes(weakening_findings(two, one)) == ["passes-lowered"]
         and _classes(weakening_findings(one, two)) == []
         and _classes(weakening_findings(two, {**two, "passes_reason": "sampling: reworded detail text"})) == []
         and _classes(weakening_findings(c(deterministic=True), one)) == [])
    fx = yaml.safe_load((FIXTURES / "newtest11" / "validation-testset.yaml").read_text(encoding="utf-8"))
    e, w = lint_testset(fx)
    legacy = set(re.findall(r"V\d+", _find(w, G)[0][2])) if _find(w, G) else set()
    _row("replay_n11_passes",
         legacy == {"V01", "V03", "V07", "V10", "V11", "V12"}
         and {x[1] for x in _find(w, D)} == {"V02", "V05", "V17", "V19"}
         and {x[1] for x in _find(w, S)} == {"V15", "V16"}
         and not _find(e, P))
    print("SUITE passes OK")


def test_gguf_analysis() -> None:
    import tempfile
    from validation_lint import GGUF_ANALYSIS_ANCHORS
    anchors = ["Inputs", "Metadata diff", "Tensor diff", "Layer pattern",
               "Tokenizer and chat template", "Nearest integrated model", "Engine impact",
               "Kernel impact", "Risks"]

    def ts(tt: str, feature_gguf: bool = False) -> dict:
        d = {"task_type": [tt], "cases": [_base_case("C1")]}
        if feature_gguf:
            d["target"] = {"model": "m", "feature_gguf": "x.gguf"}
        return d

    def run(testset: dict, heads: list | None, td_none: bool = False) -> list:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            if heads is not None:
                (d / "gguf-analysis.md").write_text("".join(f"## {h}\ntext\n" for h in heads), encoding="utf-8")
            e, w = lint_testset(testset, task_dir=None if td_none else d)
            return [it for it in e + w if it[0] == "gguf-analysis"]

    rule_ok("gguf-analysis")
    _row("me-missing", len(run(ts("ME"), None)) == 1)
    part = run(ts("ME"), anchors[:-1])
    _row("me-partial", len(part) == 1 and "Risks" in part[0][2])
    _row("me-complete", run(ts("ME"), anchors) == [])
    _row("fe-feature-gguf-missing", len(run(ts("FE", True), None)) == 1)
    _row("fe-plain", run(ts("FE"), None) == [])
    _row("maint", run(ts("MAINT"), None) == [])
    _row("no-task-dir", run(ts("ME"), None, td_none=True) == [])
    _row("anchors-tuple", list(GGUF_ANALYSIS_ANCHORS) == anchors)
    old = run(ts("ME"), [a for a in anchors if a not in ("Engine impact", "Kernel impact")])
    _row("me-old-seven", len(old) == 1 and "Engine impact" in old[0][2] and "Kernel impact" in old[0][2])
    def run_new(testset: dict, prd: str, heads: list | None) -> list:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "task.json").write_text(json.dumps({"createdTs": "2026-10-21T00:00:00Z"}), encoding="utf-8")
            (d / "prd.md").write_text(prd, encoding="utf-8")
            if heads is not None:
                (d / "gguf-analysis.md").write_text("".join(f"## {h}\ntext\n" for h in heads), encoding="utf-8")
            e, w = lint_testset(testset, task_dir=d)
            return [it for it in e + w if it[0] == "gguf-analysis"]

    named, plain = "# T\n\nLoad Qwen3-8B-Q4.gguf.\n", "# T\n\nAdd a thing.\n"
    _row("trigger-required", len(run_new(ts("MAINT"), named, None)) == 1)
    r = run_new(ts("ME"), plain, None)
    _row("me-post-cutoff-required", len(r) == 1)
    _row("me-unmarked-routes-rescope", len(r) == 1 and "GGUF-ANALYSIS spawn, then re-run scope" in r[0][2])
    _row("trigger-without-me", run_new(ts("MAINT"), named, anchors) == [])
    def run_child(testset: dict, parent_heads: list | None) -> list:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "par").mkdir()
            (root / "kid").mkdir()
            (root / "kid" / "task.json").write_text(json.dumps({"parent": "par"}), encoding="utf-8")
            if parent_heads is not None:
                (root / "par" / "gguf-analysis.md").write_text(
                    "".join(f"## {h}\ntext\n" for h in parent_heads), encoding="utf-8")
            e, w = lint_testset(testset, task_dir=root / "kid")
            return [it for it in e + w if it[0] == "gguf-analysis"]

    _row("child-uses-parent-analysis", run_child(ts("ME"), anchors) == [])
    _row("child-parent-analysis-partial", len(run_child(ts("ME"), anchors[:-1])) == 1)
    _row("child-parent-without-analysis", len(run_child(ts("ME"), None)) == 1)
    print("gguf-analysis ... ok")


_SCOPE_FIX = FIXTURES / "scope" / "r17"
_DECOUPLE_FILES = (
    ".laiath/scripts/validation_lint.py", ".laiath/scripts/validation_status.py", ".laiath/scripts/scope_validate.py",
    ".claude/hooks/implement-dispatch-gate.py", "skills/governance/harness-monitor/scripts/collect.py",
    "skills/governance/harness-monitor/scripts/problems.py",
)


def _srow(name: str, cond: bool) -> None:
    if not cond:
        print(f"FAIL: scope_json {name}", file=sys.stderr)
        sys.exit(1)
    print(f"scope_json {name} ok")


def test_scope_json() -> None:
    os.environ.pop("LAIATH_REF_REPOS_LOCK", None)  # RT-45: r17 fixture path check off
    import json
    import shutil
    import tempfile

    for r in ("scope-decisions-missing", "scope-component-uncited", "scope-decision-flipped", "scope-deliverable-uncited",
              "scope-json-missing", "config-dimension-uncited", "registry-proposal-unlanded", "reference-finding-undispositioned",
              "config-unmapped-unreviewed", "reference-conclusion-uncopied", "reference-conclusion-flipped", "scope-not-done-planned", "scope-deferred-unsettled", "scope-deferred-mismatch"):
        rule_ok(r)
    for gone in ("scope-statement-uncited", "scope-title-component", "scope-narrowed", "config-matrix-missing"):
        assert gone not in RULES, gone

    # decouple guard: no keyword regex constant, no quoted engine-feature literal in the harness files
    root = SCRIPTS_DIR.parent.parent
    bad = []
    for rel in _DECOUPLE_FILES:
        if not (root / rel).is_file():  # V04 runs in a temp copy of .laiath/scripts + docs/features only
            if rel.replace("\\", "/").startswith(".laiath/scripts/"):
                bad.append((rel, "absent"))
            continue
        txt = (root / rel).read_text(encoding="utf-8", errors="replace")
        for pat in (r"CONFIG_MATRIX_TOKENS", r"_KEEP_RE\b", r"_NARROW_RE\b", r"_MANDATORY_VERB_RE\b", r"_MANDATORY_ANY_RE\b",
                    r"_TITLE_COMPOUND_RE\b", r"""["'](?:tq|swa|mtp|uma|gdn)["']"""):
            if re.search(pat, txt, re.I):
                bad.append((rel, pat))
    _srow("decouple-guard", not bad)
    if bad:
        print(bad, file=sys.stderr)

    ledger_plan = (_SCOPE_FIX / "plan-r17-ledger.md").read_text(encoding="utf-8")
    clean_plan = (_SCOPE_FIX / "plan-clean.md").read_text(encoding="utf-8")
    scope0 = json.loads((_SCOPE_FIX / "scope.json").read_text(encoding="utf-8"))
    cases = [_base_case(c, machine="local") for c in ("V01", "V02")]

    # synthetic registry/properties root for the computed config candidates (no code_ref existence needed here)
    import config_candidates as cc
    cc_root = Path(tempfile.mkdtemp(prefix="lintscope_cc_"))
    (cc_root / "docs" / "features").mkdir(parents=True)
    (cc_root / cc.REGISTRY_REL).write_text(
        "features:\n  - feature_id: feat-a\n    evidence:\n      code_refs:\n        - x/feat_a.rs\n  - feature_id: feat-none\n",
        encoding="utf-8")
    (cc_root / cc.PROPERTIES_REL).write_text(json.dumps({"schema": "laiath.platform-properties/v1", "engine_roots": ["x/"], "properties": [
        {"id": "prop-b", "label": "b", "kind": "platform", "code_refs": ["x/prop_b.rs"], "applies_if": "x", "added_by": "t"}]}), encoding="utf-8")
    cc_saved = cc.REPO_ROOT
    cc.REPO_ROOT = cc_root

    def run(plan: str | None, scope=scope0, tt: str = "FE", prd_extra: str = "", cases=cases, rules=None, wp=None) -> list:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            # fixtures are checked out with CRLF under core.autocrlf=true; scope.json's prd_sha256 is the LF hash
            (d / "prd.md").write_bytes((_SCOPE_FIX / "prd.md").read_bytes().replace(b"\r\n", b"\n"))
            for name, text in (wp or {}).items():
                (d / "wp").mkdir(exist_ok=True)
                (d / "wp" / name).write_text(text, encoding="utf-8")
            if prd_extra:
                with open(d / "prd.md", "a", encoding="utf-8") as f:
                    f.write(prd_extra)
            if scope is not None:
                (d / "scope").mkdir()
                (d / "scope" / "scope.json").write_text(json.dumps(scope), encoding="utf-8")
            if plan is not None:
                (d / "plan.md").write_text(plan, encoding="utf-8")
            e, w = lint_testset({"task_type": [tt], "cases": cases}, task_dir=d)
            return [it for it in e + w if it[0].startswith(("scope-", "config-", "registry-", "reference-"))
                    and (rules is None or it[0] in rules)]

    def ids(got):
        return [g[0] for g in got]

    r17 = run(ledger_plan)
    _srow("r17-narrowed-include", any(g[0] == "scope-deliverable-uncited" and "D2" in g[2] for g in r17)
          and not any(g[0] in ("scope-decision-flipped", "scope-component-uncited") for g in r17))
    cited_no_what = ledger_plan.replace("GDN stays", "D2: GDN stays")
    _srow("r17-narrowed-cited", any(g[0] == "scope-deliverable-uncited" and "D2" in g[2] and "lacks" in g[2]
                                      for g in run(cited_no_what)))
    _srow("clean-plan", run(clean_plan) == [])
    nocase = clean_plan.replace("| V02 |", "| none |")
    _srow("deliverable-no-case", any(g[0] == "scope-deliverable-uncited" and "names no testset case" in g[2] for g in run(nocase)))
    _srow("r17-flipped", "scope-decision-flipped" in ids(run(clean_plan.replace("| C1 | include -> R1, R2, R4 |", "| C1 | exclude |"))))
    _srow("component-uncited", ids(run(clean_plan.replace("| C2 | include -> R3 |\n", ""))) == ["scope-component-uncited"])
    no_dims = {k: v for k, v in scope0.items() if k != "config_dimensions"}
    cr = ("config-dimension-uncited", "config-unmapped-unreviewed")
    files = lambda *ps: {"WP1.md": "# WP1\n## Files\n" + "".join(f"- `{x}` - edit\n" for x in ps)}  # noqa: E731
    row_a = clean_plan.replace("| gdn | V01 |\n", "| gdn | V01 |\n| feat-a | V01 |\n")
    got = run(clean_plan, scope=no_dims, rules=("config-dimension-uncited",), wp=files("x/feat_a.rs"))
    _srow("candidate-uncited", ids(got) == ["config-dimension-uncited"] and "feat-a" in got[0][2]
          and run(row_a, scope=no_dims, rules=("config-dimension-uncited",), wp=files("x/feat_a.rs")) == []
          and ids(run(clean_plan, scope=None, rules=("config-dimension-uncited",), wp=files("x/prop_b.rs"))) == ["config-dimension-uncited"])
    um = run(clean_plan, scope=no_dims, rules=cr, wp=files("x/other.rs"))
    _srow("unmapped-unreviewed", ids(um) == ["config-unmapped-unreviewed"]
          and run(clean_plan.replace("| gdn | V01 |\n", "| unmapped | n/a: reviewed |\n"), scope=no_dims, rules=cr, wp=files("x/other.rs")) == []
          and run(clean_plan, scope=no_dims, rules=cr, wp=files("docs/other.md")) == [])
    _srow("harness-only-no-candidate", run(clean_plan, scope=no_dims, rules=cr, wp=files(".laiath/scripts/a.py", "skills/governance/b.md")) == [])
    prop_scope = json.loads(json.dumps(scope0))
    prop_scope["registry_proposals"] = [{"id": "P1", "kind": "feature", "label": "x", "why": "y", "components": ["C2"]}]
    p_ok = clean_plan.replace("## 2. Config matrix", "| R5 | P1: land prop-new in docs/features/platform-properties.json | WP9 | docs | V01 |" + chr(10) * 2 + "## 2. Config matrix")
    prop_cases = [_base_case("V01", machine="local", deps=["docs/features/platform-properties.json"]), _base_case("V02", machine="local")]
    pr = ("registry-proposal-unlanded",)
    _srow("proposal-unlanded", ids(run(clean_plan, scope=prop_scope, rules=pr)) == list(pr)
          and ids(run(p_ok, scope=prop_scope, rules=pr)) == list(pr)
          and run(p_ok, scope=prop_scope, cases=prop_cases, rules=pr) == [])
    fnd_scope = json.loads(json.dumps(scope0))
    fnd_scope["reference_findings"] = [{"id": "F1", "component": "C1", "repo": "llama.cpp", "path_line": "a.c:1",
                                        "what": "w", "borrowable": "yes"}]
    no_borrow = clean_plan.split("\n## 3. Reference borrow")[0]
    _srow("finding-undispositioned", ids(run(no_borrow, scope=fnd_scope, rules=("reference-finding-undispositioned",)))
          == ["reference-finding-undispositioned"]
          and run(no_borrow + "\n## Reference borrow\n| F1 | adopt -> WP2 |\n", scope=fnd_scope) == []
          and run(no_borrow + "\n## Reference borrow\n| F1 | reject: not applicable here |\n", scope=fnd_scope) == [])
    _srow("scope-json-missing", ids(run(clean_plan, scope=None)) == ["scope-json-missing"]
          and run(clean_plan, scope=None, tt="MAINT") == [])
    _srow("validate-passthrough", "scope-stale-prd" in ids(run(clean_plan, prd_extra="\nA later line.\n")))
    legacy = "# Plan\n## 0. Scope decisions\n| S1 | prd.md:1 \"x\" | include -> R1 |\n## 1. Ledger\n| R | req | WP | f | Cases |\n|---|---|---|---|---|\n| R1 | host KV tier | WP1 | a.rs | V01 |\n"
    _srow("no-scope-silent", run(legacy, scope=None) == [])

    def chapter(used=(), not_done=(), conclusion="Nothing referenced - harness only task"):
        return {**scope0, "conclusions": {"must_do": [], "not_done": [{"component": c} for c in not_done],
                                          "reference": {"used": [{"finding": f, "must_do": "C1", "how": "h"} for f in used],
                                                        "not_used": [], "conclusion": conclusion}}}
    rc = ("reference-conclusion-uncopied", "reference-conclusion-flipped")
    none_row = "\n## Reference conclusion\n| none | Nothing referenced - harness only task |\n"
    ch0 = chapter()
    _srow("reference-conclusion",
          ids(run(clean_plan, scope=ch0, rules=rc)) == ["reference-conclusion-uncopied"]
          and ids(run(clean_plan + none_row.replace("harness only", "harness-only"), scope=ch0, rules=rc)) == ["reference-conclusion-uncopied"]
          and run(clean_plan + none_row, scope=ch0, rules=rc) == []
          and "reference-conclusion-flipped" in ids(run(clean_plan + "\n## Reference conclusion\n| F2 | use -> WP1 |\n", scope=chapter(used=("F1",)), rules=rc))
          and run(clean_plan + "\n## Reference conclusion\n| F1 | use -> WP1 |\n", scope=chapter(used=("F1",), conclusion="used F1"), rules=rc) == []
          and "reference-conclusion-flipped" in ids(run(clean_plan + none_row, scope=chapter(used=("F1",)), rules=rc)))
    rw = clean_plan + "\n## Reference conclusion\n| F1 | %s |\n"
    ch1 = chapter(used=("F1",), conclusion="used F1")
    _srow("reference-use-wp",
          "reference-conclusion-flipped" in ids(run(rw % "maybe later", scope=ch1, rules=rc))
          and any("carries no ledger row" in g[2] for g in run(rw % "use -> WP3", scope=ch1, rules=rc))
          and run(rw % "use -> WP1", scope=ch1, rules=rc) == [])
    nd = ["scope-not-done-planned"]
    ch3 = chapter(not_done=("C3",))
    plan3 = clean_plan + none_row
    case3 = [_base_case("V01", machine="local", title="covers C3 work"), _base_case("V02", machine="local")]
    case3b = [_base_case("V01", machine="local", required_by=["C3"]), _base_case("V02", machine="local")]
    _srow("not-done-planned",
          run(plan3, scope=ch3, rules=nd) == []
          and ids(run(plan3.replace("| WP2 | radix.rs |", "| WP2 | radix.rs C3 |"), scope=ch3, rules=nd)) == nd
          and ids(run(plan3.replace("Extend GDN state", "C3: Extend GDN state"), scope=ch3, rules=nd)) == nd
          and ids(run(plan3, scope=ch3, rules=nd, wp={"WP1.md": "# WP1\n## Files\n- `a.py` for C3\n"})) == nd
          and run(plan3, scope=ch3, rules=nd, wp={"WP1.md": "# WP1\n## Contracts\nC3 is out\n"}) == []
          and ids(run(plan3, scope=ch3, rules=nd, cases=case3)) == nd
          and ids(run(plan3, scope=ch3, rules=nd, cases=case3b)) == nd)
    _srow("legacy-no-chapter",
          ids(run(no_borrow, scope=fnd_scope, rules=("reference-finding-undispositioned",) + rc)) == ["reference-finding-undispositioned"])
    # R9a C-SETTLE: deferred items settled by plan (fixtures/scope/deferred, Q1 only, Q2/C3 dropped)
    dfx = FIXTURES / "scope" / "deferred"
    dscope = json.loads((dfx / "scope.json").read_text(encoding="utf-8"))
    dscope["components"] = [c for c in dscope["components"] if c["id"] != "C3"]
    dscope["conclusions"]["deferred"] = dscope["conclusions"]["deferred"][:1]
    BASIS = "export needs the cache modules, which the design lists"

    def dscope_with(**pd):
        sc = json.loads(json.dumps(dscope))
        if pd:
            sc["conclusions"]["deferred"][0]["plan_decision"] = {
                "choice": "include", "outcome": "include", "basis": BASIS, "by": "auto-decide", "revision": 1, **pd}
        else:
            sc["conclusions"]["deferred"][0].pop("plan_decision", None)
        return sc

    def dplan(row="| Q1 | include | include -> R2 | by: auto-decide | " + BASIS + " |", srow="| C2 | deferred -> Q1 |",
              r2="| R2 | C2: export mode | WP2 | b.py | V01 |"):
        return ("# Plan\n## Scope decisions\n| C1 | include -> R1 |\n" + srow + "\n## Ledger\n| R | req | WP | f | Cases |\n|---|---|---|---|---|\n"
                "| R1 | D1: Add a widget cache layer to the request path | WP1 | a.py | V01 |\n" + r2 + "\n"
                "## Deferred decisions\n" + row + "\n")

    drules = ("scope-deferred-unsettled", "scope-deferred-mismatch", "scope-decision-flipped", "scope-not-done-planned",
              "scope-plan-decision-form", "scope-component-uncited")

    def drun(plan, sc):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "prd.md").write_bytes((dfx / "prd.md").read_bytes().replace(b"\r\n", b"\n"))
            (d / "scope").mkdir()
            (d / "scope" / "scope.json").write_text(json.dumps(sc), encoding="utf-8")
            (d / "plan.md").write_text(plan, encoding="utf-8")
            e, w = lint_testset({"task_type": ["FE"], "cases": cases}, task_dir=d)
            got = [it for it in e + w if it[0] in drules]
            helper = deferred_settlement_findings(d)
            assert all(h[0] in ("scope-deferred-unsettled", "scope-deferred-mismatch", "scope-plan-decision-form") for h in helper)
            dd = ("scope-deferred-unsettled", "scope-deferred-mismatch")
            assert {h for h in helper if h[0] in dd} == {g for g in got if g[0] in dd}, (helper, got)
            return got

    ok_scope = dscope_with(choice="include")
    unset = lambda got: [g[0] for g in got] == ["scope-deferred-unsettled"] and "Q1" in got[0][2]  # noqa: E731
    _srow("deferred-unsettled",
          unset(drun(dplan(), dscope_with()))
          and unset(drun(dplan(), dscope_with(revision=2)))
          and unset(drun(dplan(row=""), ok_scope))
          and drun(dplan(), ok_scope) == []
          and deferred_settlement_findings(Path("/nonexistent-dir-for-lint")) == [])
    mm = lambda got: [g[0] for g in got] == ["scope-deferred-mismatch"]  # noqa: E731
    row = "| Q1 | include | include -> R2 | by: auto-decide | " + BASIS + " |"
    _srow("deferred-mismatch",
          mm(drun(dplan(row=row.replace("| include |", "| exclude |", 1)), ok_scope))
          and mm(drun(dplan(row=row.replace(BASIS, "a different basis text entirely")), ok_scope))
          and drun(dplan(row=row.replace(BASIS, BASIS.upper())), ok_scope) == []
          and mm(drun(dplan(row=row.replace("include -> R2", "exclude")), ok_scope))
          and mm(drun(dplan(row=row.replace("by: auto-decide", "by: plan")), ok_scope))
          and mm(drun(dplan(row=row.replace("R2", "R9")), ok_scope))
          and mm(drun(dplan(r2="| R2 | nothing cites the component | WP2 | b.py | V01 |"), ok_scope))
          and mm(drun(dplan(srow="| C2 | include -> R1 |"), ok_scope))
          and ids(drun(dplan(row="| Q1 | exclude | exclude | by: auto-decide | " + BASIS + " |"),
                       dscope_with(choice="exclude", outcome="exclude"))) == ["scope-not-done-planned"]
          and drun(dplan(row="| Q1 | exclude | exclude | by: auto-decide | " + BASIS + " |", r2="| R2 | other work | WP2 | b.py | V01 |"),
                   dscope_with(choice="exclude", outcome="exclude")) == [])
    cc.REPO_ROOT = cc_saved
    shutil.rmtree(cc_root, ignore_errors=True)
    print("SUITE scope_json OK")


def test_da_invariant() -> None:
    import tempfile
    rule_ok("da-invariant-test")
    rule_ok("da-invariant-missing")
    cases = [_base_case("P1"), _base_case("G1"), _base_case("D1"), _base_case("N1"), _base_case("GC1"), _base_case("GS1")]
    for c in (cases[0], cases[2]):
        c["machine"] = "local"
    for c in (cases[1], cases[4], cases[5]):
        c["machine"] = "gpu"
    cases[3].pop("machine", None)
    cases[2]["run"] = {"cmd": "python scenarios/check.py"}
    # HOOK-CHANGE-TRIAGE 2026-12-13 HG-004 verdict: ADDED (a `machine: gpu` sycl `cargo test` is a product test, §2a D4)
    cases[4]["run"] = {"cmd": "cd laiath && cargo test -p laiath-core --release --features sycl --test t -- --nocapture"}
    cases[5]["run"] = {"cmd": "cargo test -p x && python scenarios/drive.py"}
    hdr = "| # | decision | lands | confirm | consumer |\n|---|---|---|---|---|\n"

    def run(da: str | None, tt: str = "FE") -> list:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            if da is not None:
                (d / "design-alignment.md").write_text(hdr + da, encoding="utf-8")
            e, w = lint_testset({"task_type": [tt], "cases": cases}, task_dir=d)
            return [it for it in e + w if it[0].startswith("da-invariant")]

    _row("product-case", run("| DA-1 | [invariant] hard pin | x | P1 | check |\n") == [])
    r = run("| DA-1 | [invariant] hard pin | x | D1 | check |\n")
    _row("scenarios-case", [g[0] for g in r] == ["da-invariant-test"])
    _row("gpu-case", [g[0] for g in run("| DA-1 | [invariant] hard pin | x | G1 | check |\n")] == ["da-invariant-test"])
    # HOOK-CHANGE-TRIAGE 2026-12-13 HG-004 verdict: ADDED (gpu cargo test accepted; gpu + scenarios/ still refused)
    _row("gpu-cargo-test", run("| DA-1 | [invariant] hard pin | x | GC1 | check |\n") == [])
    _row("gpu-scenarios", [g[0] for g in run("| DA-1 | [invariant] hard pin | x | GS1 | check |\n")] == ["da-invariant-test"])
    _row("unknown-id", [g[0] for g in run("| DA-1 | [invariant] hard pin | x | V99 | check |\n")] == ["da-invariant-test"])
    _row("multi-cite", run("| DA-1 | [invariant] hard pin | x | D1, P1 | check |\n") == [])
    _row("no-machine-field", [g[0] for g in run("| DA-1 | [invariant] hard pin | x | N1 | check |\n")] == ["da-invariant-test"])
    z = run("| DA-1 | plain | x | P1 | check |\n")
    _row("zero-tags-warning", [g[0] for g in z] == ["da-invariant-missing"])
    _row("maint", run("| DA-1 | plain | x | P1 | check |\n", tt="MAINT") == [])
    _row("no-da", run(None) == [])
    print("da-invariant ... ok")


def test_driver_key_lint() -> None:
    """plan §H item 7: `drivers-missing-file` and `driver-helper-uncovered`."""
    rule_ok("drivers-missing-file")
    rule_ok("driver-helper-uncovered")
    U, M = "driver-helper-uncovered", "drivers-missing-file"
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        sc = d / "scenarios"
        sc.mkdir()
        (sc / "drv.py").write_text("import helper\n", encoding="utf-8")
        (sc / "helper.py").write_text("x = 1\n", encoding="utf-8")
        (sc / "drv.sh").write_text("echo hi\n", encoding="utf-8")

        def lint(**kw):
            c = _base_case("K1", machine="local", new=False, run={"cmd": "python scenarios/drv.py"}, **kw)
            return lint_testset({"cases": [c]}, task_dir=d)

        e, w = lint(drivers=["drv.py"])
        _row("driver-helper-uncovered-error-with-drivers", len(_find(e, U)) == 1 and not _find(w, U))
        print("ROW driver-helper-uncovered ok")
        e, w = lint(drivers=["drv.py", "helper.py"])
        _row("declared-helper-clean", not _find(e, U) and not _find(w, U))
        e, w = lint()
        _row("auto-mode-closure-clean", not _find(e, U) and not _find(w, U))
        # auto mode: a ref one level past the 3-level closure is a warning, not an error
        (sc / "drv.py").write_text("import a\n", encoding="utf-8")
        for n, nxt in (("a", "b"), ("b", "c"), ("c", "d"), ("d", None)):
            (sc / f"{n}.py").write_text(f"import {nxt}\n" if nxt else "x = 1\n", encoding="utf-8")
        e, w = lint()
        _row("auto-mode-uncovered-warning", len(_find(w, U)) == 1 and not _find(e, U))
        e, w = lint(drivers=["drv.py", "nope.py"])
        _row("drivers-missing-file-error", len(_find(e, M)) == 1 and not _find(e, U))
        print("ROW drivers-missing-file ok")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        sc = d / "scenarios"
        sc.mkdir()
        (sc / "run_case.sh").write_text(
            'case "$1" in\n  foo)\n    python a.py\n    ;;\n  bar)\n    python b.py\n    ;;\nesac\n', encoding="utf-8")
        (sc / "a.py").write_text("x = 1\n", encoding="utf-8")
        (sc / "b.py").write_text("x = 1\n", encoding="utf-8")

        def lint_arm(arg: str):
            c = _base_case("K2", machine="local", new=False, drivers=["a.py"],
                           run={"cmd": f"bash scenarios/run_case.sh {arg}"})
            return lint_testset({"cases": [c]}, task_dir=d)

        e, w = lint_arm("foo")
        _row("arm-narrowed-lint-clean", not _find(e, U) and not _find(w, U))
        e, w = lint_arm("bar")
        hits = _find(e, U)
        _row("arm-narrowed-lint-other-arm-error", len(hits) == 1 and "b.py" in hits[0][2])
    print("driver-key-lint ... ok")


def test_driver_carry_lint() -> None:
    """harness-carry-design 2.1: `driver-carry-shape` on the opt-in `driver_carry: {paths, proof}` field."""
    rule_ok("driver-carry-shape")
    R = "driver-carry-shape"
    deps = ["workloads/modelenable/me_x.py", "workloads/modelenable/prompts.json", "laiath/crates/a.py"]

    def lint(dc, **kw):
        c = _base_case("DC1", machine="local", new=False, deps=deps, driver_carry=dc, **kw)
        return lint_testset({"cases": [c]})[0]

    ok = {"paths": ["workloads/modelenable/me_x.py"], "proof": "python -m pytest x -q"}
    _row("driver-carry-valid", not _find(lint(ok), R))
    _row("driver-carry-absent", not _find(lint_testset({"cases": [_base_case("DC2", machine="local", new=False)]})[0], R))
    _row("driver-carry-path-not-in-deps", len(_find(lint({**ok, "paths": ["workloads/modelenable/other.py"]}), R)) == 1)
    _row("driver-carry-non-py", len(_find(lint({**ok, "paths": ["workloads/modelenable/prompts.json"]}), R)) == 1)
    _row("driver-carry-laiath-path", len(_find(lint({**ok, "paths": ["laiath/crates/a.py"]}), R)) == 1)
    _row("driver-carry-empty-proof", len(_find(lint({**ok, "proof": "  "}), R)) == 1)
    _row("driver-carry-not-a-mapping", len(_find(lint("proof"), R)) == 1)
    print("driver-carry-lint ... ok")


def test_driver_paths() -> None:
    """R3 (plan D21-D25, D50, D51): `drivers-missing-file` on `run.cmd` repo paths and replay `--output` fixtures."""
    from validation_lint import PY_PORTABLE, _cmd_rel_path
    M = "drivers-missing-file"
    rule_ok(M)

    def row(name: str, cond: bool) -> None:
        if not cond:
            print(f"FAIL: driver-paths {name}", file=sys.stderr)
            sys.exit(1)
        print(f"driver-paths {name} ok")

    def paths(d: Path, cmd: str, which: int = 0) -> list[str]:
        """Messages of the new run.cmd path / replay --output findings (which: 0 = errors, 1 = warnings)."""
        c = _base_case("D1", machine="local", new=False, run={"cmd": cmd})
        res = lint_testset({"cases": [c]}, task_dir=d)[which]
        return [m for r, _cid, m in res if r == M and (m.startswith("run.cmd path") or m.startswith("replay --output"))]

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "task.json").write_text(json.dumps({"createdTs": "2026-10-30T00:00:00Z"}), encoding="utf-8")
        (d / "scenarios").mkdir()
        (d / "scenarios" / "ok.py").write_text("x = 1\n", encoding="utf-8")
        (d / "fixtures").mkdir()
        (d / "fixtures" / "V1.log").write_text("x\n", encoding="utf-8")
        real = ".laiath/scripts/validation_status.py"

        got = paths(d, "python scenarios/missing.py")
        row("missing-literal", len(got) == 1 and "scenarios/missing.py" in got[0] and got[0].startswith("run.cmd path"))
        row("existing-clean", not paths(d, f"python scenarios/ok.py && python {real}"))
        row("name-expand",
            not paths(d, "NAME=scenarios; python $NAME/ok.py")
            and len(paths(d, "NAME=scenarios; python $NAME/gone.py")) == 1)
        got = paths(d, "for n in ok gone; do python scenarios/$n.py; done")
        row("for-expand", len(got) == 1 and "scenarios/gone.py" in got[0])
        row("unexpanded-skipped", not paths(d, "python $X/gone.py scenarios/$Y/gone2.py ${Z}/gone3.py"))
        row("quoted-code-skipped",
            not paths(d, "python -c \"open('scenarios/gone.py')\"; python scenarios/ok.py")
            and not paths(d, "python - <<'EOF'\nopen('scenarios/gone.py')\nEOF\npython scenarios/ok.py"))
        row("output-positions",
            not paths(d, "python scenarios/ok.py > out/x.log; python scenarios/ok.py 2>&1 | tee out/t.log; "
                         "python scenarios/ok.py -o out/o.json --report-dir out/rd/r.json; mkdir -p out/m/a.d")
            and len(paths(d, "cat out/in.log > out/x.log")) == 1)
        row("runs-excluded",
            not paths(d, "python scenarios/ok.py .laiath/tasks/anything/runs/x.log runs/y.log target/release/z.bin"))
        got = paths(d, "python3 .laiath/scripts/validation_status.py replay T V1 --output .laiath/tasks/zz/fixtures/V2.log")
        row("replay-output-missing",
            len(got) == 1 and got[0].startswith("replay --output") and "V2.log" in got[0]
            and not paths(d, "python3 .laiath/scripts/validation_status.py replay T V1 --output .laiath/tasks/zz/fixtures/V1.log")
            and not paths(d, "python3 scenarios/ok.py --output out/x.json"))
        row("tasks-prefix",
            not paths(d, "python .laiath/tasks/other-name/scenarios/ok.py")
            and len(paths(d, "python .laiath/tasks/other-name/scenarios/gone.py")) == 1)
        row("windows-paths",
            len(paths(d, "python scenarios\\gone.py")) == 1 and not paths(d, "python scenarios\\ok.py")
            and not paths(d, "python C:\\x\\y.py C:/x/y.py")
            and _cmd_rel_path("scenarios\\a.py") == "scenarios/a.py" and _cmd_rel_path("a/b.py") == "a/b.py"
            and all(_cmd_rel_path(t) is None for t in ("/x/y.py", "C:\\x\\y.py", "C:/x/y.py", "$X/a.py", "a\\.py")))
        row("portable-interp",
            all(not paths(d, f"{i} {real} lint x && {i} scenarios/ok.py") for i in ("python", "python3", PY_PORTABLE))
            and len(paths(d, f"{PY_PORTABLE} scenarios/gone.py")) == 1)
        row("produced-in-cmd",
            not paths(d, "T=.laiath/tasks/zz; for c in V8 V9; do cp \"$f\" $T/fixtures/$c.server.log; "
                         "python3 .laiath/scripts/validation_status.py replay $T $c --output $T/fixtures/$c.server.log "
                         "|| exit 1; done")
            and not paths(d, "echo a > a/b.json; cat a/b.json; touch a/c.txt; cat a/c.txt; mv a/b.json a/d.json; cat a/d.json")
            # F4: every produced-then-read form, each read in the same cmd -> no finding
            and not paths(d, "echo a >> a/a.log; cat a/a.log")
            and not paths(d, "python scenarios/ok.py 2>&1 | tee a/b.log; cat a/b.log")
            and not paths(d, "python scenarios/ok.py -o a/c.json; cat a/c.json")
            and not paths(d, "python scenarios/ok.py --dump a/d.json; cat a/d.json")
            and len(paths(d, "cat a/a.log; cat a/b.log; cat a/c.json; cat a/d.json")) == 4
            and len(paths(d, "cp scenarios/gone.py x/y.py")) == 1
            and len(paths(d, "mkdir -p .laiath/tasks/zz/fixtures; python3 .laiath/scripts/validation_status.py replay T V1 "
                             "--output .laiath/tasks/zz/fixtures/V7.log")) == 1)
        row("cd-relative",
            not paths(d, "cd .laiath && python scripts/validation_status.py")
            and len(paths(d, "cd .laiath && python scripts/gone.py")) == 1
            and len(paths(d, "python scripts/validation_status.py")) == 1
            and len(paths(d, "bash -c 'python scenarios/gone.py'")) == 1
            and not paths(d, "bash -c \"cd .laiath && python scripts/validation_status.py\"")
            and not paths(d, "python -c \"open('scenarios/gone.py')\""))
        (d / "task.json").write_text(json.dumps({"createdTs": "2026-10-21T00:00:00Z"}), encoding="utf-8")
        row("old-task-warning",
            not paths(d, "python scenarios/missing.py") and len(paths(d, "python scenarios/missing.py", 1)) == 1)
    print("driver-paths ... ok")


def test_ledger_pipes() -> None:
    """`_ledger_rows`: a Requirement cell quoting scope `what` text with `||x||` or `\\|` keeps its text."""
    from validation_lint import _ledger_rows
    hdr = "## ledger\n| R | Requirement | WP | Files | Cases |\n|---|---|---|---|---|\n"
    one = lambda body: _ledger_rows(hdr + body)  # noqa: E731
    r = one("| R7 | C1: D2: s = (p)^2 * ||a(t) - v_j||^2 over w | KD1 | f | V10 |\n")
    _row("ledger-double-pipe", len(r) == 1 and r[0]["req"] == "C1: D2: s = (p)^2 * ||a(t) - v_j||^2 over w"
         and (r[0]["wp"], r[0]["files"], r[0]["cases"]) == ("KD1", "f", "V10"))
    r = one("| R3 | C2: D7: rank by true \\|\\|Delta({j})\\|\\|, report | WP-V1b | a.py | V04, V12 |\n")
    _row("ledger-escaped-pipe", len(r) == 1 and r[0]["req"] == "C2: D7: rank by true ||Delta({j})||, report"
         and r[0]["cases"] == "V04, V12")
    r = one("| R1 | plain | WP1 | a.py | V01 |\n")
    _row("ledger-plain", r == [{"id": "R1", "req": "plain", "wp": "WP1", "files": "a.py", "cases": "V01"}])
    r = _ledger_rows("## ledger\n| R7 | C1: D2: s = ||a|| | KD1 | f | V10 |\n")
    _row("ledger-no-header-repro", len(r) == 1 and r[0]["wp"] == "KD1" and r[0]["cases"] == "V10")
    print("ledger-pipes ... ok")


def test_tier_shape() -> None:
    import validation_status as vs
    from validation_lint import _ULT_SLUGS
    _row("ult_slugs_match_status", set(_ULT_SLUGS) == {k for k, v in vs._SLUG_BUCKETS.items() if v.startswith("ult/")})
    pc = lambda cid, pid, tier, **kw: _base_case(cid, tier=tier, provenance={"pid": pid}, **kw)  # noqa: E731
    def ts(tt, *cases, **kw):
        return {"schema": "validation-testset/v2", "task_type": tt, "cases": list(cases), **kw}
    def rules(t):
        e, _w = lint_testset(t)
        return sorted((x[0], x[1]) for x in e if x[0] in ("ult-in-tier", "smoke-not-e2e"))
    for slug in _ULT_SLUGS:
        for tier in ("smoke", "full"):
            _row(f"ult_{slug}_{tier}", rules(ts(["FE"], pc("U", slug, tier))) == [("ult-in-tier", "U")])
        _row(f"ult_new_prefix_{slug}", rules(ts(["PO"], pc("U", "new/" + slug, "smoke"))) == [("ult-in-tier", "U")])
    _row("smoke_not_e2e", rules(ts(["BF"], pc("S", "catalog/none", "smoke"))) == [("smoke-not-e2e", "S")])
    _row("smoke_not_e2e_no_pid", rules(ts(["ME"], _base_case("S", tier="smoke"))) == [("smoke-not-e2e", "S")])
    _row("full_non_e2e_ok", rules(ts(["FE"], pc("F", "catalog/none", "full"))) == [])
    _row("smoke_e2e_ok", rules(ts(["FE"], pc("S", "ci/gpu-smoke", "smoke"))) == [])
    _row("maint_unaffected", rules(ts(["MAINT"], pc("U", "ci/t1-unit", "smoke"), pc("S", "catalog/none", "smoke"))) == [])
    # R12a/R13: per-case smoke limit only (inclusive 5); no tier-total cap
    g = lambda cid, est: pc(cid, "ci/gpu-smoke", "smoke", est_min=est, machine="gpu", latency_reason="R12 per-case limit fixture")  # noqa: E731
    def b4(cases, **kw):
        e, w = lint_testset(ts(["MAINT"], *cases, **kw))
        return [x for x in w + e if x[0] == "B4"]
    _row("b4_smoke_5_ok_6_err", b4([g("A", 5)]) == [] and len(b4([g("A", 6)])) == 1)
    six = [g(f"S{i}", 5) for i in range(6)]
    e, w = lint_testset(ts(["MAINT"], *six, smoke={"budget_min": 3, "est_total_min": 99}, budget={"smoke_min": 3}))
    _row("no_tier_cap", not any(x[0] in ("B1", "B2", "G4") for x in e + w)
         and "B1" not in RULES and "B2" not in RULES)
    print("SUITE tier-shape OK")


def test_tiers() -> None:
    """tier-declared matrix and legacy-name reads (task harness-tiers-debug-resume, C-TIER)."""
    assert "tier-declared" in RULES, "tier-declared is not in validation_lint.RULES"
    print("RULE tier-declared ok")

    def declared(*cases) -> list[str]:
        t = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": list(cases)}
        e, w = lint_testset(t)
        return sorted(x[1] for x in e + w if x[0] == "tier-declared")

    def b4(*cases) -> int:
        t = {"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": list(cases)}
        e, w = lint_testset(t)
        return len([x for x in e + w if x[0] == "B4"])

    def row(name: str, ok: bool) -> None:
        assert ok, f"lint-tiers {name} FAILED"
        print(f"lint-tiers {name} ok")

    row("unknown-value", declared(_base_case("A", tier="tier3")) == ["A"])
    row("tier1-heavy", declared(_base_case("A", tier="tier1", est_min=20)) == ["A"])
    row("tier2-light", declared(_base_case("A", tier="tier2", est_min=3)) == ["A"])
    row("tier2-est19-light", declared(_base_case("A", tier="tier2", est_min=19)) == ["A"])
    row("tier2-heavy-ok", declared(_base_case("A", tier="tier2", est_min=20)) == [])
    row("tier0-heavy-ok", declared(_base_case("A", tier="tier0", est_min=20)) == []
        and b4(_base_case("A", tier="tier0", est_min=20)) == 1)
    row("legacy-silent", declared(_base_case("A", tier="smoke"), _base_case("B", tier="full", est_min=20),
                                  _base_case("C", tier="full"), _base_case("D", tier="tier1", est_min=2),
                                  {k: v for k, v in _base_case("E").items() if k != "tier"}) == [])
    base = _base_case("W1", machine="local")
    as_tier = lambda t: {**base, "tier": t}  # noqa: E731
    classes = lambda b, a: [c for c, _d in weakening_findings(b, a)]  # noqa: E731
    row("demote-alias", "tier-demoted" not in classes(base, as_tier("tier0"))
        and "tier-demoted" in classes(as_tier("tier0"), as_tier("tier1")))
    print("SUITE tiers OK")


def test_covered_early_by() -> None:
    R = "covered-early-by"
    def full(cid, **kw):
        return _base_case(cid, tier="full", latency_reason="R12 covered-early-by fixture", **kw)
    def warn(cases, tt="FE", td=None):
        e, w = lint_testset({"schema": "validation-testset/v2", "task_type": [tt], "cases": cases}, task_dir=td)
        return _find(w, R), _find(e, R)
    smoke = _base_case("S1", provenance={"pid": "ci/gpu-smoke"}, machine="gpu")
    w, e = warn([smoke, full("H", est_min=19)])
    _row("covered_early_by_est19_none", w == [] and e == [])
    w, e = warn([smoke, full("H", est_min=20)])
    _row("covered_early_by_est20_warn", len(w) == 1 and e == [])
    w, e = warn([smoke, full("H", est_min=1, provenance={"pid": "suite/perf/x"})])
    _row("covered_early_by_perf_warn", len(w) == 1)
    w, e = warn([smoke, full("H", est_min=20, covered_early_by=["S1"])])
    _row("covered_early_by_listed_none", w == [])
    w, e = warn([smoke, full("H", est_min=20, covered_early_by=["NOPE"])])
    _row("covered_early_by_unknown_warn", len(w) == 1)
    w, e = warn([smoke, full("H", est_min=20, covered_early_by="S1")])
    _row("covered_early_by_not_list_warn", len(w) == 1)
    # a ULT token next to a tier0 token (a ULT-only list warns `ult-only`, rows below)
    w, e = warn([smoke, full("H", est_min=20, covered_early_by=["S1", "WPx/U9"])])
    _row("covered_early_by_no_taskdir_format_only", w == [])
    w, e = warn([smoke, full("H", est_min=20, covered_early_by=["WPx/U9"])])
    _row("covered_early_by_ult_only_warn", len(w) == 1 and "ult-only" in w[0][2])
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "wp").mkdir()
        (d / "wp" / "WPx.md").write_text("| U | req |\n|---|---|\n| U1 | x |\n", encoding="utf-8")
        w, e = warn([smoke, full("H", est_min=20, covered_early_by=["S1", "WPx/U9"])], td=d)
        _row("covered_early_by_missing_row_warn", len(w) == 1 and "U9" in w[0][2])
        w, e = warn([smoke, full("H", est_min=20, covered_early_by=["S1", "WPx/U1"])], td=d)
        _row("covered_early_by_row_ok", w == [])
        w, e = warn([smoke, full("H", est_min=20, covered_early_by=["S1", "WPy/U9"])], td=d)
        _row("covered_early_by_no_brief_format_only", w == [])
        w, e = warn([smoke, full("H", est_min=20, covered_early_by=["WPx/U1"])], td=d)
        _row("covered_early_by_ult_only_resolvable_row_warn", len(w) == 1 and "ult-only" in w[0][2])
    # own-driver / pre-run length of a tier0 token (plan.md K4)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "scenarios").mkdir()
        for name in ("heavy.sh", "other.sh"):
            (d / "scenarios" / name).write_text("echo run\n", encoding="utf-8")
        heavy = full("H", est_min=20, run={"cmd": "bash scenarios/heavy.sh"}, covered_early_by=["T1"])
        own = _base_case("T1", run={"cmd": "bash scenarios/heavy.sh --selftest"})
        w, e = warn([own, heavy], td=d)
        _row("covered_early_by_own_driver_ok", w == [])
        other = _base_case("T1", run={"cmd": "bash scenarios/other.sh"})
        w, e = warn([other, heavy], td=d)
        _row("covered_early_by_not_own_driver_warn", len(w) == 1 and "not-own-driver" in w[0][2])
        w, e = warn([other, heavy])
        _row("covered_early_by_not_own_driver_needs_taskdir", w == [])
        long_own = _base_case("T1", est_min=5, run={"cmd": "bash scenarios/heavy.sh --selftest"})
        w, e = warn([long_own, heavy], td=d)
        _row("covered_early_by_pre_run_too_long_warn", len(w) == 1 and "pre-run-too-long" in w[0][2])
        short_own = _base_case("T1", est_min=4.9, run={"cmd": "bash scenarios/heavy.sh --selftest"})
        w, e = warn([short_own, heavy], td=d)
        _row("covered_early_by_under_5_ok", w == [])
        bare = full("H", est_min=20, covered_early_by=["T1"])
        w, e = warn([other, bare], td=d)
        _row("covered_early_by_heavy_without_driver_ok", w == [])
    w, e = warn([smoke, full("H", est_min=20)], tt="MAINT")
    _row("covered_early_by_maint_none", w == [] and e == [])
    bad = {"id": "A", "tier": "full", "est_min": 20, "provenance": "oops", "cmd": "echo"}
    e, w = lint_testset({"schema": "validation-testset/v2", "task_type": ["FE"], "cases": [bad]})
    _row("covered_early_by_bad_provenance_no_raise", len(_find(w, R)) == 1)
    print("SUITE covered-early-by OK")


def test_machine_facts() -> None:
    """R8 `machine-facts` lint rule (plan.md M3): hand-written scope/machine-facts.json fixtures, no generator."""
    import json
    import tempfile

    rule_ok("machine-facts")
    summaries = {
        "device": "set ONEAPI_DEVICE_SELECTOR=level_zero:0; laiath-api --device/LAIATH_GPU 0 (source selector, raw selector level_zero:0)",
        "memory_check": "run python3 .laiath/scripts/gpu_free_mem.py via $LAIATH_GPU_EXEC before laiath-api starts",
        "memory_reading": "scope-time reading; varies at runtime; L0 device 0 loc=device free=100 size=200",
        "helpers": "no host helpers available (all: not installed)",
        "engine": "laiath/engines.toml default engine library libx.so",
    }

    extra_facts = {
        "gpu": "Intel Arc A380; UMA total 33.0 GiB shared system memory; L0 device 0",
        "gpu_memory": "GDDR6; 96-bit bus; 6 channels; peak 186.0 GB/s (Sysman maxBandwidth)",
        "host": "Ubuntu 26.04; kernel 7.0.0; 32 GiB RAM; 16 cores",
        "pages_limit": "ttm pages_limit 8388608 pages x 4096 B = 32.0 GiB (current, plain read)",
    }

    def mf(dev_index: int = 0, l0: int = 0, dev_status: str = "known", schema: str = "laiath.machine-facts/v1",
           extra: dict | None = None) -> dict:
        facts = {fid: {"status": "known", "summary": s, "source": "t", "reason": None, "value": {}}
                 for fid, s in {**summaries, **(extra or {})}.items()}
        if dev_status == "known":
            facts["device"]["value"] = {"selector": None, "index": dev_index, "l0_index": l0}
        else:
            facts["device"].update(status="unknown", value=None, reason="r", summary="unknown: r")
        return {"schema": schema, "task": "t", "facts": facts}

    def plan_rows(over: dict | None = None, skip: tuple = (), extra: dict | None = None) -> str:
        sm = {**summaries, **(extra or {})}
        sm.update(over or {})
        rows = [f"| {fid} | {s} | note |" for fid, s in sm.items() if fid not in skip]
        return "# Plan\n\n## Machine facts\n\n| fact | value | note |\n|---|---|---|\n" + "\n".join(rows) + "\n\n## Next\n\ntext\n"

    def run(facts, plan: str | None, cases: list | None = None, raw: str | None = None) -> list:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            if facts is not None or raw is not None:
                (d / "scope").mkdir()
                (d / "scope" / "machine-facts.json").write_text(raw if raw is not None else json.dumps(facts), encoding="utf-8")
            if plan is not None:
                (d / "plan.md").write_text(plan, encoding="utf-8")
            e, w = lint_testset({"task_type": ["MAINT"], "cases": cases if cases is not None else [_base_case("A")]}, task_dir=d)
            return _find(e + w, "machine-facts")

    def cmd_case(cid: str, cmd: str, **kw) -> dict:
        return _base_case(cid, run={"cmd": cmd}, **kw)

    good_plan = plan_rows()
    # absent file: silent, with or without plan.md
    _row("machine-facts:absent-silent", run(None, good_plan, [cmd_case("A", "ONEAPI_DEVICE_SELECTOR=level_zero:7 x")]) == []
         and run(None, None) == [])
    # unreadable / wrong schema: one finding each
    _row("machine-facts:bad-schema", len(run(mf(schema="other/v1"), good_plan)) == 1 and len(run(None, good_plan, raw="{not json")) == 1)
    # plan rows: missing section / row / summary mismatch; no plan.md -> no row check
    got = run(mf(), "# Plan\n\ntext\n")
    miss_row = run(mf(), plan_rows(skip=("helpers",)))
    miss_sum = run(mf(), plan_rows({"engine": "something else entirely"}))
    _row("machine-facts:plan-row-missing", len(got) == len(summaries) and len(miss_row) == 1 and "helpers" in miss_row[0][2]
         and len(miss_sum) == 1 and "engine" in miss_sum[0][2] and run(mf(), None) == [])
    # fixture summaries with `/` (generator replaced `|`) and markup in the plan cell stay clean (RT-6)
    marked = plan_rows({"device": "`" + summaries["device"].replace(" ", "  ") + "`"})
    _row("machine-facts:plan-rows-clean", run(mf(), good_plan) == [] and run(mf(), marked) == [])
    # RT-3: an older memory_reading in the plan is clean; a missing memory_reading row still fires
    older = plan_rows({"memory_reading": "scope-time reading; varies at runtime; L0 device 0 loc=device free=1 size=2"})
    no_mem = run(mf(), plan_rows(skip=("memory_reading",)))
    _row("machine-facts:regenerated-reading", run(mf(), older) == [] and len(no_mem) == 1 and "memory_reading" in no_mem[0][2])
    # H7: nine facts, plan rows for eight (no pages_limit) -> exactly one finding naming pages_limit
    nine = run(mf(extra=extra_facts), plan_rows(skip=("pages_limit",), extra=extra_facts))
    _row("machine-facts:new-fact-ids", len(nine) == 1 and "pages_limit" in nine[0][2]
         and run(mf(extra=extra_facts), plan_rows(extra=extra_facts)) == [])
    # H7: the parent five facts, five rows: clean; the exact match stays for the non-memory_reading parent facts
    chg = run(mf(), plan_rows({"engine": "laiath/engines.toml default engine library libother.so"}))
    _row("machine-facts:old-five-facts", run(mf(), good_plan) == [] and len(chg) == 1 and "engine" in chg[0][2])
    # RT-1: volatile readings (gpu UMA total, gpu_memory peak, pages_limit pages) may differ; host stays exact
    file_b = {**extra_facts,
              "gpu": "Intel Arc A380; UMA total 32.5 GiB shared system memory; L0 device 0",
              "gpu_memory": "GDDR6; 96-bit bus; 6 channels; peak 190.5 GB/s (Sysman maxBandwidth)",
              "pages_limit": "ttm pages_limit 7864320 pages x 4096 B = 30.0 GiB (current, plain read)"}
    plan_a = plan_rows(extra=extra_facts)
    host_b = {**file_b, "host": "Ubuntu 24.04; kernel 6.8.0; 64 GiB RAM; 32 cores"}
    vol = run(mf(extra=file_b), plan_a)
    host_chg = run(mf(extra=host_b), plan_a)
    _row("machine-facts:regenerated-volatile", vol == [] and len(host_chg) == 1 and "host" in host_chg[0][2])
    # device contradiction through selector (l0_index) in cmd and in the server block (env dict / argv pair)
    c_sel = cmd_case("SEL", "ONEAPI_DEVICE_SELECTOR=level_zero:1 python x.py")
    c_srv = _base_case("SRV", server={"profile": "none", "argv": [], "env": {"ONEAPI_DEVICE_SELECTOR": "level_zero:1"}})
    c_ok = cmd_case("OK", "ONEAPI_DEVICE_SELECTOR=level_zero:0 laiath-api --device 0")
    got = run(mf(), good_plan, [c_sel, c_srv, c_ok])
    split = run(mf(dev_index=0, l0=2), good_plan, [cmd_case("S2", "ONEAPI_DEVICE_SELECTOR=level_zero:2 laiath-api --device 0"),
                                                   cmd_case("S3", "ONEAPI_DEVICE_SELECTOR=level_zero:0 laiath-api --device 0")])
    _row("machine-facts:device-contradiction", sorted(g[1] for g in got) == ["SEL", "SRV"] and [g[1] for g in split] == ["S3"])
    # RT-4: --device / LAIATH_GPU against the known index (cmd text and serialized server argv/env)
    c_dev = cmd_case("DEV", "laiath-api --device 1")
    c_env = cmd_case("ENV", "LAIATH_GPU=1 laiath-api")
    c_zero = cmd_case("ZERO", "LAIATH_GPU=0 laiath-api --device 0")
    c_argv = _base_case("ARGV", server={"profile": "none", "argv": ["--device", "1"], "env": {"LAIATH_GPU": "0"}})
    got = run(mf(), good_plan, [c_dev, c_env, c_zero, c_argv])
    _row("machine-facts:device-flag-contradiction", sorted(g[1] for g in got) == ["ARGV", "DEV", "ENV"]
         and all(g[1] in g[2] or "known index 0" in g[2] for g in got))
    # RT-4: ZE_AFFINITY_MASK plain integer vs sub-device / list form
    got = run(mf(), good_plan, [cmd_case("M1", "ZE_AFFINITY_MASK=1 x"), cmd_case("M01", "ZE_AFFINITY_MASK=0.1 x"),
                                cmd_case("ML", "ZE_AFFINITY_MASK=0,1 x"), cmd_case("M0", "ZE_AFFINITY_MASK=0 x")])
    _row("machine-facts:affinity-mask-contradiction", [g[1] for g in got] == ["M1"])
    # no numeric index / look-alike names / unknown device never match
    quiet = [cmd_case("G1", "ONEAPI_DEVICE_SELECTOR=level_zero:gpu laiath-api"), cmd_case("G2", "LAIATH_GPU_EXEC=1 laiath-api"),
             cmd_case("G3", "ONEAPI_DEVICE_SELECTOR=level_zero:1,2 x"), cmd_case("G4", "export XLAIATH_GPU=1; y")]
    _row("machine-facts:selector-no-index", run(mf(), good_plan, quiet) == []
         and run(mf(dev_status="unknown"), plan_rows({"device": "unknown: r"}), [c_sel, c_dev]) == [])
    # host-helper on a known windows target is a finding; linux / unknown engine / no wrapper stay clean
    def mf_os(os_name: str | None, status: str = "known") -> dict:
        d = mf()
        d["facts"]["engine"].update(status=status, value={"target_os": os_name} if status == "known" else None)
        return d
    hh = [cmd_case("HH", "host-helper pages-limit 1 -- python x.py"), cmd_case("NH", "python x.py")]
    got = run(mf_os("windows"), good_plan, hh)
    _row("machine-facts:host-helper-windows", [g[1] for g in got] == ["HH"] and "windows" in got[0][2]
         and run(mf_os("linux"), good_plan, hh) == [] and run(mf_os(None, "unknown"), good_plan, hh) == [])
    # host-helper must lead the cmd (after optional exports), with or without the facts file
    lead = [cmd_case("L1", "export A=1; export B='x; y'; host-helper h 1 -- true"), cmd_case("L2", "host-helper h -- true")]
    mis = [cmd_case("N1", "cd x && host-helper h -- true"), cmd_case("N2", "set -o pipefail; host-helper h -- true"),
           cmd_case("N3", "host-helper h -- host-helper g -- true")]
    got = run(None, None, lead + mis)
    _row("machine-facts:host-helper-not-leading", [g[1] for g in got] == ["N1", "N2", "N3"] and "start" in got[0][2]
         and run(mf_os("linux"), good_plan, lead) == [])
    print("SUITE machine-facts OK")


# =============================================================================
# `cargo-per-test` suite -- R2 cargo-evidence-per-test (plan.md D17-D20, C-CUT, C-EXACT)
# =============================================================================
def test_cargo_per_test() -> None:
    import tempfile
    rule = "cargo-evidence-per-test"
    PT = {"pattern": r"t_a \.\.\. ok", "why": "w"}

    def res_n(n: int, why: str = "w") -> dict:
        return {"pattern": rf"test result: ok\. {n} passed; 0 failed", "why": why}

    def case(cmd: str, evs: list, **kw) -> dict:
        return _base_case("C1", run={"cmd": cmd}, machine="gpu", evidence_required=evs, **kw)

    def lint(c: dict, task_dir=None, root=None):
        e, w = lint_testset({"cases": [c]}, crates_root=root, task_dir=task_dir)
        return _find(e, rule), _find(w, rule)

    def row(name: str, cond: bool) -> None:
        if not cond:
            print(f"FAIL: cargo-per-test {name}", file=sys.stderr)
            sys.exit(1)
        print(f"cargo-per-test {name} ok")

    rule_ok(rule)
    base = "cargo test -p eng --features sycl -- t_a t_b --exact"
    serial = ["cargo test -p eng -- t_a --exact --test-threads=1",
              "RUST_TEST_THREADS=1 cargo test -p eng -- t_a --exact",
              "cargo test -p eng -- t_a --exact --nocapture"]
    row("serial-error", all(len(lint(case(cmd, [PT]))[0]) == 1 and not lint(case(cmd, [PT]))[1] for cmd in serial)
        and cargo_split_prone("cargo test -- --test-threads 1") and not cargo_split_prone("cargo test -- --test-threads 10"))
    par = "cargo test -p eng -- t_a --exact --test-threads 4"
    err, warn = lint(case(par, [PT]))
    row("parallel-warning", not err and len(warn) == 1)
    exact = case(base, [res_n(2)])
    two = case(base, [res_n(1), res_n(1)])
    row("single-pattern",
        cargo_exact_names("cargo test -p eng -- t_a t_b --exact --test-threads 4") == ["t_a", "t_b"]
        and cargo_exact_names("cargo test -p eng t_a -- --exact") == []
        and cargo_exact_names("cargo test -p eng -- t_a") == []
        and cargo_exact_names("cargo test -p eng -- t_a --exact --skip t_z 2>&1 | tail -3") == ["t_a"]
        and lint(exact) == ([], []) and len(lint(two)[0]) == 1)
    row("per-test-old-case", lint(case(serial[0], [PT], new=False)) == ([], []))
    mism = lint(case(base, [res_n(3)]))[0]
    row("mismatch-counts", len(mism) == 1 and "names 2" in mism[0][2] and "gives 3" in mism[0][2])
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        _make_tree(root)
        res = lint_testset({"cases": [case("cargo test -p eng -- t_decl --exact", [res_n(1)])]}, crates_root=root)
        row("exact-names-gate-check", any(r == "cargo-evidence-feature-gated" and "t_decl" in m for r, _c, m in res[0]))
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for ts, want_err in (("2026-10-21T00:00:00Z", False), ("2026-10-30T00:00:00Z", True)):
            (d / "task.json").write_text(json.dumps({"createdTs": ts}), encoding="utf-8")
            err, warn = lint(case(serial[0], [PT]), task_dir=d)
            row("new-task-error" if want_err else "old-task-warning",
                (len(err) == 1 and not warn) if want_err else (not err and len(warn) == 1))
    print("SUITE cargo-per-test OK")


def test_perf_session_base_lint() -> None:
    from validation_lint import PERF_RUNNER_TOKEN
    rule = "perf-session-base-runner"

    def case(cmd: str, pool: str) -> dict:
        c = _base_case("P1", run={"cmd": cmd})
        c["provenance"] = {"pool": pool, "pid": "suite/perf/x", "anchors": []}
        return c

    def n(c: dict, task_dir) -> int:
        return len(_find(lint_testset({"cases": [c]}, task_dir=task_dir)[0], rule, "P1"))

    def row(name: str, cond: bool) -> None:
        if not cond:
            print(f"FAIL: perf-session-base-lint {name}", file=sys.stderr)
            sys.exit(1)
        print(f"perf-session-base-lint {name} ok")

    rule_ok(rule)
    sweep = case("bash scenarios/x.sh", "perf-sweep")
    tok = case(f"python3 {PERF_RUNNER_TOKEN} --key K", "new")
    roof = case("echo PERF_RATIO roofline.r1=1.0", "new")
    with tempfile.TemporaryDirectory() as td:
        perf, qual, nometa = Path(td) / "perf", Path(td) / "qual", Path(td) / "nometa"
        for d, meta in ((perf, {"session": "perf"}), (qual, {"session": "quality"}), (nometa, None)):
            (d / "scenarios").mkdir(parents=True)
            if meta is not None:
                (d / "task.json").write_text(json.dumps({"meta": meta}), encoding="utf-8")
            (d / "scenarios" / "drv.sh").write_text(f"python3 {PERF_RUNNER_TOKEN}\n", encoding="utf-8")
        drv = case("bash scenarios/drv.sh", "new")
        row("perf-sweep-pool", n(sweep, perf) == 1)
        row("token-in-cmd", n(tok, perf) == 1)
        row("token-in-driver", n(drv, perf) == 1)
        row("roofline-clean", n(roof, perf) == 0)
        row("quality-clean", n(sweep, qual) == 0 and n(tok, qual) == 0 and n(drv, qual) == 0)
        row("no-meta-clean", n(sweep, nometa) == 0 and n(drv, nometa) == 0)
        row("no-task-dir", n(sweep, None) == 0 and n(tok, None) == 0)
    print("SUITE perf-session-base-lint OK")


def test_path_mode_lint() -> None:
    """WP3c: path-mode (path-handoff.json) lint: perf-session ownership, acceptance slot skip, path-prd.md tokens,
    `path-future-case`, `path-case-unowned`."""
    def row(name: str, cond: bool) -> None:
        if not cond:
            print(f"FAIL: path-mode-lint {name}", file=sys.stderr)
            sys.exit(1)
        print(f"path-mode-lint {name} ok")

    for r in ("path-future-case", "path-case-unowned"):
        rule_ok(r)

    def ent(stage, session, status="pending", skip=None):
        e = {"stage": stage, "session": session, "status": status}
        if skip:
            e["skip"] = {"reason": skip}
        return e

    def mk(td, entries, handoff=True, prd="prd text\n", path_prd="fe-path-ar\n"):
        d = Path(td)
        (d / "task.json").write_text(json.dumps({"meta": {}}), encoding="utf-8")
        (d / "prd.md").write_text(prd, encoding="utf-8")
        if path_prd is not None:
            (d / "path-prd.md").write_text(path_prd, encoding="utf-8")
        if handoff:
            (d / "path-handoff.json").write_text(json.dumps({"stages": entries}), encoding="utf-8")
        return d

    def qcase(cid="Q1", wp=("WP-S1q1",), **kw):
        c = _base_case(cid, wp=list(wp), **kw)
        c["provenance"] = {"pool": "bfcl", "pid": f"bfcl/{cid}", "anchors": []}
        return c

    def pcase(cid="P1", wp=("WP-S1p1",)):
        c = _base_case(cid, wp=list(wp))
        c["provenance"] = {"pool": "perf-sweep", "pid": "suite/perf/x", "anchors": []}
        return c

    def lint(cases, d):
        e, w = lint_testset({"task_type": ["FE"], "cases": cases}, task_dir=d)
        return e, w

    kept = [ent("S1", "quality"), ent("S1", "perf"), ent("S2", "quality"), ent("S2", "perf")]
    skipped = [ent("S1", "quality"), ent("S1", "perf", skip="not requested: x"), ent("S2", "quality"), ent("S2", "perf")]
    with tempfile.TemporaryDirectory() as td:
        d = mk(td, kept)
        e, w = lint([qcase()], d)
        row("quality-cursor-no-perf-case-clean", not _find(e, "acceptance-perf-quality-missing")
            and not _find(w, "acceptance-perf-quality-missing"))
    with tempfile.TemporaryDirectory() as td:
        d = mk(td, skipped)
        e, w = lint([qcase()], d)
        row("control-skipped-perf-still-required", bool(_find(e, "acceptance-perf-quality-missing")
                                                       or _find(w, "acceptance-perf-quality-missing")))
    with tempfile.TemporaryDirectory() as td:
        d = mk(td, kept)
        e, _w = lint([qcase(), pcase("P1", ("WP-S1p1",))], d)
        row("perf-owned-sweep-flagged", len(_find(e, "perf-session-base-runner", "P1")) == 1)
        e, _w = lint([qcase(), pcase("P2", ("WP-S1q1",))], d)
        row("quality-owned-sweep-clean", not _find(e, "perf-session-base-runner"))
    with tempfile.TemporaryDirectory() as td:
        d = mk(td, skipped)
        e, _w = lint([qcase(), pcase("P2", ("WP-S1q1",))], d)
        row("skipped-perf-stage-quality-owner-clean", not _find(e, "perf-session-base-runner"))
    # required_by through path-prd.md
    with tempfile.TemporaryDirectory() as td:
        d = mk(td, kept)
        c = qcase(required_by=["fe-path-ar"])
        e, w = lint([c], d)
        row("required-by-path-prd", not [f for f in e + w if f[0] == "case-without-required-by" and f[1] == "Q1"])
    with tempfile.TemporaryDirectory() as td:
        d = mk(td, kept, handoff=False)
        e, w = lint([qcase(required_by=["fe-path-ar"])], d)
        row("control-required-by-needs-path-mode",
            any(f[0] == "case-without-required-by" and f[1] == "Q1" for f in e + w))
    # ordering and ownership
    cursor_s2 = [ent("S1", "quality", "completed"), ent("S1", "perf", "completed"), ent("S2", "quality"),
                 ent("S2", "perf"), ent("S3", "quality"), ent("S3", "perf")]
    with tempfile.TemporaryDirectory() as td:
        d = mk(td, cursor_s2)
        e, _w = lint([qcase("Q1", ("WP-S1q1",)), qcase("Q2", ("WP-S2q1",)), qcase("Q3", ("WP-S3q1",))], d)
        row("future-case-flagged", [f[1] for f in _find(e, "path-future-case")] == ["Q3"])
        row("past-and-cursor-clean", not _find(e, "path-future-case", "Q1") and not _find(e, "path-future-case", "Q2"))
        e, _w = lint([qcase("Q4", ("FIX1",))], d)
        row("fix-only-unowned", len(_find(e, "path-case-unowned", "Q4")) == 1)
        e, _w = lint([qcase("Q5", ("FIX1", "WP-S2q1"))], d)
        row("fix-plus-session-clean", not _find(e, "path-case-unowned") and not _find(e, "path-future-case"))
        c = qcase("Q6")
        c.pop("wp")
        e, _w = lint([c], d)
        row("no-wp-unowned", len(_find(e, "path-case-unowned", "Q6")) == 1)
    with tempfile.TemporaryDirectory() as td:
        d = mk(td, cursor_s2, handoff=False)
        e, _w = lint([qcase("Q3", ("WP-S3q1",)), qcase("Q4", ("FIX1",))], d)
        row("control-non-path-silent", not _find(e, "path-future-case") and not _find(e, "path-case-unowned"))
    print("SUITE path-mode-lint OK")


def test_perf_runner_lint() -> None:
    from validation_lint import PERF_RUNNER_TOKEN, PY_PORTABLE
    rule = "perf-sweep-runner"
    RUNNER = f"{PERF_RUNNER_TOKEN} --profile p --test t.py::test_x --points 1k --key K"

    def case(cmd: str, pool: str = "perf-sweep", **kw) -> dict:
        c = _base_case("P1", run={"cmd": cmd}, **kw)
        c["provenance"] = {"pool": pool, "pid": "suite/perf/x", "anchors": []}
        return c

    def lint(c: dict, task_dir=None):
        e, w = lint_testset({"cases": [c]}, task_dir=task_dir)
        return e, w

    def row(name: str, cond: bool) -> None:
        if not cond:
            print(f"FAIL: perf-runner-lint {name}", file=sys.stderr)
            sys.exit(1)
        print(f"perf-runner-lint {name} ok")

    rule_ok(rule)
    row("py-portable-shape", PY_PORTABLE.startswith('"$(python3 -V') and PY_PORTABLE.endswith('echo python)"'))
    row("missing-runner-flagged",
        len(_find(lint(case("bash scenarios/perf_driver.sh"))[0], rule, "P1")) == 1
        and len(_find(lint(case("bash scenarios/perf_driver.sh", machine="gpu"))[0], rule, "P1")) == 1)
    row("runner-clean",
        all(not _find(lint(case(f"{i} {RUNNER}", machine="local"))[0], rule)
            and not _find(lint(case(f"{i} {RUNNER}", machine="local"))[1], rule)
            for i in ("python3", "python", "python.exe", PY_PORTABLE, "PYTHONUNBUFFERED=1 python3")))
    pc = case(f"{PY_PORTABLE} {RUNNER}", machine="gpu")
    pe = lint(pc)[0]
    row("portable-interp-no-bare-python",
        not _find(pe, "gpu-bare-python") and not _find(pe, rule)
        and len(_find(lint(case(f"python {RUNNER}", machine="gpu"))[0], "gpu-bare-python", "P1")) == 1)
    row("other-pools-untouched",
        all(not _find(lint(case("bash scenarios/x.sh", pool=p))[0] + lint(case("bash scenarios/x.sh", pool=p))[1], rule)
            for p in ("new", "ci", "nightly", "bfcl")))
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        for ts, want_err in (("2026-10-21T00:00:00Z", False), ("2026-10-30T00:00:00Z", True)):
            (d / "task.json").write_text(json.dumps({"createdTs": ts}), encoding="utf-8")
            e, w = lint(case("bash scenarios/perf_driver.sh"), task_dir=d)
            ne, nw = len(_find(e, rule)), len(_find(w, rule))
            row("new-task-error" if want_err else "old-task-warning",
                (ne == 1 and nw == 0) if want_err else (ne == 0 and nw == 1))
    print("SUITE perf-runner-lint OK")


def test_per_test_lint() -> None:
    """K4 `regression-per-test`: a new: true whole-package cmd without the shared per-test driver warns (DA-5)."""
    R = "regression-per-test"

    def hits(cmd: str, **kw) -> list:
        _e, w = lint_testset({"cases": [_base_case("P1", run={"cmd": cmd}, **kw)]})
        return _find(w, R, "P1")

    def row(name: str, cond: bool) -> None:
        if not cond:
            print(f"FAIL: per-test-lint {name}", file=sys.stderr)
            sys.exit(1)
        print(f"per-test-lint {name} ok")

    rule_ok(R)
    whole = ["python -m pytest -q skills/x/tests", "pytest", "python -m pytest -q -p no:cacheprovider",
             "python3 -m pytest tests/ -q 2>&1 | tail -3", "cd d && python -m pytest -q",
             "cargo test -p c", "cargo test -p c --features sycl --lib", "cargo test -p c -- --nocapture",
             "cargo test -p c -- --test-threads 4", "cargo +nightly test --workspace", "ctest", "ctest --output-on-failure"]
    row("whole-package-warns", all(len(hits(c)) == 1 for c in whole))
    named = ["python -m pytest -q -rA -p no:cacheprovider test_a.py", "python -m pytest a.py b.py", "pytest a.py::t",
             "pytest dir -k foo", "cargo test -p c t_a", "cargo test -p c -- t_a --exact",
             "cargo test -p c --features sycl -- --test-threads 1 t_a", "ctest -R foo", "ctest -Rfoo", "ctest --tests-regex foo",
             "pip install pytest", "python _test_x.py suite"]
    row("named-or-single-file-clean", all(not hits(c) for c in named))
    shared = ["PYTHONPATH=.laiath/scripts python -m per_test_run run --kind pytest -- python -m pytest -p no:cacheprovider skills/x/tests",
              "python .laiath/scripts/per_test_run.py run --kind cargo -- cargo test -p c",
              "python3 -m per_test_run run --kind ctest -- ctest"]
    row("shared-driver-forms-clean", all(not hits(c) for c in shared))
    row("old-case-clean", not hits("cargo test -p c", new=False))
    row("one-warning-per-case", len(hits("cargo test -p a && cargo test -p b")) == 1)
    row("local-and-gpu-both-warn", len(hits("cargo test -p c", machine="local")) == 1 and len(hits("cargo test -p c", machine="gpu")) == 1)
    print("SUITE per-test-lint OK")


def test_driver_kill_lint() -> None:
    """K4 `driver-kill-no-capture`: a task-dir scenarios/ driver with a wall-clock kill and no proc_snapshot call warns."""
    R = "driver-kill-no-capture"

    def row(name: str, cond: bool) -> None:
        if not cond:
            print(f"FAIL: driver-kill-lint {name}", file=sys.stderr)
            sys.exit(1)
        print(f"driver-kill-lint {name} ok")

    rule_ok(R)
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "scenarios").mkdir()

        def drv(name: str, body: str) -> str:
            (d / "scenarios" / name).write_text(body, encoding="utf-8")
            return f"bash scenarios/{name}" if name.endswith(".sh") else f"python scenarios/{name}"

        def hits(cmd: str, **kw) -> list:
            _e, w = lint_testset({"cases": [_base_case("K1", run={"cmd": cmd}, **kw)]}, task_dir=d)
            return _find(w, R)

        kills = {"a.sh": "timeout 60 ./run.sh\n", "b.sh": "echo go\nif x; then timeout -s KILL 30 ./run.sh; fi\n",
                 "c.py": "import subprocess\nsubprocess.run(['x'], timeout=30)\n", "d.py": "p = start()\np.kill()\n",
                 "e.sh": "kill -9 $PID\n", "f.sh": "taskkill /F /PID 1\n", "g.py": "k32.TerminateProcess(h, 1)\n"}
        row("each-kill-form-warns", all(len(hits(drv(n, b))) == 1 for n, b in kills.items()))
        row("message-names-driver", "a.sh" in hits(drv("a.sh", kills["a.sh"]))[0][2])
        row("capture-call-silences",
            not hits(drv("h.sh", "python3 proc_snapshot.py hang --out o\ntimeout 60 ./run.sh\n"))
            and not hits(drv("i.py", "# uses proc_snapshot\nproc.kill()\n")))
        clean = {"j.sh": "echo go\n", "k.py": "print('x')\n", "l.sh": "ssh -o ConnectTimeout=5 host true\n",
                 "m.sh": "# timeout 30 is not used\necho go\n", "n.py": "subprocess.run(['x'], timeout=None)\n",
                 "o.py": "urllib.request.urlopen(u, timeout=5)\n", "p.sh": "echo a timeout is documented here\n"}
        row("no-kill-clean", all(not hits(drv(n, b)) for n, b in clean.items()))
        row("old-case-clean", not hits(drv("a.sh", kills["a.sh"]), new=False))
        row("repo-file-not-a-driver", not hits("python .laiath/scripts/tests/_test_perf_vs_base.py"))
        drv("main.py", "import helper\nhelper.go()\n")
        drv("helper.py", "def go():\n    proc.kill()\n")
        found = hits("python scenarios/main.py")
        row("imported-helper-checked", len(found) == 1 and "helper.py" in found[0][2])
        cases = [_base_case(cid, run={"cmd": "bash scenarios/a.sh"}) for cid in ("K1", "K2")]
        _e, w = lint_testset({"cases": cases}, task_dir=d)
        row("once-per-driver-file", len(_find(w, R)) == 1)
        _e, w = lint_testset({"cases": [_base_case("K1", run={"cmd": "bash scenarios/a.sh"})]})
        row("no-taskdir-silent", not _find(w, R))
    print("SUITE driver-kill-lint OK")


def test_wp_id_unknown() -> None:
    """K13a `wp-id-unknown`: a case `wp:` id must name an existing, non-split `<task>/wp/<id>.md` brief."""
    R = "wp-id-unknown"

    def row(name: str, cond: bool) -> None:
        if not cond:
            print(f"FAIL: wp-id-unknown {name}", file=sys.stderr)
            sys.exit(1)
        print(f"wp-id-unknown {name} ok")

    rule_ok(R)

    def hits(wp, task_dir) -> list:
        e, w = lint_testset({"cases": [_base_case("W1", wp=wp)]}, task_dir=task_dir)
        return _find(e, R) + _find(w, R)

    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "wp").mkdir()
        for name, text in (("WP1", "brief\n"), ("WP2", "SPLIT -> WP2a, WP2b\n"), ("WP2a", "brief\n"), ("WP-V", "brief\n")):
            (d / "wp" / f"{name}.md").write_text(text, encoding="utf-8")
        a = hits(["WP9"], d)
        row("typo-id", len(a) == 1 and "WP9" in a[0][2] and "no brief" in a[0][2] and a[0][1] == "W1")
        b = hits("WP2", d)
        row("split-parent", len(b) == 1 and "WP2" in b[0][2] and "split parent" in b[0][2])
        row("existing-ids-clean", not hits(["WP1", "WP2a"], d) and not hits("WP-V", d))
        row("blank-and-nonstring-ignored", not hits(["", 3, None], d))
        row("one-finding-per-bad-id", len(hits(["WP9", "WP2", "WP1"], d)) == 2)
        row("no-taskdir-silent", not hits(["WP9"], None))
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        row("no-wp-dir-silent", not hits(["WP9"], d) and not hits("WP2", d))
    print("SUITE wp-id-unknown OK")


def test_pid_slug_unknown() -> None:
    """R1a `pid-slug-unknown`: a pid that classifies `unclassified` in validation_status is a lint error."""
    R = "pid-slug-unknown"

    def row(name: str, cond: bool) -> None:
        if not cond:
            print(f"FAIL: pid-slug-unknown {name}", file=sys.stderr)
            sys.exit(1)
        print(f"pid-slug-unknown {name} ok")

    rule_ok(R)

    def hits(pid) -> list:
        c = _base_case("P1")
        if pid is None:
            del c["provenance"]["pid"]
        else:
            c["provenance"]["pid"] = pid
        e, _w = lint_testset({"cases": [c]})
        return _find(e, R)

    for pid in ("new/harness/regression/x", "new/harness/integration/x", "catalog/none", None):
        row(f"flagged-{pid}", len(hits(pid)) == 1 and hits(pid)[0][1] == "P1")
    for pid in ("harness/unit/x", "new/ci/t1-unit/x", "bfcl/simple"):
        row(f"clean-{pid}", not hits(pid))
    msg = hits("catalog/none")[0][2]
    row("message-names-slugs", "ci/t1-unit" in msg and "harness/unit" in msg and "bfcl/<category>" in msg
        and "catalog/none'" in msg and "classifies as unclassified" in msg)
    import validation_status as vs
    from validation_lint import _CLASSIFIED_PID_SLUGS, _pid_slug_known
    row("slugs-match-status", set(_CLASSIFIED_PID_SLUGS) == {k for k, v in vs._SLUG_BUCKETS.items() if v != "unclassified"})
    row("no-drift-vs-classify-pid",
        all(_pid_slug_known(p) == (vs._classify_pid(p)[0] != "unclassified")
            for k in vs._SLUG_BUCKETS for p in (k, f"new/{k}/x", f"{k}/x", f"{k}x"))
        and all(_pid_slug_known(p) == (vs._classify_pid(p)[0] != "unclassified")
                for p in ("bfcl/simple", "new/bfcl/x", "bfcl", "random/pid", "")))
    row("nonstring-unknown", not _pid_slug_known(3) and not _pid_slug_known(None))
    print("SUITE pid-slug-unknown OK")


def test_quiet_flag_lint() -> None:
    """R1b `pytest-q-cancels-driver-v`: a per_test_run pytest call whose effective verbosity max(v,1)-q is < 1."""
    R = "pytest-q-cancels-driver-v"

    def row(name: str, cond: bool) -> None:
        if not cond:
            print(f"FAIL: quiet-flag-lint {name}", file=sys.stderr)
            sys.exit(1)
        print(f"quiet-flag-lint {name} ok")

    rule_ok(R)
    drv = "python .laiath/scripts/per_test_run.py run --kind pytest --"

    def hits(cmd: str) -> list:
        e, _w = lint_testset({"cases": [_base_case("Q1", run={"cmd": cmd})]})
        return _find(e, R)

    for name, cmd in (
        ("q", f"{drv} python -m pytest -q tests/a.py"),
        ("qq", f"{drv} python -m pytest -qq tests/a.py"),
        ("quiet", f"{drv} python -m pytest --quiet tests/a.py"),
        ("q-v", f"{drv} python -m pytest -q -v tests/a.py"),
        ("vq", f"{drv} python -m pytest -vq tests/a.py"),
        ("vv-qq", f"{drv} python -m pytest -vv -qq tests/a.py"),
        ("verbose-q", f"{drv} python -m pytest --verbose -q tests/a.py"),
        ("addopts-env", f"PYTEST_ADDOPTS=-q {drv} python -m pytest tests/a.py"),
        ("addopts-env-quoted", f"PYTEST_ADDOPTS='-q -x' {drv} python -m pytest tests/a.py"),
        ("o-addopts", f"{drv} python -m pytest -o addopts=-q tests/a.py"),
        ("module-form", "python -m per_test_run run --kind pytest -- pytest -q tests/a.py"),
        ("second-segment", f"echo hi && {drv} python -m pytest -q tests/a.py"),
        ("verbosity-eq-neg", f"{drv} python -m pytest --verbosity=-1 tests/a.py"),
        ("verbosity-space-neg", f"{drv} python -m pytest --verbosity -1 tests/a.py"),
        ("verbosity0-q", f"{drv} python -m pytest --verbosity=0 -q tests/a.py"),
    ):
        h = hits(cmd)
        row(f"flagged-{name}", len(h) == 1 and h[0][1] == "Q1" and "run.cmd" in h[0][2] and "drop -q" in h[0][2])
    row("message-verbosity", "verbosity 0" in hits(f"{drv} python -m pytest -q tests/a.py")[0][2]
        and "verbosity -1" in hits(f"{drv} python -m pytest -qq tests/a.py")[0][2])
    for name, cmd in (
        ("none", f"{drv} python -m pytest tests/a.py"),
        ("v", f"{drv} python -m pytest -v tests/a.py"),
        ("vv-q", f"{drv} python -m pytest -vv -q tests/a.py"),
        ("q-outside-driver", "python -m pytest -q tests/a.py"),
        ("q-after-pipe", f"{drv} python -m pytest tests/a.py | tail -q"),
        ("cargo-kind", "python .laiath/scripts/per_test_run.py run --kind cargo -- cargo test -q"),
        ("k-quiet", f"{drv} python -m pytest -k quiet tests/a.py"),
        ("k-quoted-q", f"{drv} python -m pytest -k \"not -q\" tests/a.py"),
        ("p-value", f"{drv} python -m pytest -p no:cacheprovider tests/a.py"),
        ("verbosity1", f"{drv} python -m pytest --verbosity=1 tests/a.py"),
        ("W-glued-q", f"{drv} python -m pytest -Wq tests/a.py"),
        ("r-glued-q", f"{drv} python -m pytest -rq tests/a.py"),
    ):
        row(f"clean-{name}", not hits(cmd))
    print("SUITE quiet-flag-lint OK")


def test_prep() -> None:
    """tier: prep lint rules (task harness-prep-stage, plan.md §6.4 C-LINT): no B4 cap, est/latency kept, prep-wp, prep-after."""
    for r in ("prep-wp", "prep-after"):
        rule_ok(r)

    def lint(*cases) -> tuple[list, list]:
        return lint_testset({"schema": "validation-testset/v2", "task_type": ["MAINT"], "cases": list(cases)})

    def prep(cid: str, **kw) -> dict:
        kw.setdefault("wp", ["WP1"])
        return _base_case(cid, tier="prep", **kw)

    LAT = "R22 measure-before-build baseline, one-shot prerequisite probe"
    e, w = lint(prep("P1", est_min=12, machine="gpu", latency_reason=LAT))
    _row("prep-no-b4", not _find(e + w, "B4") and not _find(e + w, "tier-declared") and not _find(e + w, "prep-wp")
         and not _find(e + w, "case-latency-unjustified"))
    e, w = lint(prep("P1", est_min=20, machine="gpu", latency_reason=LAT))
    _row("prep-heavy-tier-ok", not _find(e + w, "tier-declared") and not _find(e + w, "covered-early-by"))

    e, w = lint(prep("P1", est_min=0))
    e2, w2 = lint(prep("P1", est_min=12, machine="gpu"))
    _row("prep-est-kept", len(_find(e + w, "case-without-est", "P1")) == 1
         and len(_find(e2 + w2, "case-latency-unjustified", "P1")) == 1)

    nowp = {k: v for k, v in prep("P1").items() if k != "wp"}
    e, w = lint(nowp)
    e_empty, _w = lint(prep("P1", wp=[]))
    e_blank, _w = lint(prep("P1", wp=["  "]))
    e_ok, _w = lint(prep("P1", wp="WP1"))
    _row("prep-wp-required", len(_find(e, "prep-wp", "P1")) == 1 and len(_find(e_empty, "prep-wp")) == 1
         and len(_find(e_blank, "prep-wp")) == 1 and not _find(e_ok, "prep-wp"))

    e, w = lint(_base_case("T0", tier="tier0"), prep("P1", after=["T0"]))
    a_t0 = _find(e, "prep-after", "P1")
    e, w = lint(prep("P1", after=["T1"]), _base_case("T1", tier="tier1"), _base_case("T2", tier="tier2", est_min=20, machine="gpu",
                latency_reason=LAT))
    a_t1 = _find(e, "prep-after", "P1")
    e, w = lint(_base_case("T0", tier="tier0", after=["P1"]), prep("P1"), _base_case("T1", tier="tier1", after=["P1"]),
                _base_case("T2", tier="tier2", est_min=20, machine="gpu", latency_reason=LAT, after=["P1"]),
                prep("P2", after=["P1"]))
    _row("prep-after-direction", len(a_t0) == 1 and "T0" in a_t0[0][2] and len(a_t1) == 1
         and not _find(e, "prep-after") and not _find(e, "G3") and not _find(e, "G1") and not _find(e, "G2"))
    # transitive: prep -> prep -> tier0 is still refused on the first prep case
    e, w = lint(_base_case("T0", tier="tier0"), prep("P1", after=["P2"]), prep("P2", after=["T0"]))
    _row("prep-after-transitive", len(_find(e, "prep-after", "P1")) == 1 and len(_find(e, "prep-after", "P2")) == 1)
    print("SUITE prep OK")


def test_gate_record() -> None:
    """C-OBS: `gate_record_problems` form + skip observability, the case/brief callers in `lint_testset`."""
    import json

    for r in ("gate-record", "gate-fact-unknown", "skip-unobservable"):
        rule_ok(r)

    def row(name: str, cond: bool) -> None:
        expect(cond, f"gate-record: {name}")

    good = {"at": ".laiath/scripts/validation_lint.py:1", "needs": "a capability", "fact": "host.cpu_flags", "skip": "SKIP reason="}
    nocap = "cargo test -p x --nocapture -- t"

    def rules(gate, cmd=None) -> list[str]:
        return [r for r, _m in gate_record_problems(gate, cmd)]

    row("gate-record", rules(good, nocap) == []
        and rules({**good, "at": "no/such/file.rs:3"}) == ["gate-record"]
        and rules({**good, "at": "validation_lint.py"}) == ["gate-record"]
        and rules({**good, "needs": ""}) == ["gate-record"]
        and rules({**good, "fact": "nope"}) == ["gate-record"]
        and rules({**good, "skip": "("}) == ["gate-record"]
        and rules({**good, "fact": "none"}) == [] and rules({**good, "fact": "RA-12"}) == []
        and rules("x") == ["gate-record"])

    def run_lint(cases, facts=None, briefs=None):
        import tempfile as _tf
        with _tf.TemporaryDirectory() as td:
            d = Path(td)
            if facts is not None:
                (d / "scope").mkdir()
                (d / "scope" / "machine-facts.json").write_text(json.dumps(facts), encoding="utf-8")
            for name, txt in (briefs or {}).items():
                (d / "wp").mkdir(exist_ok=True)
                (d / "wp" / name).write_text(txt, encoding="utf-8")
            e, w = lint_testset({"task_type": ["MAINT"], "cases": cases}, task_dir=d)
            return e + w

    unknown = {"schema": "laiath.machine-facts/v1", "task": "t",
               "facts": {"host": {"status": "unknown", "summary": "unknown: r", "source": "t", "reason": "r", "value": None}}}
    gc = _base_case("G", gate=good)
    got = run_lint([gc], unknown)
    row("gate-fact-unknown", len(_find(got, "gate-fact-unknown", "G")) == 1
        and _find(run_lint([{**gc, "ra": ["RA-1"]}], unknown), "gate-fact-unknown") == []
        and _find(run_lint([gc]), "gate-fact-unknown") == [])

    row("sskip-captured", rules(good, "cargo test -p x -- t") == ["skip-unobservable"]
        and rules(good, "cargo test -p x -- t | grep -E ' ok$'") == ["skip-unobservable", "skip-unobservable"]
        and rules(good, "pytest x | grep passed") == ["skip-unobservable"]
        and len(_find(lint_testset({"task_type": ["MAINT"], "cases": [_base_case("C", gate=good, run={"cmd": "cargo test -p x"})]})[0],
                      "skip-unobservable", "C")) == 1)
    row("sskip-observable", rules(good, nocap) == []
        and rules(good, "cargo test -p x -- --show-output") == []
        and rules(good, "pytest x 2>&1 | grep -E 'SKIP|passed'") == []
        and rules({**good, "skip": "NEED_FLAG"}, "make t | grep NEED_FLAG") == []
        and rules({k: v for k, v in good.items() if k != "skip"}, "cargo test -p x") == [])

    brief = ("# WPg\n\n## ULT\n\n| U | requirement | design | est_min | command |\n|---|---|---|---|---|\n"
             "| U1 | R1 | gate: at=no/such/file.rs:3 fact=host skip=/SKIP x/ ; pass | 1 | `cargo test -p x` |\n"
             "| U2 | R1 | gate: at=.laiath/scripts/validation_lint.py:1 fact=none skip=/SKIP x/ | 1 | `cargo test -p x --nocapture` |\n"
             "| U3 | R1 | plain design, no gate | 1 | `cargo test -p x` |\n\n## Other\n\n"
             "| U9 | R1 | gate: at=bad fact=bad | 1 | `x` |\n")
    got = run_lint([_base_case("A")], briefs={"WPg.md": brief})
    row("ult-cell-gate", len(_find(got, "gate-record", "WPg:U1")) == 1 and len(_find(got, "skip-unobservable", "WPg:U1")) == 1
        and [it for it in got if it[1] in ("WPg:U2", "WPg:U3", "WPg:U9")] == [])
    print("SUITE gate-record OK")


def _wrow(tag: str, name: str, cond: bool) -> None:
    if not cond:
        print(f"FAIL: {tag} {name}", file=sys.stderr)
        sys.exit(1)
    print(f"{tag} {name} ok")


def test_expect_key_unknown() -> None:
    R = "expect-key-unknown"
    rule_ok(R)

    def hits(exp: object) -> list:
        c = _base_case("E1", evidence_required=[{"pattern": "x", "expect": exp}])
        e, _w = lint_testset({"cases": [c]})
        return _find(e, R, "E1")

    _wrow(R, "clean-value-tol", not hits({"value": 3, "tol_pct": 5}))
    _wrow(R, "clean-value-float", not hits({"value": 2.5}))
    h = hits({"value": 3, "min": 1})
    _wrow(R, "unknown-key-named", len(h) == 1 and "min" in h[0][2])
    _wrow(R, "no-value", len(hits({"tol_pct": 5})) == 1)
    _wrow(R, "bool-value", len(hits({"value": True})) == 1)
    _wrow(R, "str-value", len(hits({"value": "3"})) == 1)
    print("SUITE expect-key-unknown OK")


def test_server_argv_no_echo() -> None:
    R = "server-argv-no-echo"
    rule_ok(R)
    with tempfile.TemporaryDirectory() as td:
        task = Path(td)
        scen = task / "scenarios"
        scen.mkdir()
        (scen / "echo.py").write_text("print('SERVER_ARGV', 1)\n", encoding="utf-8")
        (scen / "noecho.py").write_text("print('hello')\n", encoding="utf-8")

        def hits(script: str, argv: list) -> list:
            c = _base_case("A1", run={"cmd": f"python scenarios/{script}"},
                           server={"profile": "none", "argv": argv, "env": {}, "formula": dict(_BASE_FORMULA)})
            e, _w = lint_testset({"cases": [c]}, task_dir=task)
            return _find(e, R, "A1")

        _wrow(R, "echo-clean", not hits("echo.py", ["--port", "1"]))
        _wrow(R, "no-echo-fires", len(hits("noecho.py", ["--port", "1"])) == 1)
        _wrow(R, "empty-argv-clean", not hits("noecho.py", []))
        c = _base_case("A1", run={"cmd": "python scenarios/missing.py"},
                       server={"profile": "none", "argv": ["--port", "1"], "env": {}, "formula": dict(_BASE_FORMULA)})
        e, _w = lint_testset({"cases": [c]}, task_dir=task)
        _wrow(R, "unresolvable-no-finding", not _find(e, R, "A1"))
    test_server_argv_sys_path_parent()
    print("SUITE server-argv-no-echo OK")


def test_server_argv_sys_path_parent() -> None:
    """HG-007: a driver in `<dir>/vision/` that imports a module of `<dir>` through `sys.path.insert(0, <parent>)`."""
    import laiath_tmp
    from validation_lint import _sys_path_dirs
    R = "server-argv-no-echo"
    hdr = "import sys\nfrom pathlib import Path\n"
    via_names = hdr + "HERE = Path(__file__).resolve().parent\nME = HERE.parent\nsys.path.insert(0, str(ME))\nimport me_client\n"
    in_func = hdr + "def main():\n    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))\n    import me_client\n"
    with tempfile.TemporaryDirectory(dir=laiath_tmp.run_root()) as td:
        task = Path(td)
        (task / "scenarios").mkdir()
        pkg = task / "pkg"
        (pkg / "vision").mkdir(parents=True)
        (pkg / "me_client.py").write_text("from server_echo import echo_server_argv\n", encoding="utf-8")
        (pkg / "quiet_client.py").write_text("print('hello')\n", encoding="utf-8")

        def hits(name: str, body: str) -> list:
            (pkg / "vision" / name).write_text(body, encoding="utf-8")
            c = _base_case("A1", run={"cmd": f"python pkg/vision/{name}"},
                           server={"profile": "none", "argv": ["--port", "1"], "env": {}, "formula": dict(_BASE_FORMULA)})
            e, _w = lint_testset({"cases": [c]}, task_dir=task)
            return _find(e, R, "A1")

        _wrow(R, "sys-path-parent-via-names-clean", not hits("a.py", via_names))
        _wrow(R, "sys-path-parent-in-function-clean", not hits("b.py", in_func))
        # other rules (covered-early-by's own-driver check) keep the old reach: sys_path is opt-in
        drv = "python pkg/vision/a.py"
        _wrow(R, "sys-path-opt-in-only",
              any("echo_server_argv" in t for t in _driver_texts(drv, task, imports=True, sys_path=True))
              and not any("echo_server_argv" in t for t in _driver_texts(drv, task, imports=True)))
        _wrow(R, "sys-path-parent-no-echo-fires", len(hits("c.py", via_names.replace("me_client", "quiet_client"))) == 1)
        _wrow(R, "parent-without-sys-path-fires", len(hits("d.py", "import me_client\n")) == 1)
        _wrow(R, "cwd-relative-insert-not-followed",
              len(hits("e.py", "import sys\nsys.path.insert(0, '..')\nimport me_client\n")) == 1)
        _wrow(R, "rebound-name-not-followed",
              len(hits("f.py", hdr + "ME = Path(__file__).parent.parent\nME = Path('x')\n"
                              "sys.path.append(str(ME))\nimport me_client\n")) == 1)
        (pkg / "vision" / "sib_echo.py").write_text("print('SERVER_ARGV', 1)\n", encoding="utf-8")
        _wrow(R, "same-dir-import-clean", not hits("g.py", "import sib_echo\n"))
        src = (pkg / "vision" / "x.py").resolve()
        forms = {"parents-index": "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))",
                 "os-path": "import os\nsys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))",
                 "div-literal": "sys.path.insert(0, str(Path(__file__).parent.parent / 'vision'))"}
        want = {"parents-index": pkg.resolve(), "os-path": pkg.resolve(), "div-literal": (pkg / "vision").resolve()}
        for k, line in forms.items():
            _wrow(R, f"sys-path-form-{k}", _sys_path_dirs(hdr + line + "\n", src) == [want[k]])
        _wrow(R, "sys-path-missing-dir-skipped",
              _sys_path_dirs(hdr + "sys.path.insert(0, str(Path(__file__).parent / 'nope'))\n", src) == [])
        _wrow(R, "sys-path-syntax-error-skipped", _sys_path_dirs("def (\n", src) == [])


def test_abs_driver_path() -> None:
    from validation_lint import _driver_texts
    R = "server-argv-no-echo"
    repo = Path(__file__).resolve().parents[3]
    abs_drv = (repo / ".laiath" / "scripts" / "regress_parity.py").as_posix()

    def hits(cmd: str, task: Path) -> list:
        c = _base_case("A1", run={"cmd": cmd},
                       server={"profile": "none", "argv": ["--port", "1"], "env": {}, "formula": dict(_BASE_FORMULA)})
        e, _w = lint_testset({"cases": [c]}, task_dir=task)
        return _find(e, R, "A1")

    with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as out_td:
        task = Path(td)
        (task / "scenarios").mkdir()
        _wrow("abs-driver-path", "repo-abs-clean", not hits(f'python "{abs_drv}" --gguf x', task))
        outside = Path(out_td) / "echo_outside.py"
        outside.write_text("print('SERVER_ARGV', 1)\n", encoding="utf-8")
        cmd_out = f'python "{outside.as_posix()}"'
        _wrow("abs-driver-path", "outside-not-read", len(_driver_texts(cmd_out, task)) == 1)
        _wrow("abs-driver-path", "outside-finding-stays", len(hits(cmd_out, task)) == 1)
        inside = task / "drv.py"
        inside.write_text("import sib_mod\n", encoding="utf-8")
        (task / "sib_mod.py").write_text("print('SERVER_ARGV', 2)\n", encoding="utf-8")
        texts = _driver_texts(f'python "{inside.as_posix()}"', task, imports=True)
        _wrow("abs-driver-path", "sibling-import-followed", any("SERVER_ARGV" in t for t in texts))
        _wrow("abs-driver-path", "sibling-needs-imports-flag",
              not any("SERVER_ARGV" in t for t in _driver_texts(f'python "{inside.as_posix()}"', task)))
    print("SUITE abs-driver-path OK")


def test_gpu_cargo_evidence() -> None:
    import validation_status as vs
    from validation_lint import _GPU_POSITIVE_EVIDENCE_HINT_RE as lint_re
    R = "gpu-cargo-no-positive-evidence"
    rule_ok(R)
    _wrow(R, "regex-equals-validation_status", lint_re == vs._GPU_POSITIVE_EVIDENCE_HINT_RE)

    def hits(cmd: str, machine: str, pats: list) -> list:
        c = _base_case("G1", machine=machine, run={"cmd": cmd},
                       evidence_required=[{"pattern": p} for p in pats])
        e, _w = lint_testset({"cases": [c]})
        return _find(e, R, "G1")

    _wrow(R, "no-evidence-fires", len(hits("cargo test -p x", "gpu", [])) == 1)
    _wrow(R, "unrelated-evidence-fires", len(hits("cargo test -p x", "gpu", ["foo"])) == 1)
    _wrow(R, "test-result-ok-clean", not hits("cargo test -p x", "gpu", ["test result: ok"]))
    _wrow(R, "dots-ok-clean", not hits("cargo test -p x", "gpu", [r"t \.\.\. ok"]))
    _wrow(R, "local-clean", not hits("cargo test -p x", "local", []))
    _wrow(R, "non-cargo-clean", not hits("echo hi", "gpu", []))
    print("SUITE gpu-cargo-evidence OK")


def test_flag_equals_split() -> None:
    from validation_lint import REPEATABLE_FLAGS, _argv_map
    sep = chr(31)
    _wrow("flag-equals", "repeatable-set", REPEATABLE_FLAGS == frozenset({"--model-root"}))
    fm, dups = _argv_map(["--port=8080", "--host", "h"])
    _wrow("flag-equals", "split", fm == {"--port": "8080", "--host": "h"} and not dups)
    fm, dups = _argv_map(["--port=1", "--port", "2"])
    _wrow("flag-equals", "mixed-dup", dups == ["--port"] and fm["--port"] == "2")
    fm, dups = _argv_map(["--model-root", "a", "--model-root=b"])
    _wrow("flag-equals", "repeatable-joined", fm["--model-root"] == "a" + sep + "b" and not dups)
    fm, dups = _argv_map(["--model-root=a", "--model-root=b", "--model-root", "c"])
    _wrow("flag-equals", "repeatable-three", fm["--model-root"] == sep.join("abc") and not dups)
    fm, dups = _argv_map(["--x", "--y"])
    _wrow("flag-equals", "bool-unchanged", fm == {"--x": None, "--y": None} and not dups)
    print("SUITE flag-equals-split OK")


def main() -> None:
    suites = [a for a in sys.argv[1:] if not a.startswith("-")] or ["expect-key-unknown", "server-argv-no-echo", "abs-driver-path", "gpu-cargo-evidence", "flag-equals-split","wp-id-unknown","ledger-pipes", "lint", "legacy", "newtest6", "newtest7", "weakening", "bin-feature", "deps-shape", "perf-in-smoke", "replay-case", "driver-selftest", "budget", "required-by", "test-cost", "passes", "gguf-analysis", "scope_json", "da-invariant", "driver-key-lint", "driver-carry-lint", "driver-paths", "tier-shape", "tiers", "covered-early-by", "machine-facts", "cargo-per-test", "perf-runner-lint", "perf-session-base-lint", "path-mode-lint", "per-test-lint", "driver-kill-lint", "prep", "gate-record", "pid-slug-unknown", "quiet-flag-lint", "lite"]
    if "expect-key-unknown" in suites:
        test_expect_key_unknown()
    if "server-argv-no-echo" in suites:
        test_server_argv_no_echo()
    if "gpu-cargo-evidence" in suites:
        test_gpu_cargo_evidence()
    if "flag-equals-split" in suites:
        test_flag_equals_split()
    if "pid-slug-unknown" in suites:
        test_pid_slug_unknown()
    if "quiet-flag-lint" in suites:
        test_quiet_flag_lint()
    if "prep" in suites:
        test_prep()
    if "gate-record" in suites:
        test_gate_record()
    if "wp-id-unknown" in suites:
        test_wp_id_unknown()
    if "per-test-lint" in suites:
        test_per_test_lint()
    if "driver-kill-lint" in suites:
        test_driver_kill_lint()
    if "covered-early-by" in suites:
        test_covered_early_by()
    if "lint" in suites:
        test_lint()
    if "legacy" in suites:
        test_legacy()
    if "newtest6" in suites:
        test_newtest6()
    if "newtest7" in suites:
        test_newtest7()
    if "weakening" in suites:
        test_weakening()
    if "bin-feature" in suites:
        test_bin_feature()
    if "deps-shape" in suites:
        test_deps_shape()
    if "perf-in-smoke" in suites:
        test_perf_in_smoke()
    if "replay-case" in suites:
        test_replay_case()
    if "driver-selftest" in suites:
        test_driver_selftest()
    if "budget" in suites:
        test_budget()
    if "lite" in suites:
        test_lite()
    if "required-by" in suites:
        test_required_by()
    if "test-cost" in suites:
        test_test_cost()
    if "passes" in suites:
        test_passes()
    if "gguf-analysis" in suites:
        test_gguf_analysis()
    if "scope_json" in suites:
        test_scope_json()
    if "da-invariant" in suites:
        test_da_invariant()
    if "driver-key-lint" in suites:
        test_driver_key_lint()
    if "driver-carry-lint" in suites:
        test_driver_carry_lint()
    if "driver-paths" in suites:
        test_driver_paths()
    if "ledger-pipes" in suites:
        test_ledger_pipes()
    if "tier-shape" in suites:
        test_tier_shape()
    if "tiers" in suites:
        test_tiers()
    if "machine-facts" in suites:
        test_machine_facts()
    if "cargo-per-test" in suites:
        test_cargo_per_test()
    if "perf-runner-lint" in suites:
        test_perf_runner_lint()
    if "perf-session-base-lint" in suites:
        test_perf_session_base_lint()
    if "path-mode-lint" in suites:
        test_path_mode_lint()
    print("ALL SUITES OK: " + " ".join(suites))


if __name__ == "__main__":
    main()
