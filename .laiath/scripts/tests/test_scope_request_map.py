# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V02 / WP2: scope.json `request_map` checks (`scope_validate.request_map_findings`).

Plain pytest, no network, no subprocess. Each mutation row has the valid map as its positive control:
the valid map yields no finding, each mutation yields exactly the named rule.
"""
import copy
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SCRIPTS_DIR = HERE.parent
sys.path.insert(0, str(SCRIPTS_DIR))

import scope_validate as sv  # noqa: E402

R17 = HERE / "fixtures" / "scope" / "r17"

SRC = ["Load the model and run decode.", "Add a prefix cache for repeated prompts.",
       "Out: perf tuning is not requested."]
REASON = "the request does not ask for this"


def _scope() -> dict:
    # S2 holds only api capabilities whose graph perf_session is `skipped`: its perf session is skipped.
    return {
        "capabilities": [],
        "roadmap": [
            {"id": "S1", "title": "AR", "depends_on": [], "exit_criteria": ["x"], "capabilities": ["ar_decode"]},
            {"id": "S2", "title": "api", "depends_on": ["S1"], "exit_criteria": ["y"],
             "capabilities": ["thinking", "tool_calling"]},
            {"id": "S3", "title": "radix", "depends_on": ["S1"], "exit_criteria": ["z"],
             "capabilities": ["radix_cache"]},
        ],
    }


def _entry(stage, session, requested, quote="", reason="") -> dict:
    return {"stage": stage, "session": session, "requested": requested, "quote": quote, "reason": reason}


def _valid_map() -> list:
    return [
        _entry("S1", "quality", True, quote="LOAD the model   and run decode."),  # normalised match
        _entry("S1", "perf", False, reason=REASON),
        _entry("S2", "quality", False, reason=REASON),
        _entry("S3", "quality", True, quote="a prefix cache for repeated prompts"),
        _entry("S3", "perf", False, reason=REASON),
    ]


def _rules(rm, src=SRC) -> set:
    sc = _scope()
    sc["request_map"] = rm
    return {r for r, _ in sv.request_map_findings(sc, src)}


def _drop_last(rm):
    rm.pop()
    return rm


def _all_unrequested(rm):
    for e in rm:
        e.update(requested=False, quote="", reason=REASON)
    return rm


MUTATIONS = [
    ("not-a-list", lambda rm: "S1/quality", {"scope-request-map-form"}),
    ("entry-not-object", lambda rm: rm + ["S1"], {"scope-request-map-form"}),
    ("unknown-stage", lambda rm: rm + [_entry("S9", "quality", False, reason=REASON)], {"scope-request-map-form"}),
    ("skipped-perf-entry", lambda rm: rm + [_entry("S2", "perf", False, reason=REASON)], {"scope-request-map-form"}),
    ("duplicate", lambda rm: rm + [copy.deepcopy(rm[0])], {"scope-request-map-form"}),
    ("missing-session", _drop_last, {"scope-request-map-form"}),
    ("requested-not-boolean", lambda rm: [dict(rm[0], requested="yes")] + rm[1:], {"scope-request-map-form"}),
    ("quote-not-verbatim", lambda rm: [dict(rm[0], quote="Load the model and run a benchmark.")] + rm[1:],
     {"scope-request-map-quote"}),
    ("quote-empty", lambda rm: [dict(rm[0], quote="")] + rm[1:], {"scope-request-map-quote"}),
    ("unrequested-short-reason", lambda rm: rm[:1] + [dict(rm[1], reason="no")] + rm[2:],
     {"scope-request-map-quote"}),
    ("none-requested", _all_unrequested, {"scope-request-map-empty"}),
]


def test_request_map_form_quote_empty() -> None:
    assert _rules(_valid_map()) == set(), "positive control: a valid map has no finding"
    for name, mut, want in MUTATIONS:
        got = _rules(mut(_valid_map()))
        assert got == want, f"{name}: want {want}, got {got}"


def test_request_map_skipped_perf_not_required() -> None:
    # the valid map has no S2/perf entry and no `missing` finding: only live sessions need an entry
    sc = _scope()
    sc["request_map"] = _valid_map()
    assert not [m for r, m in sv.request_map_findings(sc, SRC) if "S2/perf" in m]


def test_request_map_missing_names_the_session() -> None:
    sc = _scope()
    sc["request_map"] = _drop_last(_valid_map())
    msgs = [m for r, m in sv.request_map_findings(sc, SRC) if r == "scope-request-map-form"]
    assert any("S3/perf" in m for m in msgs), msgs


def _task(tmp: Path, sc: dict) -> Path:
    prd = (R17 / "prd.md").read_text(encoding="utf-8")
    sc = dict(sc, prd_sha256=hashlib.sha256(prd.encode("utf-8")).hexdigest())
    t = tmp / "task"
    (t / "scope").mkdir(parents=True)
    (t / "prd.md").write_bytes(prd.encode("utf-8"))
    (t / "scope" / "scope.json").write_text(json.dumps(sc), encoding="utf-8")
    return t


def _fixture_scope() -> dict:
    sc = json.loads((R17 / "scope.json").read_text(encoding="utf-8"))
    sc.update(_scope())
    return sc


def test_request_map_absent_ok() -> None:
    with tempfile.TemporaryDirectory() as d:
        sc = _fixture_scope()
        assert "request_map" not in sc
        got = [r for r, _ in sv.validate(_task(Path(d), sc)) if r.startswith("scope-request-map-")]
        assert got == [], got
    # positive control: the same scope with a bad map is reached by `validate` and reports it
    with tempfile.TemporaryDirectory() as d:
        sc = _fixture_scope()
        sc["request_map"] = "bad"
        got = {r for r, _ in sv.validate(_task(Path(d), sc)) if r.startswith("scope-request-map-")}
        assert got == {"scope-request-map-form"}, got


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
