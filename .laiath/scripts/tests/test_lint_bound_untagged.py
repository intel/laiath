# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""R5 lint `bound-untagged`: a bound epic run item needs a full case with an `acs:` tag naming an existing AC."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import validation_lint as vl  # noqa: E402

ITEM = "quality-me-2c"
NEW_TS = "2026-11-27T00:00:00Z"
OLD_TS = "2026-11-01T00:00:00Z"


def _run(created: str, cases: list, prd: str = "AC1 the 2c MCQ passes\n", item_ids=None, bound=True):
    with tempfile.TemporaryDirectory() as d:
        td = Path(d)
        em = {"run": [ITEM], "tiers": [], "defer": []}
        if bound:
            em["bound"] = [ITEM]
        (td / "task.json").write_text(json.dumps({"createdTs": created, "meta": {"epic_tests": em}}), encoding="utf-8")
        (td / "prd.md").write_text(prd, encoding="utf-8")
        by_id = {c["id"]: c for c in cases}
        testset = {"epic_items": {ITEM: item_ids or [c["id"] for c in cases]}}
        errors: list = []
        warnings: list = []
        vl._epic_findings(testset, cases, by_id, td, errors, warnings)
        return ([r for r, _c, _m in errors], [r for r, _c, _m in warnings],
                [m for r, _c, m in errors + warnings if r == "bound-untagged"])


def test_untagged_bound_error_new_task():
    errs, warns, _ = _run(NEW_TS, [{"id": "C1"}])
    assert "bound-untagged" in errs and "bound-untagged" not in warns


def test_untagged_bound_warning_old_task():
    errs, warns, _ = _run(OLD_TS, [{"id": "C1"}])
    assert "bound-untagged" in warns and "bound-untagged" not in errs


def test_tagged_bound_clean():
    errs, warns, _ = _run(NEW_TS, [{"id": "C1", "acs": ["AC1"]}])
    assert "bound-untagged" not in errs + warns


def test_light_only_tag_not_enough():
    errs, _w, _ = _run(NEW_TS, [{"id": "C1", "rung": "canary", "acs": ["AC1"]}, {"id": "C2"}])
    assert "bound-untagged" in errs


def test_non_bound_item_not_checked():
    errs, warns, _ = _run(NEW_TS, [{"id": "C1"}], bound=False)
    assert "bound-untagged" not in errs + warns


def test_unknown_ac_id_flagged():
    errs, _w, msgs = _run(NEW_TS, [{"id": "C1", "acs": ["AC9"]}])
    assert "bound-untagged" in errs
    assert any("unknown AC id AC9" in m for m in msgs)
