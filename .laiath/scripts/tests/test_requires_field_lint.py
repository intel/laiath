# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""validation_lint: the optional case `requires:` field is accepted when well formed, rejected otherwise."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import validation_lint as vl  # noqa: E402


def _case(**kw):
    c = {"id": "V1", "title": "t", "provenance": {"pool": "new", "pid": "harness/unit/V1", "anchors": []},
         "new": True, "prompt_source": "n/a", "tier": "tier0", "est_min": 1, "run": {"cmd": "echo ok"}, "pass": "exit 0"}
    c.update(kw)
    return c


def _req(cases):
    return [m for r, _c, m in vl._requires_findings(cases)]


def test_valid_requires_is_accepted():
    assert _req([_case(requires={"gpu_visible_bytes": 5774737 * 4096, "free_mem_mb": 2048})]) == []
    assert _req([_case()]) == []
    assert "requires-shape" in vl.RULES


def test_bad_requires_is_reported():  # positive control: each mutation fails
    for bad in ({"gpu_visible_bytes": "big"}, {"free_mem_mb": 0}, {"nope": 1}, {}, [1], {"free_mem_mb": True}):
        assert _req([_case(requires=bad)]), bad


def test_lint_testset_reports_requires_shape():
    res = vl.lint_testset({"cases": [_case(requires={"nope": 1})]})
    assert [m for r, _c, m in res[0] + res[1] if r == "requires-shape"]
