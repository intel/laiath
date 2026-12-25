# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V11: me_tierb exit_code accepts exactly the expected no-reference 400 rejections."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import me_tierb  # noqa: E402


@pytest.mark.parametrize("rejected,expect,want", [
    ({87: 400}, {87}, 0),
    ({}, {87}, 1),            # served with no reference
    ({87: 500}, {87}, 1),
    ({87: 400, 3: 400}, {87}, 1),
    ({87: 400, 3: 500}, {87}, 1),
    ({87: None}, {87}, 1),
    ({}, set(), 0),
    ({3: 400}, set(), 1),
])
def test_exit_code(rejected, expect, want):
    assert me_tierb.exit_code(100, 100 - len(rejected), rejected, expect) == want


def test_expect_reject_requires_no_reference_prefix(tmp_path):
    f = tmp_path / "d.json"
    f.write_text(json.dumps({"divergences": [
        {"request_index": 5, "reason": "other: x"},
        {"request_index": 87, "reason": "no-reference: template raises"}]}), encoding="utf-8")
    assert me_tierb.load_expect_reject(str(f)) == {87}
    f.write_text(json.dumps({"divergences": [{"request_index": 5, "reason": "other: x"}]}), encoding="utf-8")
    assert me_tierb.load_expect_reject(str(f)) == set()
    assert me_tierb.load_expect_reject(None) == set()
