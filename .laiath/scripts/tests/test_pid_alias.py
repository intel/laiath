# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Read-only pid alias: legacy `nightly/` pids map to `suite/` (frozen fixture j60_keys keeps classifying)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import validation_lint as vl  # noqa: E402
import validation_status as vs  # noqa: E402


@pytest.mark.parametrize("pid,want", [
    ("nightly/perf/x", "suite/perf/x"),
    ("new/nightly/t3-e2e/y", "new/suite/t3-e2e/y"),
    ("suite/replay", "suite/replay"),
    ("ci/t1-unit", "ci/t1-unit"),
    ("bfcl/simple", "bfcl/simple"),
    ("", ""),
])
def test_canon_pid(pid, want):
    assert vl.canon_pid(pid) == want


@pytest.mark.parametrize("pid,want", [
    ("nightly/perf", True), ("suite/perf/a", True), ("new/nightly/perf/b", True),
    ("suite/perfx", False), ("ci/t1-unit", False),
])
def test_perf_pid(pid, want):
    assert vl.perf_pid(pid) is want
    assert vs._perf_pid(pid) is want


def test_classify_old_and_new_agree():
    old = vs._classify_pid("nightly/wl11/a")
    new = vs._classify_pid("suite/wl11/a")
    assert old == new
    assert new[1] == "suite/wl11"
