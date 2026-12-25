# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""collect.py and validation_status.py keep one pid slug taxonomy (drift guard)."""
import importlib.util
import pathlib

_HERE = pathlib.Path(__file__).resolve()
_ROOT = next(p for p in _HERE.parents if (p / ".laiath" / "scripts" / "validation_status.py").exists())


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(path.parent))
    return mod


vs = _load("_vs_parity", _ROOT / ".laiath" / "scripts" / "validation_status.py")
collect = _load("_collect_parity", _HERE.parents[1] / "scripts" / "collect.py")

PIDS = ["nightly/perf/a", "suite/perf/a", "ci/gpu-smoke/x", "bfcl/simple/1", "new/nightly/wl11/z"]


def test_slug_buckets_equal():
    assert collect._SLUG_BUCKETS == vs._SLUG_BUCKETS
    assert collect._SLUG_BUCKETS, "empty bucket table would make the parity vacuous"


def test_classify_pid_equal():
    for pid in PIDS:
        assert collect._classify_pid(pid) == vs._classify_pid(pid), pid


def test_positive_control():
    mutated = dict(collect._SLUG_BUCKETS)
    mutated["__x__"] = "bench"
    assert mutated != vs._SLUG_BUCKETS
