# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Remote capture probes (machine sample, sample/reap, capture bundle) never ship the working tree (t91, HG-007 class).

The machine writer samples every box through the task's exec wrappers; those env blocks carry no LAIATH_GPU_NO_SHIP,
so each sample shipped the tree first, waited on the box ship lock past its 30 s cap (box shown `sample-unavailable`)
and removed the box's `.synced_commit`. Every probe call must run with LAIATH_GPU_NO_SHIP=1, and must not leave it set
in this process's own environment.
"""
import os
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCRIPTS))

import validation_status as vs  # noqa: E402


def _cap(tmp_path):
    repo = SCRIPTS.parents[1]
    return vs._RemoteCapture(repo, tmp_path, 0, "", "python remote_test.py --box u@h --workdir /w --", "", Path(os.devnull))


def test_machine_sample_runs_without_ship(tmp_path, monkeypatch):
    seen = []

    def fake(w, arg, cwd, *, input_bytes=None, timeout=None, track=True, env=None):
        seen.append(None if env is None else env.get("LAIATH_GPU_NO_SHIP"))
        return 0, 'MACHINE-SAMPLE {"t": 1}\n'

    monkeypatch.delenv("LAIATH_GPU_NO_SHIP", raising=False)
    monkeypatch.setattr(vs, "_run_gpu_exec", fake)
    out = _cap(tmp_path).machine_sample(30.0)
    assert out and out.startswith("MACHINE-SAMPLE")
    assert seen == ["1"]
    assert "LAIATH_GPU_NO_SHIP" not in os.environ


def test_exec_py_probe_runs_without_ship(tmp_path, monkeypatch):
    seen = []

    def fake(w, arg, cwd, *, input_bytes=None, timeout=None, track=True, env=None):
        seen.append(None if env is None else env.get("LAIATH_GPU_NO_SHIP"))
        return 0, ""

    monkeypatch.delenv("LAIATH_GPU_NO_SHIP", raising=False)
    monkeypatch.setattr(vs, "_run_gpu_exec", fake)
    _cap(tmp_path)._exec_py("reap", 5.0)
    assert seen == ["1"]
    assert "LAIATH_GPU_NO_SHIP" not in os.environ
