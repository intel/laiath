# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""L01: harness-monitor fixture builder."""
import importlib.util
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
NOW = 1_800_000_000.0
LAIATH_HRA = HERE.parents[1] / 'harness-run-analysis' / 'scripts'

spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)


def _snapshot(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(Path(root).rglob('*')) if p.is_file()}


def _hra():
    for d in (LAIATH_HRA,):
        if (d / 'hra_lib.py').exists():
            sys.path.insert(0, str(d))
            try:
                import hra_lib
                return hra_lib
            finally:
                sys.path.pop(0)
    pytest.skip('hra_lib not available (S-592 hra_lib missing)')


@pytest.mark.parametrize('scenario', ['debugging', 'finished'])
def test_build_and_load(tmp_path, scenario):
    paths = mf.build(tmp_path, scenario, NOW)
    assert Path(paths['main']).exists() and Path(paths['events']).exists()
    td = Path(paths['task_dir'])
    for n in ('task.json', 'validation-testset.yaml', 'validation-status.json', 'validation-runs.jsonl',
              'validation-pending.jsonl', 'validation-status.verify.json', 'debug-graph.json',
              'check-findings.md'):
        assert (td / n).exists(), n
    assert (td / '.validation-running.json').exists() == (scenario == 'debugging')
    assert (Path(paths['artifacts']) / 'resolve_meta.json').exists() == (scenario == 'finished')
    hra = _hra()
    lay = dict(main_jsonl=paths['main'], subagent_dir=Path(paths['main']).parent / mf.SID / 'subagents',
               events=paths['events'])
    run = hra.load_run(lay)
    assert len([a for a in run.agents if a != 'MAIN']) >= 12
    assert sum(r.cost for r in run.reqs) > 0


def test_deterministic(tmp_path):
    a, b = tmp_path / 'a', tmp_path / 'b'
    mf.build(a, 'debugging', NOW)
    mf.build(b, 'debugging', NOW)
    assert _snapshot(a) == _snapshot(b)
