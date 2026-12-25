# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Headless combined-session flow on a simulated build-87 run (V10, requirements R9 and R10).

`s22` builds the order of build 87: a GGUF analysis agent, a scope agent, then the epic is created and merged through the
real `epic.py` functions, then a plan L1 agent. After `epic.cmd_merge` the `.current-task` file names the parent, so the
monitor keeps the GGUF analysis and the scope acts: both flow nodes are `done` and no `scope-missing-at-plan` row opens.
The control binds the S1-quality child instead (what the bind did before the merge change): the child was created after
those two acts and holds no scope.json, so the same three symptoms appear. Both tests judge the same `_symptoms` predicate,
so the clean run is only clean because the predicate is able to fire (positive control = the second test).

Each scenario runs one `server.py --once` (`timeout=120`); nothing else is spawned.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402
import mergeflow_fixtures as mfx  # noqa: E402


def _symptoms(s):
    """The build-87 symptoms of one snapshot: the flow nodes gguf / scope not `done`, a `scope-missing-at-plan` row."""
    nodes = {n['id']: n.get('state') for n in s['flow']['nodes']}
    found = [f'{k}={nodes.get(k)}' for k in ('gguf', 'scope') if nodes.get(k) != 'done']
    found += [p['kind'] for p in s['problems'] if p.get('kind') == 'scope-missing-at-plan']
    return found


def _run(tmp_path, bound):
    """One `s22` run bound to `bound` ('parent' | 'child') and one `server.py --once` over it -> (sim, snapshot)."""
    sim = mfx.s22(tmp_path / bound, bound)
    sim.flush()
    out = tmp_path / f'{bound}_out'
    run = subprocess.run([sys.executable, str(hs.SERVER), '--once', '--out', str(out), *sim.args()],
                         capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    return sim, json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))


def test_combined_session_flow_parent_bound(tmp_path):
    sim, s = _run(tmp_path, 'parent')
    cur = (sim.root / 'laiath' / '.laiath' / '.current-task').read_text(encoding='utf-8').strip()
    assert cur == f'.laiath/tasks/{mfx.PARENT}', f'epic.cmd_merge left .current-task = {cur!r}'
    assert _symptoms(s) == [], _symptoms(s)
    e = s['epic']
    assert e['present'] and e['source'] == 'epic', (e['present'], e['source'])
    assert len(e['rows']) == 8, len(e['rows'])
    assert sum(1 for r in e['rows'] if r['current']) == 1
    assert sum(1 for r in e['rows'] if r['status'] == 'not_requested') == 7
    assert e['merged']['selected'] == 1 and e['merged']['total'] == 8, e['merged']
    print('MERGEFLOW parent-bound gguf=done scope=done scope_missing=0 src=epic cur=1 nreq=7', flush=True)


def test_build87_child_binding_control(tmp_path):
    sim, s = _run(tmp_path, 'child')
    cur = (sim.root / 'laiath' / '.laiath' / '.current-task').read_text(encoding='utf-8').strip()
    assert cur.startswith('.laiath/tasks/') and cur != f'.laiath/tasks/{mfx.PARENT}', f'.current-task = {cur!r}'
    got = _symptoms(s)
    assert 'scope-missing-at-plan' in got, got
    assert any(x.startswith('gguf=') for x in got) and any(x.startswith('scope=') for x in got), got
    print(f'MERGEFLOW child-bound control symptoms={got}', flush=True)
