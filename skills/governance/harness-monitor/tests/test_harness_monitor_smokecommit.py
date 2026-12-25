# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""C-COMMIT (V12): a Smoke / Full PASS is `done` only when the committed validation status backs it."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402
import test_harness_monitor_position as tpos  # noqa: E402

RUN = hs.TASKRUN
ALL = {i: 'PASS' for i in range(1, 7)}
SMOKE = {i: 'PASS' for i in range(1, 5)}


def _states(sim, tmp_path):
    _p, snap = tpos._snap(sim, tmp_path)
    return {n['id']: n['state'] for n in snap['flow']['nodes']}


def _smoke_pass(sim):
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.runner(f'{RUN} --tier smoke', handback='smoke exit 0: all PASS')


def _pending(sim, nums):
    for i in nums:
        sim.pend(f'C{i:02d}', 'PASS')


def _smoke_state(tmp_path, outcomes, pending=(), stale=None):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._cases(sim, outcomes)
    if stale:
        sim.cases[stale - 1]['state'] = 'stale'
    _smoke_pass(sim)
    _pending(sim, pending)
    return _states(sim, tmp_path)['smoke']


def _remaining(tmp_path, outcomes, pending, ran=()):
    """`ran`: tier1 cases the resumed sweep started on committed code (a run record just after the sweep call); a sweep
    lights Tier 1 only when one of its cases started (plan K5/K6)."""
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    hs._cases(sim, outcomes)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.runner(f'{RUN} --tier smoke', handback='smoke FAIL', results='err')
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    t0 = sim.t
    sim.runner(f'{RUN} --remaining', handback='remaining exit 0: all PASS')
    for k, i in enumerate(ran):
        sim.runs.append(dict(case=f'C{i:02d}', outcome='PASS', commit='abc123', tier='tier1', machine='local',
                             duration_s=2, tree='t', timestamp=hs.mf._iso(t0 + 10 + k)))
    _pending(sim, pending)
    return _states(sim, tmp_path)


def _no_task(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._cases(sim, {})
    _smoke_pass(sim)
    sim.flush()
    shutil.rmtree(sim.td)
    (sim.root / 'laiath' / '.laiath' / '.current-task').unlink()
    out = tmp_path / 'out'
    r = subprocess.run([sys.executable, str(hs.SERVER), '--once', '--out', str(out), *sim.args()],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    snap = json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))
    return {n['id']: n['state'] for n in snap['flow']['nodes']}['smoke']


def _failed(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._cases(sim, {})
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.runner(f'{RUN} --tier smoke', handback='smoke FAIL', results='err')
    return _states(sim, tmp_path)['smoke']


def _full_tier(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._cases(sim, SMOKE)
    _smoke_pass(sim)
    sim.runner(f'{RUN} --tier full', handback='full exit 0: all PASS')
    _pending(sim, [5, 6])  # the sweep ran the two tier1 cases on uncommitted code (their records are the started cases)
    return _states(sim, tmp_path)


@pytest.mark.parametrize('name', ['pending_only', 'committed_pass', 'committed_stale', 'committed_fail', 'no_task', 'failed',
                                  'full_tier', 'remaining'])
def test_stage_needs_committed_pass(tmp_path, name):
    if name == 'pending_only':  # smoke records only in validation-pending.jsonl, committed entries not_run
        assert _smoke_state(tmp_path, {}, pending=range(1, 5)) == 'uncommitted'
    elif name == 'committed_pass':
        assert _smoke_state(tmp_path, SMOKE) == 'done'
    elif name == 'committed_stale':
        assert _smoke_state(tmp_path, SMOKE, stale=2) == 'uncommitted'
    elif name == 'committed_fail':  # a committed FAIL / INCONCLUSIVE smoke entry shows red, not grey
        assert _smoke_state(tmp_path / 'i', {1: 'PASS', 2: 'PASS', 3: 'PASS', 4: 'INCONCLUSIVE'}) == 'failed'
        assert _smoke_state(tmp_path / 'f', {1: 'PASS', 2: 'FAIL', 3: 'PASS', 4: 'PASS'}) == 'failed'
    elif name == 'no_task':
        assert _no_task(tmp_path) == 'done'
    elif name == 'failed':
        assert _failed(tmp_path) == 'failed'
    elif name == 'full_tier':
        st = _full_tier(tmp_path)
        assert st['full'] == 'uncommitted' and st['smoke'] == 'done'
    else:
        assert _remaining(tmp_path / 'a', {}, range(1, 7))['full'] == 'uncommitted'
        assert _remaining(tmp_path / 'b', ALL, (), ran=(5, 6))['full'] == 'done'


def test_fix_loop_nodes_unaffected(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._cases(sim, {})
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.runner(f'{RUN} --tier smoke', handback='smoke FAIL', results='err')
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    sim.main_bash(f'{RUN} C04')
    sim.main_bash(f'{RUN} --stale --target C04')
    _pending(sim, [4])
    st = _states(sim, tmp_path)
    assert st['dbg_fix_verify'] == 'done' and st['dbg_rerun_stale'] == 'done'


_TAIL = r"""
function walk(n,f){f(n);n.children.forEach(c=>walk(c,f));}
const svg=ids.flowwrap.children[0],out={cls:null,txt:[]};
walk(svg,n=>{if(n.tag==='g'&&/^n-/.test(n.attrs['class']||'')){const t=n.children.find(c=>c.tag==='title');
 if(t&&t.textContent.split(' ')[0]==='smoke'){out.cls=n.attrs['class'];n.children.forEach(c=>{if(c.tag==='text')out.txt.push(c.textContent);});}}});
console.log(JSON.stringify({cls:out.cls,txt:out.txt,legend:ids.flowwrap.textContent}));
"""


def test_uncommitted_rendered(tmp_path):
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    import test_harness_monitor_page as tp
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._cases(sim, {})
    _smoke_pass(sim)
    sp, snap = tpos._snap(sim, tmp_path)
    sm = [n for n in snap['flow']['nodes'] if n['id'] == 'smoke'][0]
    assert sm['state'] == 'uncommitted'
    sm['origin'] = {'frm': 'implement', 'frm_label': 'Implement', 'trigger': 'smoke FAIL'}
    sp.write_text(json.dumps(snap), encoding='utf-8')
    page = tmp_path / 'final.html'
    subprocess.run([sys.executable, str(hs.SERVER.parent / 'render_static.py'), '--snapshot', str(sp), '--out', str(page)],
                   check=True, timeout=60)
    r = subprocess.run([node, '-e', tp._STUB[:tp._STUB.index('function walk')] + _TAIL, str(page)],
                       capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert 'n-uncommitted' in d['cls']
    assert '.n-uncommitted rect' in (HERE.parent / 'scripts' / 'static' / 'index.html').read_text(encoding='utf-8')
    assert 'not backed by committed status' in d['legend']
    assert any(t.startswith('from Implement') for t in d['txt']), d['txt']
