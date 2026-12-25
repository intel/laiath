# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP31 (D32): stages that need a test set render "not observed (no test set)" on a task bound with no test set."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402
import test_harness_monitor_page as tp  # noqa: E402
import test_harness_monitor_position as tpos  # noqa: E402

NEEDS = ['plan_review', 'prep', 'smoke', 'full', 'tier2', 'dbg_fix_verify', 'dbg_rerun_stale', 'dbg_promote_commit', 'fix_plan_review']


def _exempt_sim(tmp_path, with_testset=False):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    sim.agent('plan', 'Level 1 design', [('Write', dict(file_path='plan.md'))], handback='plan done')
    hs._impl_phase(sim, 2)
    tpos._review(sim, 'abc123')
    if with_testset:
        hs._cases(sim, {})
    return sim


def test_flow_json_marks_the_nine_nodes():
    flow = json.loads((hs.SERVER.parent / 'flow.json').read_text(encoding='utf-8'))
    assert sorted(n['id'] for n in flow['nodes'] if n.get('needs_testset')) == sorted(NEEDS)


def test_exempt_task_nodes_and_bypass_unobserved(tmp_path):
    sim = _exempt_sim(tmp_path)
    sim.agent('debug', 'debug a user report\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    sim.main_bash('git commit -m fix')  # D35: no fix-verify run before it, so not a promote
    _p, snap = tpos._snap(sim, tmp_path)
    nodes, ed = tpos._parts(snap)
    for nid in ('plan_review', 'smoke', 'full', 'tier2', 'dbg_fix_verify', 'dbg_rerun_stale', 'dbg_promote_commit'):
        assert nodes[nid]['state'] == 'unobserved' and nodes[nid]['runs'] == 0, nid
    assert nodes['implement']['state'] == 'done' and nodes['result_review']['state'] == 'idle'
    bp = ed[('plan', 'implement')]
    assert bp['kind'] == 'bypass' and bp['skipped'] == ['plan_review'] and bp['unobserved'] is True
    # a bypass is unobserved only when every stage it skips needs a test set; Build+ULT (skipped, no stage ran) does not
    assert {k: bool(e.get('unobserved')) for k, e in ed.items() if e['kind'] == 'bypass'} == {
        ('plan', 'implement'): True, ('implement', 'code_review'): False}


def test_testset_present_is_as_before(tmp_path):
    sim = _exempt_sim(tmp_path, with_testset=True)
    _p, snap = tpos._snap(sim, tmp_path)
    nodes, ed = tpos._parts(snap)
    assert not [n for n in nodes.values() if n['state'] == 'unobserved']
    assert nodes['plan_review']['state'] == 'idle' and nodes['smoke']['state'] == 'idle'
    assert 'unobserved' not in ed[('plan', 'implement')]


def test_no_task_bound_is_unchanged(tmp_path):
    sim = _exempt_sim(tmp_path)
    sim.flush()
    out = tmp_path / 'out'
    # the sim always writes .current-task; drop it so no task dir can be found
    (sim.root / 'laiath' / '.laiath' / '.current-task').unlink()
    shutil.rmtree(sim.td)
    r = subprocess.run([sys.executable, str(hs.SERVER), '--once', '--out', str(out), *sim.args()],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    snap = json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))
    nodes, ed = tpos._parts(snap)
    assert not [n for n in nodes.values() if n['state'] == 'unobserved']
    assert nodes['plan_review']['state'] == 'idle'
    assert not any(e.get('unobserved') for e in ed.values())


_TAIL = r"""
function walk(n,f){f(n);n.children.forEach(c=>walk(c,f));}
const svg=ids.flowwrap.children[0],cls={},arcs=[];
walk(svg,n=>{if(n.tag==='g'&&/^n-/.test(n.attrs['class']||'')){const t=n.children.find(c=>c.tag==='title');
  cls[t.textContent.split(' ')[0]]=n.attrs['class'];}
 if(n.tag==='path'&&/\bbypass\b/.test(n.attrs['class']||''))arcs.push([n.attrs['class'],n.children[0].textContent]);});
console.log(JSON.stringify({cls,arcs,legend:ids.flowwrap.textContent}));
"""


def test_page_draws_unobserved(tmp_path):
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    sim = _exempt_sim(tmp_path)
    sp, _snap = tpos._snap(sim, tmp_path)
    page = tmp_path / 'final.html'
    subprocess.run([sys.executable, str(hs.SERVER.parent / 'render_static.py'), '--snapshot', str(sp), '--out', str(page)],
                   check=True, timeout=60)
    r = subprocess.run([node, '-e', tp._STUB[:tp._STUB.index('function walk')] + _TAIL, str(page)],
                       capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    for nid in ('plan_review', 'smoke', 'full', 'tier2'):
        assert 'n-unobserved' in d['cls'][nid].split(), nid
    assert 'n-unobserved' not in d['cls']['implement']
    assert not [i for i in ('main_agent', 'end_user') if i in d['cls'] and 'unobserved' in d['cls'][i]]
    assert 'not observed (no test set)' in d['legend']
    assert any('unobserved' in c.split() and t.startswith('not observed (no test set): plan_review') for c, t in d['arcs'])
