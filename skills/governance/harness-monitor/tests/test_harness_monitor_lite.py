# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lite view (C7 / C8): feature-lite and debug+[DL] tasks are drawn with flows.lite; every other task is unchanged."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import flow_state  # noqa: E402
import flow_verify  # noqa: E402
import harness_sim as hs  # noqa: E402
import server  # noqa: E402
import test_harness_monitor_position as tpos  # noqa: E402

mf = hs.mf
FLOW = json.loads((HERE.parent / 'scripts' / 'flow.json').read_text(encoding='utf-8'))
LITE = FLOW['flows']['lite']
EXTERNAL = {n['id'] for n in FLOW['nodes'] if n.get('external')}
DROPPED = {n['id'] for n in FLOW['nodes']} - set(LITE['keep']) - EXTERNAL
TASKRUN = hs.TASKRUN
PIN = 'git commit-tree "$(git write-tree)" -p HEAD -m pin'
PROMOTE = f'python .laiath/scripts/validation_status.py promote .laiath/tasks/{hs.TASK} --target C04 && git commit -m fix1'
RENDER = HERE.parent / 'scripts' / 'render_static.py'
REFS = ('also', 'unless_later', 'any', 'fail_route', 'loop_origin_not', 'or_after', 'since', 'after')


def _mark(sim, task_type, testset=None):
    mf._wjson(sim.td / 'task.json', dict(id=hs.TASK, title='Sim task', status='in_progress', type='FE',
                                         createdTs='2026-10-14T00:00:00Z', meta=dict(task_type=task_type)))
    if testset is not None:
        types = ', '.join(testset)
        mf._write(sim.td / 'validation-testset.yaml',
                  f'schema: validation-testset/v1\ntask_type: [{types}]\ncases:\n  - id: C04\n    title: t\n    tier: tier0\n'
                  '    new: false\n    run:\n      cmd: echo C04\n')


def _ctx(sim):
    sim.flush()
    return collect.load_ctx(server.parse_args(['--out', str(sim.root / 'o'), '--once', *sim.args()]))


def _snap(sim, tmp_path):
    _p, snap = tpos._snap(sim, tmp_path)
    return (snap, *tpos._parts(snap))


def _stage(sim):
    sim.agent('implement', f'SUBTASK: t9\nWP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP-BUILD-ULT.md',
              [('Edit', dict(file_path='b.rs'))], handback='stage done')


def _review(sim, sha):
    sim.agent('check', f'CHECK-MODE: review {sha}', [('Read', dict(file_path='a.rs')), mf.record_call('review', 'clear')],
              handback=hs.CHECK_CLEAR)


def _gate(sim):
    sim.agent('check', 'CHECK-MODE: gate', [('Read', dict(file_path='status.json')), mf.record_call('gate', 'clear')],
              handback='gate-results: abc300\nVALIDATION_FINISH')


def _plan_impl(sim):
    sim.agent('plan', 'PLAN-MODE: lite\nLevel 1 design for sim-task', [('Write', dict(file_path='plan-lite.md'))],
              handback='plan done')
    sim.agent('implement', f'SUBTASK: t1\nWP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP1.md', [('Edit', dict(file_path='f1.rs'))],
              handback='WP1 done')
    _stage(sim)


def _fl_walk(sim):
    _plan_impl(sim)
    t0 = sim.t
    _review(sim, 'abc100')
    sim.t = t0 + 5
    sim.runner(f'{TASKRUN} --tier tier0', handback='tier0 PASS')
    _gate(sim)
    sim.main_bash('python .laiath/scripts/task.py finish')


def _fix_loop(sim):
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    _stage(sim)
    sim.main_bash(f'{TASKRUN} C04')
    sim.main_bash(PIN)
    _review(sim, 'abc200')
    sim.main_bash(PROMOTE)


def _fl_fix_walk(sim):
    _plan_impl(sim)
    sim.runner(f'{TASKRUN} --tier tier0', handback='tier0 FAIL', results='err')
    _fix_loop(sim)


def _dl_walk(sim):
    _fix_loop(sim)
    _gate(sim)


def test_lite_view_shape():
    before = json.dumps(FLOW, sort_keys=True)
    v = flow_state.select_flow(FLOW, 'lite')
    assert v is not FLOW
    ids = [n['id'] for n in v['nodes']]
    main_order = [n['id'] for n in FLOW['nodes'] if n['id'] in LITE['keep']]
    assert [i for i in ids if i not in EXTERNAL] == main_order
    assert set(ids) == set(LITE['keep']) | EXTERNAL
    assert DROPPED and not (set(ids) & DROPPED)
    for n in v['nodes']:
        if n['id'] in LITE['pos']:
            assert [n['x'], n['y']] == LITE['pos'][n['id']]
        if n['id'] in LITE['relabel']:
            assert n['label'] == LITE['relabel'][n['id']]
    assert 'plan_review_fail' not in v['counters'] and 'code_review_fail' in v['counters']
    keys = {(e['from'], e['to']) for e in v['edges']}
    assert ('smoke', 'result_review') in keys and ('dbg_code_gate', 'dbg_promote_commit') in keys

    def check(o):
        if isinstance(o, dict):
            for k, x in o.items():
                if k in REFS:
                    for r in ([x] if isinstance(x, str) else x if isinstance(x, list) else []):
                        if isinstance(r, str):
                            assert r in ids, (k, r)
                check(x)
        elif isinstance(o, list):
            for x in o:
                check(x)
    check(v['nodes'])
    by = {n['id']: n for n in v['nodes']}
    assert by['dbg_fix_verify']['also'] == ['dbg_promote_commit']
    assert json.dumps(FLOW, sort_keys=True) == before


@pytest.mark.parametrize('ttype, testset, want', [
    ('feature-lite', None, 'lite'),
    ('debug', ['DL'], 'lite'),
    ('debug', None, None),
    ('debug', ['BF'], None),
    ('debug', ['BF', 'DL'], None),
    ('feature-enable', ['FL'], None),
    ('workflow-research', None, 'research'),
    ('none', None, None)])
def test_selection_matrix(tmp_path, ttype, testset, want):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    if ttype == 'none':
        (sim.td / 'task.json').unlink()
    elif ttype == 'workflow-research':
        mf._wjson(sim.td / 'task.json', dict(id=hs.TASK, meta=dict(workflow='research')))
    else:
        _mark(sim, ttype, testset)
    assert collect.task_flow_view(_ctx(sim)) == want


def test_fl_walk(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    _mark(sim, 'feature-lite', ['FL'])
    _fl_walk(sim)
    _s, nodes, ed = _snap(sim, tmp_path)
    for i in ('plan', 'implement', 'build_ult', 'code_review', 'smoke', 'result_review', 'finish'):
        assert nodes[i]['runs'] == 1, i
    assert ed[('smoke', 'result_review')]['count'] == 1
    assert 'scope' not in nodes and 'full' not in nodes


def test_plan_lite_walk_lights_plan(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    _mark(sim, 'feature-lite', ['FL'])
    sim.agent('plan-lite', 'Level 1 design for sim-task', [('Write', dict(file_path='plan-lite.md'))],
              handback='plan done')
    sim.agent('implement', f'SUBTASK: t1\nWP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP1.md', [('Edit', dict(file_path='f1.rs'))],
              handback='WP1 done')
    _stage(sim)
    t0 = sim.t
    _review(sim, 'abc100')
    sim.t = t0 + 5
    sim.runner(f'{TASKRUN} --tier tier0', handback='tier0 PASS')
    _gate(sim)
    sim.main_bash('python .laiath/scripts/task.py finish')
    _s, nodes, ed = _snap(sim, tmp_path)
    for i in ('plan', 'implement', 'build_ult', 'code_review', 'smoke', 'result_review', 'finish'):
        assert nodes[i]['runs'] == 1, i
    assert ed[('smoke', 'result_review')]['count'] == 1
    assert 'scope' not in nodes and 'full' not in nodes


def test_fix_loop_lite_walk(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    _mark(sim, 'feature-lite', ['FL'])
    _fl_fix_walk(sim)
    _s, nodes, ed = _snap(sim, tmp_path)
    assert ed[('dbg_code_gate', 'dbg_promote_commit')]['count'] == 1
    assert 'dbg_rerun_stale' not in nodes and 'scope' not in nodes


def test_dl_walk(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    _mark(sim, 'debug', ['DL'])
    _dl_walk(sim)
    _s, nodes, ed = _snap(sim, tmp_path)
    assert 'scope' not in nodes and 'dbg_rerun_stale' not in nodes
    assert ed[('dbg_code_gate', 'dbg_promote_commit')]['count'] == 1
    assert nodes['dbg_debug']['runs'] >= 1


def test_contrast_heavy_task_default_view(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    _mark(sim, 'feature-enable', ['FL'])
    _fl_walk(sim)
    _s, nodes, _e = _snap(sim, tmp_path)
    assert {'scope', 'full', 'tier2'} <= set(nodes)


def test_lite_anchors_in_sources():
    root = HERE.parents[3]
    anchors = list(flow_verify.iter_anchors(LITE))
    assert anchors
    for a in anchors:
        assert a['file'] in flow_verify.SOURCES, a
        text = flow_verify.norm((root / a['file']).read_bytes().decode('utf-8', 'replace'))
        assert flow_verify.norm(a['quote']) in text, a


def _collect(sim, out):
    sim.flush()
    out.mkdir(parents=True, exist_ok=True)
    state = server.State(server.parse_args(['--out', str(out), '--port', '0', '--host', '127.0.0.1', *sim.args()]))
    state.collect_once()
    path = out / 'snapshot.json'
    return path, json.loads(path.read_text(encoding='utf-8'))


def test_pages(tmp_path):
    outdir = os.environ.get('LITE_PAGES_OUT')
    if not outdir:
        pytest.skip('SKIP: LITE_PAGES_OUT unset')
    walks = [('fl-run', 'feature-lite', ['FL'], _fl_walk, 'lite'),
             ('fl-fixloop', 'feature-lite', ['FL'], _fl_fix_walk, 'lite'),
             ('dl-debug', 'debug', ['DL'], _dl_walk, 'lite'),
             ('fe-heavy', 'feature-enable', ['FL'], _fl_walk, 'default')]
    for name, ttype, testset, walk, view in walks:
        sim = hs.Sim(tmp_path / name, elapsed=6000)
        _mark(sim, ttype, testset)
        walk(sim)
        snap_path, snap = _collect(sim, tmp_path / f'{name}-out')
        page = Path(outdir) / name / 'index.html'
        page.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run([sys.executable, str(RENDER), '--snapshot', str(snap_path), '--out', str(page)],
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr[-300:]
        print(f'LITEPAGE {name} view={view} nodes={len(snap["flow"]["nodes"])} path={page}')
