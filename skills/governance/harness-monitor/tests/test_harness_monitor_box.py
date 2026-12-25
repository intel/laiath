# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""HG-022b: monitor box column, box-stale status, non-primary-box perf exclusion, live jobs of other task dirs."""
import importlib.util
import json
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = HERE.parents[3]
NOW = 1_800_000_000.0

sys.path.insert(0, str(ROOT / 'scripts'))
import collect  # noqa: E402
import perf_view  # noqa: E402

spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)


def _args(root):
    return Namespace(home=root / 'home', laiath=root / 'laiath', artifacts=root / 'artifacts', dump=None, work=None,
                     path_map=f'/work/laiath={root / "laiath"},/work/home={root / "home"}', now=NOW, issue=123,
                     build=9, run_url='http://j/9', env='e', model='m', timeout_h='2', cost_limit='50')


def _ctx(tmp_path):
    mf.build(tmp_path, 'debugging', NOW)
    return collect.load_ctx(_args(tmp_path))


def _load(path, name):
    if not path.is_file():
        import pytest
        pytest.skip(f'{path} absent')
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sys.path.insert(0, str(path.parent))
    sp.loader.exec_module(m)
    return m


def test_m1_validation_row_box_column(tmp_path):
    ctx = _ctx(tmp_path)
    box = {'exec': 'ops@b1', 'host': 'h', 'name': 'c1', 'card': {'index': 1, 'selector': 'level_zero:1'}}
    entries = [dict(id='B1', state='fresh', last_outcome='PASS', pid='harness/unit', box=box),
               dict(id='B2', state='fresh', last_outcome='PASS', pid='harness/unit'),
               dict(id='B3', state='stale', last_outcome='PASS', pid='harness/unit', box=box, stale_reasons=['box'])]
    (ctx.task_dir / 'validation-status.json').write_text(
        json.dumps(dict(taxonomy={'harness': {'harness/unit': entries}}, summary=dict(total_cases=3))), encoding='utf-8')
    rows = {r['id']: r for r in
            collect.validation_rows(collect.load_ctx(_args(tmp_path)))['committed']['rows']}
    assert rows['B1']['box'].endswith('#1 (c1)') and rows['B2']['box'] is None and rows['B3']['box'].endswith('#1 (c1)')
    assert [rows[k]['stale_box'] for k in ('B1', 'B2', 'B3')] == [False, False, True]
    assert rows['B3']['status'] == 'stale'


def test_m2_subtask_row_box(tmp_path):
    _ctx(tmp_path)
    ledger = tmp_path / 'home/.claude/harness_resolve/subtasks_123.json'
    d = json.loads(ledger.read_text(encoding='utf-8'))
    d['items']['t1']['box'] = 'lnl'
    d['items']['t2'].pop('box', None)
    ledger.write_text(json.dumps(d), encoding='utf-8')
    rows = {r['id']: r for r in collect.subtask_rows(collect.load_ctx(_args(tmp_path)))['rows']}
    assert rows['t1']['box'] == 'lnl' and rows['t2']['box'] is None


def _rec(exec_, idx=None, **kw):
    r = dict(outcome='PASS', commit='c1')
    if exec_ is not None:
        r['box'] = dict(exec=exec_, card=dict(selector=f'level_zero:{idx}'))
    r.update(kw)
    return r


def test_m3_perf_view_excludes_other_box(tmp_path):
    p = {'exec': 'ops@b1', 'selector': ''}
    assert perf_view._run_unfit_view(_rec('ops@b2'), p) is True
    assert perf_view._run_unfit_view(_rec('ops@b1'), p) is False
    assert perf_view._run_unfit_view(_rec(None), p) is False
    assert perf_view._run_unfit_view(_rec('ops@b2'), None) is False
    ps = {'exec': 'ops@b1', 'selector': 'level_zero:0'}
    assert perf_view._run_unfit_view(_rec('ops@b1', 1), ps) is True
    assert perf_view._run_unfit_view(_rec('ops@b1', 0), ps) is False
    assert perf_view._primary_box_view(tmp_path) is None
    (tmp_path / 'gpu-target.json').write_text(json.dumps(
        dict(schema='laiath.gpu-target/v1',
             env={'LAIATH_GPU_EXEC': 'python .laiath/scripts/remote_test.py --box ops@b1 --workdir /w --'})),
        encoding='utf-8')
    assert perf_view._primary_box_view(tmp_path) == {'exec': 'ops@b1', 'selector': ''}


def test_m4_epic_parity():
    epic = _load(REPO / '.laiath/scripts/epic.py', 'epic_under_test')
    wrap = 'python .laiath/scripts/remote_test.py --box ops@b1 --workdir /w --'
    prims = [(None, None),
             ({'LAIATH_GPU_EXEC': wrap}, {'exec': 'ops@b1', 'selector': ''}),
             ({'LAIATH_GPU_EXEC': wrap, 'LAIATH_GPU_SELECTOR': 'level_zero:0'},
              {'exec': 'ops@b1', 'selector': 'level_zero:0'}),
             ({'LAIATH_GPU_EXEC': 'local'}, {'exec': 'local', 'selector': ''})]
    recs = [_rec('ops@b1', 0), _rec('ops@b1', 1), _rec('ops@b2', 0), _rec(None), _rec('local', 0),
            _rec('ops@b1', 0, outcome='FAIL'), _rec('ops@b1', 0, machine='local'), _rec('ops@b1', 0, at_base=True),
            _rec('ops@b1', 0, remote_commit='c2'), _rec('ops@b1', 0, remote_commit='c2', sync_commit='x')]
    for pe, pv in prims:
        for r in recs:
            assert bool(epic._run_unfit(r, pe)) == perf_view._run_unfit_view(r, pv), (r, pe)
    for r in recs:  # no primary: today's verdict (box ignored)
        assert bool(epic._run_unfit(r)) == perf_view._run_unfit_view(r)
    assert epic._run_unfit(_rec('ops@b2', 0), prims[1][0]) == 'box b2#level_zero:0 is not the primary box'


def test_m5_label_parity():
    gt = _load(REPO / '.laiath/scripts/gpu_target.py', 'gpu_target_under_test')
    cases = [None, {'exec': 'local', 'host': 'h'},
             {'exec': 'e', 'host': 'h', 'card': {'index': None, 'selector': 'opencl:0'}},
             {'exec': 'e', 'host': 'h', 'name': 'c1', 'card': {'index': 1, 'selector': 'level_zero:1'}},
             {}, 'x', {'exec': 'e', 'card': 'bad'},
             {'exec': 'ops@192.0.2.12', 'bdf': '0000:00:02.0', 'name': 'primary',
              'host': 'REMOTE-TEST box=ops@192.0.2.12 workdir=/home/user/laiath-s2q tree=eefab1405045'},
             {'exec': 'ops@192.0.2.12', 'host': 'x', 'name': 'c1',
              'card': {'index': 1, 'selector': 'level_zero:1', 'bdf': '0000:03:00.0'}}]
    for b in cases:
        assert collect._box_label_view(b) == gt.box_label(b), b


def test_m6_html_box_column():
    t = (ROOT / 'scripts/static/index.html').read_text(encoding='utf-8')
    # HG-031: the running row's box cell shows the live job's box, not the previous record's
    for s in ("h:'box'", 'stale_box', "' @'+r.box", 'live_jobs', "window.LIVE_BOX+' (running)'"):
        assert s in t, s


def _w(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d), encoding='utf-8')


def test_m7_live_jobs_across_task_dirs(tmp_path):
    now = time.time()
    me = os.getpid()
    cur = tmp_path / 'cur'
    _w(cur / 'task.json', {'name': 'cur'})
    kid = tmp_path / 'kid'
    _w(kid / 'task.json', {'name': 'kid', 'parent': 'cur'})
    _w(kid / '.validation-job.json', dict(pid=me, case=None, exit_code=None, ended_at=None,
                                          argv=['run', 'x', '--tier', 'tier0'],
                                          started_at=now - 60, heartbeat_at=now - 5))
    _w(tmp_path / 'oth' / '.validation-running.json', dict(case='V11', tier='tier1', box='ops@b1@h (primary)',
                                                           pid=me, started_at=now - 30))
    _w(tmp_path / 'dead' / '.validation-running.json', dict(case='V12', pid=me, started_at=now - 7 * 3600))
    _w(tmp_path / 'done' / '.validation-running.json', dict(case='V13', pid=me, started_at=now - 10))
    _w(tmp_path / 'done' / '.validation-job.json', dict(pid=me, exit_code=0, ended_at=now - 1, argv=['run']))
    _w(tmp_path / 'fg' / '.validation-job.json', dict(pid=999999999, exit_code=0, ended_at=now - 100, argv=['run']))
    _w(tmp_path / 'fg' / '.validation-running.json', dict(case='V20', tier='tier0', pid=me, started_at=now - 5))
    rows = collect._live_jobs(cur, now, local=True)
    assert [(r['task'], r['relation'], r['case'], r['tier'], r['source']) for r in rows] == [
        ('kid', 'child', '*', 'tier0', 'job'), ('fg', 'other', 'V20', 'tier0', 'marker'),
        ('oth', 'other', 'V11', 'tier1', 'marker')]
    assert rows[2]['box'] == 'ops@b1@h (primary)' and rows[2]['age_s'] >= 0
    _w(tmp_path / 'hung' / '.validation-job.json', dict(pid=me, exit_code=None, heartbeat_at=now - 600,
                                                        started_at=now - 900))
    _w(tmp_path / 'hung' / '.validation-running.json', dict(case='V21', pid=me, started_at=now - 800))
    assert 'hung' not in [r['task'] for r in collect._live_jobs(cur, now, local=False)]
    _w(kid / '.validation-job.json', dict(pid=me, case=None, exit_code=None, ended_at=None,
                                          argv=['run', 'x', '--tier', 'tier0'],
                                          started_at=now - 900, heartbeat_at=now - 600))
    rows = collect._live_jobs(cur, now, local=False)
    assert 'kid' not in [r['task'] for r in rows]


def _need_sweep_state():
    if collect._sweep_mod() is None:
        import pytest
        pytest.skip('sweep_state not importable')


def test_m8_live_jobs_per_box(tmp_path):
    _need_sweep_state()
    now = time.time()
    me = os.getpid()
    cur = tmp_path / 'cur'
    _w(cur / 'task.json', {'name': 'cur'})
    _w(cur / '.validation-running.json', dict(case='V1', tier='tier0', pid=me, started_at=now - 20))
    _w(cur / '.validation-job.json', dict(pid=me, exit_code=None, ended_at=None, argv=['run', 'x', '--tier', 'tier0'],
                                          started_at=now - 30, heartbeat_at=now - 2))
    _w(cur / '.validation-job.lnl.json', dict(pid=me, exit_code=None, ended_at=None, argv=['run', 'x', '--tier', 'tier0'],
                                              started_at=now - 25, heartbeat_at=now - 2))
    _w(cur / '.validation-running.lnl.json', dict(case='V2', tier='tier0', pid=me, started_at=now - 10))
    rows = collect._live_jobs(cur, now, local=True)
    got = sorted((r['box'], r['role'], r['case']) for r in rows if r['task'] == 'cur')
    assert got == [('lnl', 'secondary', 'V2'), ('primary', 'primary', 'V1')]


def test_m9_sweep_panel_roles(tmp_path):
    _need_sweep_state()
    ss = collect._sweep_mod()
    td = tmp_path / 'tsk'
    _w(td / 'task.json', {'name': 'tsk'})
    assert collect._sweep_panel(td) is None
    now = time.time()
    _w(td / '.validation-running.lnl.json', dict(case='V7', pid=os.getpid(), started_at=now - 5))
    _w(td / ss.STATE_FILE, dict(schema=ss.SCHEMA, rounds=[]))
    _w(td / 'gpu-target.json', dict(schema='laiath.gpu-target/v1', env={'LAIATH_GPU_EXEC': 'local'},
                                    boxes={'lnl': {'LAIATH_GPU_EXEC': 'python r.py --box u@h --'}}))
    pn = collect._sweep_panel(td, now)
    names = {b['name']: b for b in pn['boxes']}
    assert names['primary']['role'] == 'primary' and names['lnl']['role'] == 'secondary'
    assert names['lnl']['live_case'] == 'V7' and names['primary']['live_case'] is None
    assert 'queue' not in pn and 'next' not in pn


def test_m10_html_sweep_panel():
    t = (ROOT / 'scripts/static/index.html').read_text(encoding='utf-8')
    for s in ('id="sweep-panel"', "'Boxes'", 'v.sweep_panel', "(j.role?' ['+j.role+']':'')"):
        assert s in t, s
    for s in ('FAIL queue', 'pn.queue', 'pn.next', 'sweep-next'):
        assert s not in t, s


def _ml_ctx(tmp_path, machines):
    f = tmp_path / 'laiath' / '.laiath' / '.machine-liveness.json'
    ent = {k: dict(v, last_sample=NOW - 1) for k, v in machines.items()}
    _w(f, dict(schema='laiath.machine-liveness/v1', updated=NOW, interval_s=30, machines=ent))
    from types import SimpleNamespace
    return SimpleNamespace(args=Namespace(laiath=tmp_path / 'laiath'), layout={}, now=NOW, task_dir=None, warnings=[])


def test_m11_machines_rows_per_box(tmp_path):
    ctx = _ml_ctx(tmp_path, {'local': {}, 'gpu': dict(box='primary', role='primary'),
                             'gpu:lnl': dict(box='lnl', role='secondary')})
    h = {}
    collect._liveness_header(ctx, h)
    rows = h['machines']
    assert [r['machine'] for r in rows] == ['gpu', 'gpu:lnl', 'local']
    assert (rows[0]['box'], rows[0]['role'], rows[1]['box'], rows[1]['role']) == ('primary', 'primary', 'lnl', 'secondary')
    assert 'role' not in rows[2]
    h2 = {}
    collect._liveness_header(_ml_ctx(tmp_path / 'two', {'local': {}, 'gpu': {}}), h2)
    assert [r['machine'] for r in h2['machines']] == ['gpu', 'local']
    assert all('role' not in r and 'box' not in r for r in h2['machines'])


def test_m12_html_machines_role_label():
    t = (ROOT / 'scripts/static/index.html').read_text(encoding='utf-8')
    for s in ("mc.filter(function(m){return m.role;}).length", "nrole>1&&m.role?' ['+m.role+'] '+(m.box||'')", "m.machine==='gpu'"):
        assert s in t, s


def test_hg006_perf_view_wrapper_pin_parity(tmp_path):
    """HG-006: a wrapper-pinned primary (`-- env ZE_AFFINITY_MASK=1`) refuses records of the host's other GPU; replica
    stays equal to epic._run_unfit (gpu_target.record_matches)."""
    epic = _load(REPO / '.laiath/scripts/epic.py', 'epic_under_test_hg006')
    wrap = 'python .laiath/scripts/remote_test.py --box ops@b1 --workdir /w -- env ZE_AFFINITY_MASK=1'
    (tmp_path / 'gpu-target.json').write_text(json.dumps(
        dict(schema='laiath.gpu-target/v1', env={'LAIATH_GPU_EXEC': wrap})), encoding='utf-8')
    pv = perf_view._primary_box_view(tmp_path)
    assert pv == {'exec': 'ops@b1', 'selector': '', 'pin': 'ZE_AFFINITY_MASK=1'}
    pe = {'LAIATH_GPU_EXEC': wrap}

    def rec(sel):
        r = dict(outcome='PASS', commit='c1', box=dict(exec='ops@b1', card=dict(selector=sel) if sel else None))
        return r
    for sel, unfit in (('ZE_AFFINITY_MASK=1', False), ('ZE_AFFINITY_MASK=0', True), (None, False)):
        assert perf_view._run_unfit_view(rec(sel), pv) is unfit, sel
        assert bool(epic._run_unfit(rec(sel), pe)) is unfit, sel
