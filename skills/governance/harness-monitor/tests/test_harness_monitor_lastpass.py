# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`last_pass_s` (committed validation rows) and the `last PASS duration` column."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
from test_harness_monitor_rows import _ctx, _args, _rows, NOW, mf  # noqa: E402

START = NOW - 3600.0
# HOOK-CHANGE-TRIAGE 2026-12-19 rows carry box and stale_box since 3e8aac03f (HG-022 round 2 box column); the key
# set and the header list below predate it. verdict: TEST-WRONG
BASE_KEYS = set('id,title,tier,type,status,new,running,fix_count,run_count,last_run_at,passes,passes_needed,'
                'last_commit,last_on_base,dirty,uncommitted,run_by,base_runs'.split(','))
# HOOK-CHANGE-TRIAGE 2026-12-19 test edit: BASE_KEYS lacked the already-emitted box keys; verdict: TEST-WRONG
BASE_KEYS |= {'box', 'stale_box', 'running_box'}
# HOOK-CHANGE-TRIAGE 2026-12-20 collect rows carry wall / wall_committed since STAB-3d (9b18a974a); kept in the
# equality check (not DUR_KEYS). verdict: TEST-WRONG
BASE_KEYS |= {'wall', 'wall_committed'}
DUR_KEYS = {'last_pass_s', 'last_dur_s', 'last_pass_committed', 'last_dur_committed', 'signals',
            'accept', 'accept_committed'}


def _rec(case, outcome, ts, **kw):
    return dict(case=case, outcome=outcome, commit='abc123', tier='smoke', machine='local', tree='t',
                timestamp=mf._iso(ts), **kw)


def _add(td, name, recs):
    with open(td / name, 'a', encoding='utf-8') as f:
        for r in recs:
            f.write(json.dumps(r) + '\n')


def _edit_entry(td, cid, **kw):
    p = td / 'validation-status.json'
    d = json.loads(p.read_text(encoding='utf-8'))
    for ents in d['taxonomy']['g'].values():
        for e in ents:
            if e['id'] == cid:
                e.update(kw)
    p.write_text(json.dumps(d), encoding='utf-8')


def _val(tmp_path):
    return collect.validation_rows(collect.load_ctx(_args(tmp_path)))


def _lp(tmp_path):
    return {r['id']: r['last_pass_s'] for r in _val(tmp_path)['committed']['rows']}


def test_last_pass_newest_committed_pass(tmp_path):
    ctx = _ctx(tmp_path)
    td = ctx.task_dir
    _add(td, 'validation-runs.jsonl', [
        _rec('C02', 'PASS', NOW - 10, duration_s=99, at_base=True),
        _rec('C02', 'PASS', START + 520, duration_s=66),
        _rec('C01', 'PASS', NOW - 100, duration_s=5.1),
        _rec('C01', 'PASS', NOW - 100, duration_s=5.2)])
    lp = _lp(tmp_path)
    assert lp['C02'] == 14
    assert lp['C01'] == 5.2
    assert lp['C05'] is None
    assert lp['C06'] is None


def test_last_pass_kept_when_stale_fail_inconclusive(tmp_path):
    ctx = _ctx(tmp_path)
    td = ctx.task_dir
    _edit_entry(td, 'C01', state='stale')
    _add(td, 'validation-runs.jsonl', [_rec('C01', 'FAIL', NOW - 200, duration_s=77),
                                       _rec('C01', 'INCONCLUSIVE', NOW - 100, duration_s=88)])
    rows = _rows(_val(tmp_path)['committed']['rows'])
    assert rows['C01']['status'] == 'stale'
    assert rows['C01']['last_pass_s'] == 5


def test_last_pass_replaced_by_newer_pass(tmp_path):
    ctx = _ctx(tmp_path)
    td = ctx.task_dir
    _add(td, 'validation-runs.jsonl', [_rec('C01', 'PASS', NOW - 200, duration_s=7.5)])
    assert _lp(tmp_path)['C01'] == 7.5
    _add(td, 'validation-runs.jsonl', [_rec('C01', 'PASS', NOW - 100)])
    assert _lp(tmp_path)['C01'] is None


def test_last_pass_ignores_uncommitted_records(tmp_path):
    ctx = _ctx(tmp_path)
    td = ctx.task_dir
    _add(td, 'validation-pending.jsonl', [_rec('C01', 'PASS', NOW - 100, duration_s=999)])
    _add(td, 'validation-pending-history.jsonl', [_rec('C01', 'PASS', NOW - 50, duration_s=555)])
    val = _val(tmp_path)
    rows = _rows(val['committed']['rows'])
    assert rows['C01']['last_pass_s'] == 5
    assert rows['C03']['last_pass_s'] is None
    # the committed table never reads a pending record; the uncommitted table reads its own pending PASS (999) and
    # never the history file (555)
    prow = _rows(val['pending']['rows'])
    assert prow['C01']['last_pass_s'] == 999 and prow['C01']['last_pass_committed'] is False
    assert prow['C03']['last_pass_s'] is None and prow['C03']['last_pass_committed'] is False


def test_last_pass_head_view_pending_lag(tmp_path):
    ctx = _ctx(tmp_path)
    td = ctx.task_dir
    T = NOW - 300
    _add(td, 'validation-pending.jsonl', [_rec('C03', 'PASS', T, duration_s=6.2),
                                          _rec('C03', 'PASS', T + 10, duration_s=999)])
    _add(td, 'validation-runs.jsonl', [_rec('C03', 'PASS', T - 100, duration_s=3.0)])
    _edit_entry(td, 'C03', state='fresh', last_outcome='PASS', from_pending=True, last_run_at=mf._iso(T))
    row = _rows(_val(tmp_path)['committed']['rows'])['C03']
    assert row['status'] == 'pass'
    assert row['last_run_at'] == collect._its(mf._iso(T))
    assert row['last_pass_s'] == 6.2
    _edit_entry(td, 'C03', from_pending=False)
    assert _lp(tmp_path)['C03'] == 3.0
    _edit_entry(td, 'C03', from_pending=True)
    _add(td, 'validation-runs.jsonl', [_rec('C03', 'PASS', T, duration_s=6.2, promoted_at=mf._iso(T + 20))])
    assert _lp(tmp_path)['C03'] == 6.2


def test_last_pass_changes_no_other_field(tmp_path, monkeypatch):
    _ctx(tmp_path)
    val = _val(tmp_path)
    monkeypatch.setattr(collect, '_last_pass', lambda *a: {})
    monkeypatch.setattr(collect, '_last_dur', lambda *a: {})
    monkeypatch.setattr(collect, '_pending_durs', lambda *a: ({}, {}, set(), set()))
    base = _val(tmp_path)
    for tab in ('committed', 'pending'):
        assert val[tab]['rows'] and len(val[tab]['rows']) == len(base[tab]['rows'])
        for a, b in zip(val[tab]['rows'], base[tab]['rows']):
            assert set(a) == BASE_KEYS | DUR_KEYS
            assert {k: v for k, v in a.items() if k not in DUR_KEYS} == {k: v for k, v in b.items() if k not in DUR_KEYS}


@pytest.mark.heavy
def test_last_pass_column_rendered():
    import shutil
    import subprocess
    from test_harness_monitor_page import _COST_STUB, PAGE, _cost_snap
    from test_harness_monitor_uncommitted import _RENDER
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')

    def row(i, status='pass', **kw):
        return dict(dict(id=i, title='t' + i, tier='smoke', type='harness', status=status, new=False, running=False,
                         fix_count=0, run_count=1, last_run_at=1.0, passes=1, passes_needed=1, last_commit='abc1234',
                         last_on_base=False, dirty=False, uncommitted=None, base_runs=0, run_by=None), **kw)
    snap = json.loads(_cost_snap('telemetry'))
    snap['validation'] = dict(
        running_case=None, sweep_running=False,
        committed=dict(present=True, rows=[row('V09', last_pass_s=125.3), row('V08', last_pass_s=None), row('V07'),
                                           row('V06', status='stale', last_pass_s=47)]),
        pending=dict(present=True, valid=True, valid_why='',
                     rows=[row('V01', dirty=True, uncommitted='code edited', run_by='implement', last_pass_s=999,
                               last_pass_committed=False)]))
    script = _RENDER % _COST_STUB.split('const out=[];')[0]
    r = subprocess.run([node, '-e', script, str(PAGE), json.dumps(snap)], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    # HOOK-CHANGE-TRIAGE 2026-12-19 test edit: the `box` column (already rendered) and the new last `signals` column
    # were missing from the expected headers; verdict: TEST-WRONG
    # HOOK-CHANGE-TRIAGE 2026-12-20 test edit: the new `accept` column sits between `last PASS duration` and `signals`;
    # cell indexes shift by one; verdict: TEST-WRONG
    assert d['vc']['th'] == ['id', 'title', 'tier', 'type', 'status', 'passes', 'fixes', 'reruns', 'last run', 'box',
                             'last duration', 'last PASS duration', 'accept', 'signals']
    assert d['vp']['th'] == ['id', 'title', 'tier', 'type', 'status', 'passes', 'fixes', 'reruns', 'last run', 'box',
                             'last duration', 'last PASS duration', 'accept', 'signals', 'run by']
    cells = {x['cells'][0]: x['cells'] for x in d['vc']['rows']}
    assert cells['V09'][-3] == '125.3s'
    assert cells['V08'][-3] == '-'
    assert cells['V07'][-3] == '-'
    assert cells['V06'][-3] == '47s'
    # last duration: no last_dur_s on these rows -> '-'
    assert all(c[-4] == '-' for c in cells.values())
    vp = {x['cells'][0]: x['cells'] for x in d['vp']['rows']}
    assert vp['V01'][-4] == '999s' and vp['V01'][-5] == '-'
    assert 'last PASS duration' in d['lvc']
