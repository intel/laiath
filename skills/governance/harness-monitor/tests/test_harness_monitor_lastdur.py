# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`last_dur_s` (both validation tables), the uncommitted `last_pass_s`, the `(committed)` fallback flags and the
`last duration` / `last PASS duration` columns (plan K10; red-team RT-11 rows)."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
from test_harness_monitor_rows import _ctx, _rows, NOW, mf  # noqa: E402
from test_harness_monitor_lastpass import _rec, _add, _edit_entry, _val  # noqa: E402

START = NOW - 3600.0
T = NOW - 300.0


def _verify_only(td, ids):
    """`validation-status.verify.json` entries with no pending record: verify.json-only pending rows."""
    p = td / 'validation-status.verify.json'
    d = json.loads(p.read_text(encoding='utf-8'))
    d['taxonomy'] = {'g': {'s': [dict(id=i, state='fresh', last_outcome='PASS') for i in ids]}}
    p.write_text(json.dumps(d), encoding='utf-8')


def _setup(tmp_path, runs=(), pend=(), hist=(), verify=()):
    ctx = _ctx(tmp_path)
    td = ctx.task_dir
    if runs:
        _add(td, 'validation-runs.jsonl', list(runs))
    if pend:
        _add(td, 'validation-pending.jsonl', list(pend))
    if hist:
        _add(td, 'validation-pending-history.jsonl', list(hist))
    if verify:
        _verify_only(td, verify)
    return td


PASS5 = [_rec('C05', 'PASS', START + 100, duration_s=5)]

# name: (runs, pending, history, verify-only ids, expected (last_pass_s, last_pass_committed))
PEND_PASS = {
    'pass-then-newer-fail': ([], [_rec('C05', 'PASS', T, duration_s=10), _rec('C05', 'FAIL', T + 10, duration_s=20)],
                             [], (), (10, False)),
    'two-pass-newest': ([], [_rec('C05', 'PASS', T, duration_s=10), _rec('C05', 'PASS', T + 5, duration_s=12)],
                        [], (), (12, False)),
    'at_base-pass-ignored': (PASS5, [_rec('C05', 'FAIL', T, duration_s=20),
                                     _rec('C05', 'PASS', T + 5, duration_s=30, at_base=True)], [], (), (5, True)),
    'history-pass-ignored': (PASS5, [_rec('C05', 'FAIL', T, duration_s=20)],
                             [_rec('C05', 'PASS', T + 5, duration_s=555)], (), (5, True)),
    'no-pending-pass-committed-fallback': (PASS5, [], [], ('C05',), (5, True)),
    'neither': ([], [], [], ('C05',), (None, None)),
}


@pytest.mark.parametrize('name', sorted(PEND_PASS))
def test_pending_last_pass(tmp_path, name):
    runs, pend, hist, verify, (val, flag) = PEND_PASS[name]
    _setup(tmp_path, runs, pend, hist, verify)
    row = _rows(_val(tmp_path)['pending']['rows'])['C05']
    assert row['last_pass_s'] == val
    if flag is not None:
        assert row['last_pass_committed'] is flag


def _committed(tmp_path):
    return _rows(_val(tmp_path)['committed']['rows'])


def _credited(td, runs=(), pend=(), hist=()):
    _add(td, 'validation-runs.jsonl', list(runs))
    _add(td, 'validation-pending.jsonl', list(pend))
    if hist:
        _add(td, 'validation-pending-history.jsonl', list(hist))
    _edit_entry(td, 'C03', state='fresh', last_outcome='PASS', from_pending=True, last_run_at=mf._iso(T))


# name: (runs, pending, history, entry edits {id: kw}, expected {id: last_dur_s})
COMMITTED_DUR = {
    'fixture-baseline': ([], [], [], {}, {'C01': 5, 'C02': 14, 'C03': None, 'C06': None}),
    'fail-at-last-run': ([_rec('C05', 'PASS', START + 100, duration_s=5), _rec('C05', 'FAIL', START + 200, duration_s=7)],
                         [], [], {}, {'C05': 7}),
    'inconclusive-counts': ([_rec('C06', 'INCONCLUSIVE', START + 100, duration_s=8)], [], [], {}, {'C06': 8}),
    'at_base-newer-ignored': ([_rec('C02', 'FAIL', NOW - 10, duration_s=99, at_base=True)], [], [], {}, {'C02': 14}),
    'non-number': ([_rec('C05', 'PASS', START + 100, duration_s='x'), _rec('C06', 'FAIL', START + 100, duration_s=True)],
                   [], [], {}, {'C05': None, 'C06': None}),
    'tie-newest-in-file': ([_rec('C05', 'PASS', NOW - 100, duration_s=5.1), _rec('C05', 'PASS', NOW - 100, duration_s=5.2)],
                           [], [], {}, {'C05': 5.2}),
    # RT-11 promoted-in-both: the same record is in validation-runs.jsonl and (still / already) in the pending files
    'promoted-in-both-history': ([_rec('C03', 'PASS', T, duration_s=6.2, promoted_at=mf._iso(T + 20))], [],
                                 [_rec('C03', 'PASS', T, duration_s=6.0)], {'C03': dict(
                                     state='fresh', last_outcome='PASS', from_pending=True, last_run_at=mf._iso(T))},
                                 {'C03': 6.2}),
    'promoted-in-both-pending': ([_rec('C03', 'PASS', T, duration_s=6.2, promoted_at=mf._iso(T + 20))],
                                 [_rec('C03', 'PASS', T, duration_s=6.0)], [], {'C03': dict(
                                     state='fresh', last_outcome='PASS', from_pending=True, last_run_at=mf._iso(T))},
                                 {'C03': 6.2}),
    'from-pending-credited': ([_rec('C03', 'PASS', T - 100, duration_s=3.0)],
                              [_rec('C03', 'PASS', T, duration_s=6.2), _rec('C03', 'PASS', T + 10, duration_s=999)],
                              [], {'C03': dict(state='fresh', last_outcome='PASS', from_pending=True,
                                               last_run_at=mf._iso(T))}, {'C03': 6.2}),
    # RT-11 no-last-run-at: no entry last_run_at and no runs-file record (C05 / C06), or last_run_at with no record
    'no-last-run-at': ([], [], [], {}, {'C05': None, 'C06': None}),
    'last-run-at-without-record': ([], [], [], {'C06': dict(last_run_at=mf._iso(START + 50))}, {'C06': None}),
}


@pytest.mark.parametrize('name', sorted(COMMITTED_DUR))
def test_committed_last_dur(tmp_path, name):
    runs, pend, hist, edits, want = COMMITTED_DUR[name]
    td = _setup(tmp_path, runs, pend, hist)
    for cid, kw in edits.items():
        _edit_entry(td, cid, **kw)
    rows = _committed(tmp_path)
    for cid, dur in want.items():
        assert rows[cid]['last_dur_s'] == dur, (cid, rows[cid]['last_dur_s'])
        assert rows[cid]['last_dur_committed'] is False and rows[cid]['last_pass_committed'] is False
    if name == 'fail-at-last-run':
        assert rows['C05']['last_pass_s'] == 5  # last PASS duration keeps the PASS time next to the failing run


def test_committed_last_dur_without_status_file(tmp_path):
    """No validation-status.json: committed table absent, pending rows still build with no committed fallback."""
    td = _setup(tmp_path, pend=[_rec('C05', 'FAIL', T, duration_s=20)])
    (td / 'validation-status.json').unlink()
    val = _val(tmp_path)
    assert val['committed']['present'] is False
    row = _rows(val['pending']['rows'])['C05']
    assert row['last_dur_s'] == 20 and row['last_dur_committed'] is False
    assert row['last_pass_s'] is None and row['last_pass_committed'] is True


# name: (runs, pending, verify-only ids, expected {id: (last_dur_s, last_dur_committed)})
PEND_DUR = {
    'newest-any-outcome': ([], [_rec('C05', 'PASS', T, duration_s=10), _rec('C05', 'FAIL', T + 10, duration_s=20)],
                           (), {'C05': (20, False)}),
    'at_base-ignored': ([], [_rec('C05', 'FAIL', T, duration_s=20), _rec('C05', 'FAIL', T + 9, duration_s=99, at_base=True)],
                        (), {'C05': (20, False)}),
    'no-pending-record-committed-fallback': ([], [], ('C01', 'C05'), {'C01': (5, True), 'C05': (None, True)}),
    # RT-11 pending-dur-missing: the pending record exists but has no usable duration -> None, never the committed value
    'pending-dur-missing': (PASS5, [_rec('C05', 'PASS', T)], (), {'C05': (None, False)}),
    'pending-dur-bool': (PASS5, [_rec('C05', 'FAIL', T, duration_s=True)], (), {'C05': (None, False)}),
}


@pytest.mark.parametrize('name', sorted(PEND_DUR))
def test_pending_last_dur(tmp_path, name):
    runs, pend, verify, want = PEND_DUR[name]
    _setup(tmp_path, runs, pend, verify=verify)
    rows = _rows(_val(tmp_path)['pending']['rows'])
    for cid, (dur, flag) in want.items():
        assert rows[cid]['last_dur_s'] == dur, (cid, rows[cid]['last_dur_s'])
        assert rows[cid]['last_dur_committed'] is flag
    if name == 'pending-dur-missing':
        assert rows['C05']['last_pass_s'] is None and rows['C05']['last_pass_committed'] is False


@pytest.mark.heavy
def test_val_duration_columns_rendered():
    import shutil
    import subprocess
    from test_harness_monitor_page import _COST_STUB, PAGE, _cost_snap
    from test_harness_monitor_uncommitted import _RENDER
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')

    def row(i, **kw):
        return dict(dict(id=i, title='t' + i, tier='smoke', type='harness', status='pass', new=False, running=False,
                         fix_count=0, run_count=1, last_run_at=1.0, passes=1, passes_needed=1, last_commit='abc1234',
                         last_on_base=False, dirty=False, uncommitted=None, base_runs=0, run_by=None,
                         last_pass_s=None, last_dur_s=None, last_pass_committed=False, last_dur_committed=False), **kw)
    snap = json.loads(_cost_snap('telemetry'))
    snap['validation'] = dict(
        running_case=None, sweep_running=False,
        committed=dict(present=True, rows=[row('V09', last_dur_s=12.5, last_pass_s=125.3), row('V08', last_dur_s=3),
                                           row('V07')]),
        pending=dict(present=True, valid=True, valid_why='',
                     rows=[row('V01', dirty=True, uncommitted='code edited', run_by='implement', last_dur_s=7,
                               last_pass_s=6.5),
                           row('V02', dirty=True, last_dur_s=40, last_pass_s=5, last_dur_committed=True,
                               last_pass_committed=True),
                           row('V03', dirty=True)]))
    script = _RENDER % _COST_STUB.split('const out=[];')[0]
    r = subprocess.run([node, '-e', script, str(PAGE), json.dumps(snap)], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    # HOOK-CHANGE-TRIAGE 2026-12-19 test edit: expected headers lacked the rendered `box` column and the new last
    # `signals` column (before `run by`); duration cells shift by one; verdict: TEST-WRONG
    head = ['id', 'title', 'tier', 'type', 'status', 'passes', 'fixes', 'reruns', 'last run', 'box', 'last duration',
            'last PASS duration', 'accept', 'signals']
    # HOOK-CHANGE-TRIAGE 2026-12-20 test edit: the new `accept` column sits between `last PASS duration` and `signals`;
    # duration cells shift by one; verdict: TEST-WRONG
    assert d['vc']['th'] == head
    assert d['vp']['th'] == head + ['run by']
    vc = {x['cells'][0]: x['cells'] for x in d['vc']['rows']}
    assert vc['V09'][-4:-2] == ['12.5s', '125.3s']
    assert vc['V08'][-4:-2] == ['3s', '-']
    assert vc['V07'][-4:-2] == ['-', '-']
    assert not any('(committed)' in c for cells in vc.values() for c in cells)
    vp = {x['cells'][0]: x['cells'] for x in d['vp']['rows']}
    assert vp['V01'][-5:-3] == ['7s', '6.5s']
    assert vp['V02'][-5:-3] == ['40s (committed)', '5s (committed)']
    assert vp['V03'][-5:-3] == ['-', '-']
    assert 'last duration' in d['lvc'] and 'last PASS duration' in d['lvc']
    assert 'last duration' in d['lvp'] and 'last PASS duration' in d['lvp']
    assert 'validation-pending.jsonl' in d['lvp'] and '(committed)' in d['lvp']
