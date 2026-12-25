# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`accept` (both validation tables): accept data of the newest non-at_base record that carries any."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
from test_harness_monitor_rows import _ctx, _args, _rows, NOW, mf  # noqa: E402

PA = 'PERF_ACCEPT accept_len=3.31 basis_accept_len=4.35 width=8 drafted=1200 accepted=397'
MTP = 'PERF_MTP drafted=1200 accepted=397 accept_rate=0.331'


def _rec(case, outcome, ts, **kw):
    return dict(case=case, outcome=outcome, commit='abc123', tier='smoke', machine='local', tree='t',
                timestamp=mf._iso(ts), **kw)


def _add(td, name, recs):
    with open(td / name, 'a', encoding='utf-8') as f:
        for r in recs:
            f.write(json.dumps(r) + '\n')


def _val(tmp_path):
    return collect.validation_rows(collect.load_ctx(_args(tmp_path)))


def test_accept_committed_rows(tmp_path):
    td = _ctx(tmp_path).task_dir
    _add(td, 'validation-runs.jsonl', [
        _rec('C01', 'PASS', NOW - 5, evidence=[PA], artifact='runs/C01-spec.log'),
        _rec('C02', 'PASS', NOW - 5, evidence=[MTP]),
        _rec('C03', 'PASS', NOW - 5, evidence=['no accept here']),
        _rec('C05', 'PASS', NOW - 5, evidence=[PA], at_base=True)])
    rows = _rows(_val(tmp_path)['committed']['rows'])
    a = rows['C01']['accept']
    assert (a['accept_len'], a['drafted'], a['accepted'], a['source'], a['log']) == \
        (3.31, 1200, 397, 'PERF_ACCEPT', 'C01-spec.log') and abs(a['rate'] - 397 / 1200) < 1e-9  # no accept_rate key: rate = accepted/drafted
    b = rows['C02']['accept']  # PERF_MTP only: no accept_len, counters and rate present
    assert b['accept_len'] is None and b['source'] == 'PERF_MTP' and (b['drafted'], b['accepted']) == (1200, 397)
    assert rows['C03']['accept'] is None  # a record without accept data
    assert rows['C05']['accept'] is None  # at_base-only
    assert rows['C06']['accept'] is None  # no record at all
    assert not any(r['accept_committed'] for r in rows.values())


def test_accept_newest_record_with_data_wins(tmp_path):
    td = _ctx(tmp_path).task_dir
    old = 'PERF_ACCEPT accept_len=2.00 drafted=100 accepted=50'
    _add(td, 'validation-runs.jsonl', [_rec('C01', 'PASS', NOW - 20, evidence=[old]),
                                       _rec('C01', 'PASS', NOW - 10, evidence=[PA]),
                                       _rec('C01', 'FAIL', NOW - 5, evidence=['boom'])])
    assert _rows(_val(tmp_path)['committed']['rows'])['C01']['accept']['accept_len'] == 3.31


def test_accept_uncommitted_rows_and_fallback(tmp_path):
    td = _ctx(tmp_path).task_dir
    _add(td, 'validation-runs.jsonl', [_rec('C01', 'PASS', NOW - 50, evidence=[PA])])
    _add(td, 'validation-pending.jsonl', [
        _rec('C06', 'PASS', NOW - 5, evidence=['V21 ROUND accept_len=3.00 drafted=900 accepted=300']),
        _rec('C01', 'PASS', NOW - 5, evidence=['nothing'])])
    val = _val(tmp_path)
    prow = _rows(val['pending']['rows'])
    assert prow['C06']['accept']['accept_len'] == 3.0 and prow['C06']['accept']['source'] == 'ROUND'
    assert prow['C06']['accept_committed'] is False
    # a pending record without accept data falls back to the committed row's value, flagged
    assert prow['C01']['accept']['accept_len'] == 3.31 and prow['C01']['accept_committed'] is True
    # the committed table never reads the pending record
    assert _rows(val['committed']['rows'])['C06']['accept'] is None


@pytest.mark.heavy
def test_accept_column_rendered():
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
                         last_on_base=False, dirty=False, uncommitted=None, base_runs=0, run_by=None), **kw)
    snap = json.loads(_cost_snap('telemetry'))
    full = dict(accept_len=3.31, rate=0.331, drafted=1200, accepted=397, source='PERF_ACCEPT', log='a.log')
    snap['validation'] = dict(
        running_case=None, sweep_running=False,
        committed=dict(present=True, rows=[row('V09', accept=full), row('V08', accept=None), row('V07')]),
        pending=dict(present=True, valid=True, valid_why='',
                     rows=[row('V01', dirty=True, accept=full, accept_committed=True)]))
    script = _RENDER % _COST_STUB.split('const out=[];')[0]
    r = subprocess.run([node, '-e', script, str(PAGE), json.dumps(snap)], capture_output=True, text=True,
                       encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    i = d['vc']['th'].index('accept')
    assert d['vc']['th'][i - 1] == 'last PASS duration'
    vc = {x['cells'][0]: x['cells'] for x in d['vc']['rows']}
    assert vc['V09'][i] == '3.31 (33.1%, 397/1200)'
    assert vc['V08'][i] == '-' and vc['V07'][i] == '-'
    vp = {x['cells'][0]: x['cells'] for x in d['vp']['rows']}
    assert vp['V01'][i] == '3.31 (33.1%, 397/1200) (committed)'
    assert 'accept' in d['lvc'] and 'accept' in d['lvp']
