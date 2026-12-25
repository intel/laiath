# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Per-case run signals (radix hit, spec accept, batch max) of the Validation tables: `case_signals` parse rules,
`_case_signals_for` file lookup + cache, row wiring in both tables, and the `signals` column."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
from test_harness_monitor_rows import _ctx, _args, _rows, NOW, mf  # noqa: E402
from test_harness_monitor_lastpass import _rec, _add, _edit_entry, _val  # noqa: E402

REQ = 'ME_CONC_REQ tag=T06 idx=%d prompt_tokens=6466 cached_tokens=5632'
CONC = ('ME_CONC mode=%s n=4 rows=4 equal=4 ties=0 diff=0 max_margin=0.0000 max_batch=%d ar_batch=%d spec_batch=%d '
        'solo=%d')
HIST = 'ME_CONC_ACCEPT_HIST a0=14 a1=10 a2=15 a3=10 a4=7 a5=6 a6=2 a7=5'
T06 = '\n'.join([REQ % i for i in range(4)] + [CONC % ('radix', 4, 0, 4, 0)]) + '\n'
T05 = '\n'.join([HIST, CONC % ('spec', 4, 0, 4, 0)]) + '\n'
V13C = '\n'.join(['INKLING2-RADIX route=%s reason=x matched=%d prompt_len=120' % (('hit', 100) if i < 8 else ('cold', 0))
                 for i in range(13)]) + '\n'


# ---------------------------------------------------------------------------- U-parse

def test_parse_t06_radix_and_batch():
    s = collect.case_signals(T06)
    assert s['radix'] == dict(hit=4, of=4, unit='req', tok_pct=87, line=REQ % 0)
    assert s['spec'] is None
    assert s['batch']['max'] == 4 and s['batch']['kind'] == 'spec' and s['batch']['solo'] == 0


def test_parse_t05_accept_hist():
    s = collect.case_signals(T05)
    assert (s['spec']['mean'], s['spec']['draft'], s['spec']['pct'], s['spec']['rounds']) == (2.5, 7, 36, 69)
    assert s['spec']['line'] == HIST and s['radix'] is None


def test_parse_v13c_routes():
    s = collect.case_signals(V13C)
    assert (s['radix']['hit'], s['radix']['of'], s['radix']['unit'], s['radix']['tok_pct']) == (8, 13, 'route', None)
    assert s['radix']['line'].startswith('INKLING2-RADIX route=hit')
    assert s['batch'] is None and s['spec'] is None


def test_parse_batch_kinds():
    assert collect.case_signals(CONC % ('ar', 2, 2, 0, 4))['batch'] == dict(
        max=2, kind='ar', solo=4, line=CONC % ('ar', 2, 2, 0, 4))
    assert collect.case_signals(CONC % ('m', 4, 1, 3, 0))['batch']['kind'] == 'ar+spec'
    z = collect.case_signals(CONC % ('ar', 0, 0, 0, 4))
    assert z['batch']['max'] == 0 and z['batch']['kind'] is None


def test_parse_engine_batch_lines_when_no_summary():
    s = collect.case_signals('INKLING2-BATCH step n=2\nINKLING2-BATCH step n=3\nINKLING2-SPEC-BATCH n=4 accepted=1,2\n')
    assert s['batch']['max'] == 3 and s['batch']['kind'] == 'ar'
    s = collect.case_signals('INKLING2-SPEC-BATCH n=4 accepted=1,2\nINKLING2-SPEC-BATCH n=2 accepted=1\n')
    assert s['batch']['max'] == 4 and s['batch']['kind'] == 'spec' and s['spec'] is None
    s = collect.case_signals('INKLING2-SPEC round=1 drafted=7 accepted=3\nINKLING2-SPEC round=2 drafted=7 accepted=2\n')
    assert (s['spec']['mean'], s['spec']['draft'], s['spec']['rounds'], s['spec']['pct']) == (2.5, 7, 2, 36)
    # lines disagreeing on drafted give no spec value
    assert collect.case_signals('INKLING2-SPEC round=1 drafted=7 accepted=3\nINKLING2-SPEC round=2 drafted=5 '
                                'accepted=2\n') is None


def test_parse_ansi_and_crlf():
    text = '\x1b[32m' + (REQ % 0) + '\x1b[0m\r\n' + (REQ % 1) + '\r\n' + CONC % ('radix', 4, 0, 4, 0) + '\r\n'
    s = collect.case_signals(text)
    assert s['radix']['of'] == 2 and s['batch']['max'] == 4


def test_parse_marker_mid_line_does_not_count():
    # positive control: the same marker at line start counts
    assert collect.case_signals('720 | pub(crate) struct x ' + (REQ % 0) + '\n') is None
    assert collect.case_signals('    ' + (CONC % ('radix', 4, 0, 4, 0)) + '\n') is None
    assert collect.case_signals((REQ % 0) + '\n')['radix']['of'] == 1


def test_parse_none_cases():
    assert collect.case_signals('') is None
    assert collect.case_signals('nothing to see\n') is None
    assert collect.case_signals('ME_CONC_ACCEPT_HIST a0=0 a1=0 a2=0\n') is None  # zero rounds
    assert collect.case_signals('ME_CONC FAIL radix: cached_tokens 0\n') is None
    # ME_CONC_RERUN lines are not requests
    assert collect.case_signals('ME_CONC_RERUN tag=x idx=0 prompt_tokens=10 cached_tokens=5\n') is None


def test_parse_no_cached_tokens_is_zero_hits_not_missing():
    s = collect.case_signals('ME_CONC_REQ tag=t idx=0 prompt_tokens=100 cached_tokens=0\n')
    assert (s['radix']['hit'], s['radix']['of'], s['radix']['tok_pct']) == (0, 1, 0)


# ---------------------------------------------------------------------------- U-row

def _log(tmp_path, name, text):
    p = tmp_path / 'logs' / name
    p.parent.mkdir(exist_ok=True)
    p.write_text(text, encoding='utf-8')
    return p


def _two_ids(td):
    """Two committed case ids; also listed in the verify (uncommitted) table, so the pending table has a row for each
    (the fixture's verify.json has no entries, and a pending row exists only for a verify entry or a pending record)."""
    st = json.loads((td / 'validation-status.json').read_text(encoding='utf-8'))
    ids = [str(e['id']) for e in collect._entries(st) if e.get('id') is not None]
    assert len(ids) >= 2
    a, b = ids[0], ids[1]
    (td / 'validation-status.verify.json').write_text(
        json.dumps({'taxonomy': {'g': {'x': [{'id': a}, {'id': b}]}}}), encoding='utf-8')
    return a, b


def test_row_committed_signals_from_artifact(tmp_path):
    td = _ctx(tmp_path).task_dir
    a, b = _two_ids(td)
    T = NOW - 300
    log = _log(tmp_path, 'T06-1.log', T06)
    _add(td, 'validation-runs.jsonl', [_rec(a, 'PASS', T, duration_s=9, artifact=str(log))])
    _edit_entry(td, a, last_run_at=mf._iso(T))
    rows = _rows(_val(tmp_path)['committed']['rows'])
    sg = rows[a]['signals']
    assert sg['log'] == 'T06-1.log' and sg['committed'] is False
    assert sg['radix']['hit'] == 4 and sg['batch']['max'] == 4 and sg['spec'] is None
    # no artifact on the shown record -> None; a case with no record -> None
    assert rows[b]['signals'] is None


def test_row_artifact_missing_falls_back_to_task_runs_dir(tmp_path):
    td = _ctx(tmp_path).task_dir
    a, _b = _two_ids(td)
    T = NOW - 300
    (td / 'runs').mkdir(exist_ok=True)
    (td / 'runs' / 'T05-9.log').write_text(T05, encoding='utf-8')
    _add(td, 'validation-runs.jsonl', [_rec(a, 'PASS', T, duration_s=9, artifact='C:\\gone\\box\\runs\\T05-9.log')])
    _edit_entry(td, a, last_run_at=mf._iso(T))
    sg = _rows(_val(tmp_path)['committed']['rows'])[a]['signals']
    assert sg['log'] == 'T05-9.log' and sg['spec']['rounds'] == 69
    # positive control: with the file gone the row shows no signals
    (td / 'runs' / 'T05-9.log').write_text('no signal\n', encoding='utf-8')
    assert _rows(_val(tmp_path)['committed']['rows'])[a]['signals'] is None


def test_row_pending_own_record_and_committed_fallback(tmp_path):
    td = _ctx(tmp_path).task_dir
    a, b = _two_ids(td)
    T = NOW - 300
    clog = _log(tmp_path, 'C-committed.log', T06)
    plog = _log(tmp_path, 'P-pending.log', V13C)
    _add(td, 'validation-runs.jsonl', [_rec(a, 'PASS', T, duration_s=9, artifact=str(clog)),
                                       _rec(b, 'PASS', T, duration_s=9, artifact=str(clog))])
    _edit_entry(td, a, last_run_at=mf._iso(T))
    _edit_entry(td, b, last_run_at=mf._iso(T))
    (td / 'validation-pending.jsonl').write_text(
        json.dumps(_rec(a, 'PASS', T + 60, duration_s=4, artifact=str(plog))) + '\n', encoding='utf-8')
    val = _val(tmp_path)
    prow = _rows(val['pending']['rows'])
    assert prow[a]['signals']['log'] == 'P-pending.log' and prow[a]['signals']['committed'] is False
    assert prow[a]['signals']['radix']['unit'] == 'route'
    assert prow[b]['signals']['log'] == 'C-committed.log' and prow[b]['signals']['committed'] is True
    # the cached committed dict is not mutated by the pending copy
    assert _rows(val['committed']['rows'])[b]['signals']['committed'] is False


def test_signals_cache_reads_once(tmp_path, monkeypatch):
    td = tmp_path / 'td'
    td.mkdir()
    log = _log(tmp_path, 'cache-1.log', T06)
    calls = []
    real = collect._read_log
    monkeypatch.setattr(collect, '_read_log', lambda p: calls.append(str(p)) or real(p))
    rec = dict(artifact=str(log))
    first = collect._case_signals_for(rec, td, [])
    second = collect._case_signals_for(rec, td, [])
    assert first == second and first['log'] == 'cache-1.log' and len(calls) == 1
    # positive control: a changed file (size/mtime) is parsed again
    log.write_text(T06 + T05, encoding='utf-8')
    third = collect._case_signals_for(rec, td, [])
    assert len(calls) == 2 and third['spec'] is not None


def test_signals_file_over_cap_is_none(tmp_path, monkeypatch):
    td = tmp_path / 'td'
    td.mkdir()
    log = _log(tmp_path, 'big.log', T06)
    assert collect._case_signals_for(dict(artifact=str(log)), td, []) is not None
    monkeypatch.setattr(collect, '_SIG_MAX_BYTES', 10)
    assert collect._case_signals_for(dict(artifact=str(log)), td, []) is None
    assert collect._case_signals_for(None, td, []) is None
    assert collect._case_signals_for(dict(artifact=None), td, []) is None


def test_last_rec_matches_last_dur(tmp_path):
    td = _ctx(tmp_path).task_dir
    run_recs = collect._rjsonl(td / 'validation-runs.jsonl')
    pend = collect._rjsonl(td / 'validation-pending.jsonl')
    st = json.loads((td / 'validation-status.json').read_text(encoding='utf-8'))
    committed = {str(e['id']): e for e in collect._entries(st) if e.get('id') is not None}
    last = collect._last_run(run_recs)
    recs = collect._last_rec(run_recs, committed, pend, last)
    assert set(recs) == set(committed)
    assert collect._last_dur(run_recs, committed, pend, last) == {
        c: collect._dur_num(r.get('duration_s')) if r else None for c, r in recs.items()}


# ---------------------------------------------------------------------------- U-render

def _render_script():
    from test_harness_monitor_page import _COST_STUB
    from test_harness_monitor_uncommitted import _RENDER
    # also report every signals span's title, keyed by the cell text (no `%` may be added: the template is %-formatted)
    extra = ("const ttl={};walk(ids['t-vc'],n=>{if(n.tag==='span'&&n.attrs.title)ttl[n.textContent]=n.attrs.title;});"
             "walk(ids['t-vp'],n=>{if(n.tag==='span'&&n.attrs.title)ttl[n.textContent]=n.attrs.title;});"
             "console.log(JSON.stringify({ttl,vp:")
    script = _RENDER.replace("console.log(JSON.stringify({vp:", extra, 1)
    assert script != _RENDER
    return script % _COST_STUB.split('const out=[];')[0]


@pytest.mark.heavy
def test_signals_column_rendered():
    import shutil
    import subprocess
    from test_harness_monitor_page import PAGE, _cost_snap
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')

    def row(i, **kw):
        return dict(dict(id=i, title='t' + i, tier='smoke', type='harness', status='pass', new=False, running=False,
                         fix_count=0, run_count=1, last_run_at=1.0, passes=1, passes_needed=1, last_commit='abc1234',
                         last_on_base=False, dirty=False, uncommitted=None, base_runs=0, run_by=None), **kw)
    t06 = collect.case_signals(T06)
    t05 = collect.case_signals(T05)
    v13 = collect.case_signals(V13C)
    none = collect.case_signals(CONC % ('ar', 0, 0, 0, 4))

    def sg(s, log, committed=False):
        return dict(s, log=log, committed=committed)
    snap = json.loads(_cost_snap('telemetry'))
    snap['validation'] = dict(
        running_case=None, sweep_running=False,
        committed=dict(present=True, rows=[row('T06', signals=sg(t06, 'T06-1.log')), row('T05', signals=sg(t05, 'T05.log')),
                                           row('V13c', signals=sg(v13, 'V13c.log')), row('V05c', signals=None),
                                           row('T00', signals=sg(none, 'T00.log')), row('V99')]),
        pending=dict(present=True, valid=True, valid_why='',
                     rows=[row('P1', dirty=True, signals=sg(t06, 'T06-1.log', True)),
                           row('P2', dirty=True, signals=None)]))
    r = subprocess.run([node, '-e', _render_script(), str(PAGE), json.dumps(snap)], capture_output=True, text=True,
                       encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d['vc']['th'][-1] == 'signals' and d['vp']['th'][-2:] == ['signals', 'run by']
    vc = {x['cells'][0]: x['cells'] for x in d['vc']['rows']}
    assert vc['T06'][-1] == 'radix 4/4 87%tok · batch 4 spec'
    assert vc['T05'][-1] == 'acc 2.5/7 (36%) · batch 4 spec'
    assert vc['V13c'][-1] == 'radix 8/13 route'
    assert vc['T00'][-1] == 'batch no'
    assert vc['V05c'][-1] == '-' and vc['V99'][-1] == '-'
    vp = {x['cells'][0]: x['cells'] for x in d['vp']['rows']}
    assert vp['P1'][-2] == 'radix 4/4 87%tok · batch 4 spec (committed)'
    assert vp['P2'][-2] == '-'
    tip = d['ttl']['radix 4/4 87%tok · batch 4 spec']
    assert 'T06-1.log' in tip and REQ % 0 in tip and 'ME_CONC mode=radix' in tip
