# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Pending-table `uncommitted` reason from the newest non-at_base record's pending_reason (plan C1 / C6)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
from test_harness_monitor_newest import _args, mf, NOW  # noqa: E402

TESTSET = """cases:
  - id: V01
    title: a
    tier: smoke
    new: false
  - id: V02
    title: b
    tier: smoke
    new: false
  - id: V03
    title: c
    tier: smoke
    new: false
"""


def _rows(tmp_path, pending):
    mf.build(tmp_path, 'debugging', NOW)
    td = collect.load_ctx(_args(tmp_path)).task_dir
    for p in td.glob('validation-*'):
        p.unlink()
    (td / 'validation-testset.yaml').write_text(TESTSET, encoding='utf-8')
    (td / 'validation-pending.jsonl').write_text(
        ''.join(json.dumps(dict(commit='abc125', outcome='PASS', tier='smoke', machine='local',
                                timestamp='2026-10-16T10:%02d:00+00:00' % i, **r)) + '\n'
                for i, r in enumerate(pending)), encoding='utf-8')
    out = collect.validation_rows(collect.load_ctx(_args(tmp_path)))
    return {r['id']: r for r in out['pending']['rows']}, out


def test_driver_reason(tmp_path):
    rows, out = _rows(tmp_path, [dict(case='V01', pending_reason=['driver'])])
    assert rows['V01']['uncommitted'] == 'driver edited'
    assert all(r['uncommitted'] is None for r in out['committed']['rows'])


def test_def_and_code_reasons(tmp_path):
    rows, _ = _rows(tmp_path, [dict(case='V01', pending_reason=['def']),
                               dict(case='V02', pending_reason=['driver', 'code', 'def'])])
    assert rows['V01']['uncommitted'] == 'testset edited'
    assert rows['V02']['uncommitted'] == 'code edited, driver edited, testset edited'


def test_legacy_reason(tmp_path):
    rows, _ = _rows(tmp_path, [dict(case='V03'), dict(case='V01', pending_reason=['driver']),
                               dict(case='V01', pending_reason=['code'])])
    assert rows['V03']['uncommitted'] == 'code edited'
    assert rows['V01']['uncommitted'] == 'code edited'  # newest record wins


# ---- WP4 (C-RUNBY): who recorded each pending run -------------------------------------------------------------
import dataclasses  # noqa: E402
import pytest  # noqa: E402

T0 = collect._its('2026-10-16T10:00:00+00:00')
VS = 'python .laiath/scripts/validation_status.py run '
_TASK = '.laiath/tasks/<task>'


def _agent(ctx, aid, typ, calls):
    base = ctx.run.agents['adbg1']
    return dataclasses.replace(base, aid=aid, type=typ, seq=[(t, 'Bash', dict(command=c), 'm%d' % i)
                                                              for i, (t, c) in enumerate(calls)], tu={}, results={})


def _by(tmp_path, records, agents, no_run=False):
    """agents: [(aid, type, [(offset_s from T0, cmd)])]; record i is stamped T0 + 60*i s by _rows."""
    _rows(tmp_path, records)
    ctx = collect.load_ctx(_args(tmp_path))
    task = ctx.task_dir.name
    if no_run:
        ctx.run = None
    else:
        for aid, typ, calls in agents:
            ctx.run.agents[aid] = _agent(ctx, aid, typ, [(None if o is None else T0 + o, c.replace('<task>', task))
                                                         for o, c in calls])
    out = collect.validation_rows(ctx)
    assert all(r['run_by'] is None for r in out['committed']['rows'])
    return {r['id']: r['run_by'] for r in out['pending']['rows']}


def _r(*cs):
    return [dict(case=c) for c in cs]


CASES = {
    # row: (records, agents, expected); record 0 is at offset 0, record 1 at +60
    'implement_named': (_r('V01'), [('a1', 'implement', [(-30, VS + _TASK + ' V01')])], {'V01': 'implement'}),
    'runner_sweep': (_r('V01'), [('a1', 'runner', [(-30, VS + _TASK + ' --tier smoke')])], {'V01': 'runner'}),
    'debug_named': (_r('V01'), [('a1', 'debug', [(-30, VS + _TASK + ' V01')])], {'V01': 'debug'}),
    'latest_wins': (_r('V01'), [('a1', 'implement', [(-90, VS + _TASK + ' V01')]),
                                ('a2', 'runner', [(-30, VS + _TASK + ' --tier smoke')])], {'V01': 'runner'}),
    'other_case_named': (_r('V01'), [('a2', 'runner', [(-90, VS + _TASK + ' --tier smoke')]),
                                     ('a1', 'implement', [(-30, VS + _TASK + ' V02')])], {'V01': 'runner'}),
    'after_record': (_r('V01'), [('a1', 'implement', [(30, VS + _TASK + ' V01')])], {'V01': None}),
    'no_call': (_r('V01'), [], {'V01': None}),
    'chained': (_r('V01', 'V02'), [('a2', 'runner', [(-200, VS + _TASK + ' --tier smoke')]),
                                   ('a1', 'implement', [(-100, VS + _TASK + ' V01 && ' + VS + _TASK + ' V02'),
                                                        (-90, VS + _TASK + ' V01; ' + VS + _TASK + ' V02')])],
                {'V01': 'implement', 'V02': 'implement'}),
    'loop_var': (_r('V01', 'V02'), [('a2', 'runner', [(-200, VS + _TASK + ' --tier smoke')]),
                                    ('a1', 'implement', [(-100, 'for c in V01 V02; do ' + VS + _TASK + ' $c; done')])],
                 {'V01': 'implement', 'V02': 'implement'}),
    'other_task': (_r('V01'), [('a1', 'implement', [(-90, VS + _TASK + ' V01')]),
                               ('a2', 'runner', [(-30, VS + '.laiath/tasks/other-task --tier smoke')])],
                   {'V01': 'implement'}),
    'undated_call': (_r('V01'), [('a1', 'implement', [(None, VS + _TASK + ' V01')])], {'V01': None}),
    'at_base_dropped': (_r('V01'), [('a1', 'runner', [(-30, VS + _TASK + ' V01 --at-base')])], {'V01': None}),
}


@pytest.mark.parametrize('row', list(CASES) + ['no_run', 'undated_record'])
def test_pending_run_by(tmp_path, row):
    if row == 'no_run':
        assert _by(tmp_path, _r('V01'), [], no_run=True) == {'V01': None}
    elif row == 'undated_record':
        _rows(tmp_path, [])
        ctx = collect.load_ctx(_args(tmp_path))
        rec = dict(commit='abc125', outcome='PASS', tier='smoke', machine='local', case='V01')
        (ctx.task_dir / 'validation-pending.jsonl').write_text(json.dumps(rec) + '\n', encoding='utf-8')
        ctx.run.agents['a1'] = _agent(ctx, 'a1', 'implement', [(T0, VS + ctx.task_dir.name + ' V01')])
        out = collect.validation_rows(ctx)
        assert [r['run_by'] for r in out['pending']['rows'] if r['id'] == 'V01'] == [None]
    else:
        recs, agents, want = CASES[row]
        assert _by(tmp_path, recs, agents) == want


_RENDER = r"""
%s
N.prototype.insertBefore=function(c,r){this.children.unshift(c);return c;};N.prototype.dataset=null;Object.defineProperty(N.prototype,'dataset',{get(){return this._ds||(this._ds={});}});
const ids={};['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','leg-vp','vpies','t-vc','t-vp','t-prob','t-ag','dg'].forEach(i=>ids[i]=new N('div'));
ids.snapshot={textContent:process.argv[2]};
vm.runInNewContext(js,{document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
 createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:{},
 fetch:()=>new Promise(()=>{}),setInterval:()=>0,Date,JSON,Math,Number,String,isNaN,Object});
function tab(id){const th=[],rows=[];walk(ids[id],n=>{if(n.tag==='th')th.push(n.textContent);
  if(n.tag==='tr'&&n.children[0]&&n.children[0].tag==='td')rows.push({cells:n.children.map(c=>c.textContent),cls:n.className});});
  return {th,rows};}
const caps=[];walk(ids.vpies,n=>{if(n.className==='pie-cap')caps.push(n.textContent);});
console.log(JSON.stringify({vp:tab('t-vp'),vc:tab('t-vc'),lvp:ids['leg-vp'].textContent,lvc:ids['leg-vc'].textContent,caps,hdr:ids.hdr.textContent}));
"""


def test_run_by_rendered():
    import shutil
    import subprocess
    from test_harness_monitor_page import _COST_STUB, PAGE, _cost_snap
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')

    def row(i, by):
        return dict(id=i, title='t' + i, tier='smoke', type='harness', status='pass', new=False, running=False,
                    fix_count=0, run_count=1, last_run_at=1.0, passes=1, passes_needed=1, last_commit='abc1234',
                    last_on_base=False, dirty=True, uncommitted='code edited', base_runs=0, run_by=by)
    snap = json.loads(_cost_snap('telemetry'))
    snap['validation'] = dict(running_case=None, sweep_running=False,
                              committed=dict(present=True, rows=[dict(row('V09', None), dirty=False)]),
                              pending=dict(present=True, valid=True, valid_why='',
                                           rows=[row('V01', 'implement'), row('V02', 'implement'), row('V03', 'runner')]))
    script = _RENDER % _COST_STUB.split('const out=[];')[0]
    r = subprocess.run([node, '-e', script, str(PAGE), json.dumps(snap)], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert 'run by' in d['vp']['th'], d['hdr']
    assert 'run by' not in d['vc']['th']
    by_id = {x['cells'][0]: x for x in d['vp']['rows']}
    assert 'implement self-test (dry run)' in by_id['V01']['cells'] and 'selftest' in by_id['V01']['cls']
    assert 'runner' in by_id['V03']['cells'] and 'selftest' not in by_id['V03']['cls']
    assert 'implement self-test' not in ' '.join(by_id['V03']['cells'])
    assert 'self-test' in d['lvp'] and 'SKIP-FRESH' in d['lvp'] and 'self-test' not in d['lvc']
    assert any('2 implement self-test' in c for c in d['caps']), d['caps']
