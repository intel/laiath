# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Newest-first subtask / validation rows, and problem fields of an in-process teammate debug (no SubagentHandback)."""
import dataclasses
import importlib.util
import json
import shutil
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NOW = 1_800_000_000.0
HM = ROOT / 'scripts'
sys.path.insert(0, str(HM))
import collect  # noqa: E402
import problems  # noqa: E402

spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)


def _args(root):
    return Namespace(home=root / 'home', laiath=root / 'laiath', artifacts=root / 'artifacts', dump=None, work=None,
                     path_map=f'/work/laiath={root / "laiath"},/work/home={root / "home"}', now=NOW, issue=123,
                     build=9, run_url='http://j/9', env='e', model='m', timeout_h='2', cost_limit='50')


def _ctx(tmp_path, scenario='debugging'):
    mf.build(tmp_path, scenario, NOW)
    return collect.load_ctx(_args(tmp_path))


def _iso(t):
    import datetime
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat()


# ---- ordering ----

def test_subtasks_newest_first(tmp_path):
    ctx = _ctx(tmp_path)
    rows = collect.subtask_rows(ctx)['rows']
    assert [r['seq'] for r in rows] == list(range(13, 0, -1))  # seq stays chronological, newest on top
    keys = [collect._its(r['started_at']) or 0 for r in rows]
    # every started row is newer than or as new as the one below it
    started = [k for k in keys if k]
    assert started == sorted(started, reverse=True)


def test_subtasks_created_time_orders_unstarted(tmp_path):
    ctx = _ctx(tmp_path)
    ledger = tmp_path / 'home/.claude/harness_resolve/subtasks_123.json'
    d = json.loads(ledger.read_text(encoding='utf-8'))
    for i, it in enumerate(d['items'].values()):
        it['started_at'] = None
        it['created_at'] = _iso(NOW - 1000 + i)
    d['items']['t12']['created_at'] = _iso(NOW - 5000)
    d['items']['t13']['created_at'] = _iso(NOW - 4000)  # registered last of the two never-started rows
    ledger.write_text(json.dumps(d), encoding='utf-8')
    rows = collect.subtask_rows(collect.load_ctx(_args(tmp_path)))['rows']
    ids = [r['id'] for r in rows if r['id'] in ('t12', 't13')]  # agent-less, ledger started_at null: created_at orders them
    assert ids == ['t13', 't12']
    seqs = {r['id']: r['seq'] for r in rows}
    assert seqs['t13'] > seqs['t12']


def test_validation_newest_first(tmp_path):
    ctx = _ctx(tmp_path)
    entries = [dict(id='C01', state='fresh', last_outcome='PASS', last_run_at=_iso(NOW - 300)),
               dict(id='C02', state='fresh', last_outcome='FAIL', last_run_at=_iso(NOW - 10)),
               dict(id='C03', state='not_run', last_outcome=None),
               dict(id='C10', state='not_run', last_outcome=None),
               dict(id='C04', state='fresh', last_outcome='PASS')]  # no last_run_at: newest runs.jsonl record
    (ctx.task_dir / 'validation-status.json').write_text(
        json.dumps(dict(taxonomy={'b': {'s': entries}})), encoding='utf-8')
    (ctx.task_dir / 'validation-runs.jsonl').write_text(
        json.dumps(dict(case='C04', outcome='PASS', timestamp=_iso(NOW - 100))) + '\n'
        + json.dumps(dict(case='C04', outcome='PASS', at_base=True, timestamp=_iso(NOW))) + '\n', encoding='utf-8')
    (ctx.task_dir / 'validation-status.verify.json').unlink(missing_ok=True)
    (ctx.task_dir / 'validation-pending.jsonl').write_text(
        json.dumps(dict(case='C01', outcome='PASS', timestamp=_iso(NOW - 50))) + '\n'
        + json.dumps(dict(case='C03', outcome='FAIL', timestamp=_iso(NOW - 5))) + '\n', encoding='utf-8')
    val = collect.validation_rows(collect.load_ctx(_args(tmp_path)))
    com = val['committed']['rows']
    # running case C04 on top (scope D24); rest newest run first, never-run last, higher id first
    assert [r['id'] for r in com] == ['C04', 'C02', 'C01', 'C10', 'C03']
    assert com[0]['last_run_at'] == pytest.approx(NOW - 100)  # at_base record ignored
    assert com[-1]['last_run_at'] is None
    pend = val['pending']['rows']
    assert [r['id'] for r in pend] == ['C03', 'C01']
    assert pend[1]['last_run_at'] == pytest.approx(NOW - 50)  # pending record time, not the committed one


# ---- problems: in-process teammate debug ----

TEAM_REPORT = """Flow page fixes are done; nothing committed. Verdict: fixed.

## Debug Report: flow arrows all grey / labels

### Root causes (all under scripts/)
1. Reviews were counted as Code gate (old flow_state.py:92). Fix: `after` compares against the latest start.
2. Labels shrank (old index.html:252). Fix (index.html): every label is 11px.

### Verification
- Full suite green.
"""
FINAL = 'The flow diagram now shows where the run is. The report is in C:/x/tmp/debug-flow-report.md.'


def _teammate(ctx, aid='ateam1', desc='Flow arrows all grey', msgs=(TEAM_REPORT,), final=FINAL):
    """Transcript of an in-process teammate: SendMessage report(s) to the lead, then a plain final text."""
    sd = Path(ctx.layout['subagent_dir'])
    recs = [dict(type='user', message=dict(role='user', content=(
        '<teammate-message teammate_id="team-lead" summary="Flow arrows grey">\n# Debug Agent Task\nfix it\n'
        '</teammate-message>')))]
    for m in msgs:
        recs.append(dict(type='assistant', message=dict(role='assistant', content=[
            dict(type='tool_use', id='tu1', name='SendMessage', input=dict(to='team-lead', message=m))])))
    if final:
        recs.append(dict(type='assistant', message=dict(role='assistant', content=[dict(type='text', text=final)])))
    p = sd / f'agent-{aid}.jsonl'
    p.write_text('\n'.join(json.dumps(r) for r in recs) + '\n', encoding='utf-8')
    base = ctx.run.agents['adbg1']
    return dataclasses.replace(base, aid=aid, desc=desc, seq=[], tu={}, results={}, kind='in_process_teammate',
                               turn_ended=True)


def test_teammate_problem_fields_from_sendmessage(tmp_path):
    ctx = _ctx(tmp_path)
    a = _teammate(ctx)
    p = problems._problem(ctx, 'ateam1', a, set())
    assert p['title'] == 'Flow arrows all grey'
    assert p['state'] == 'fixed' and p['verdict'] == 'fixed'
    assert p['impact'] == 'flow arrows all grey / labels'  # no Observed: line -> the report heading
    assert p['root_cause'] == ('Reviews were counted as Code gate (old flow_state.py:92). '
                               'Labels shrank (old index.html:252).')
    assert p['solution'] == 'after compares against the latest start. every label is 11px.'
    assert p['report'].startswith('Flow page fixes are done') and '## Debug Report' in p['report']
    assert p['report_path'] == 'C:/x/tmp/debug-flow-report.md'


def test_teammate_title_falls_back_and_fields_newest(tmp_path):
    ctx = _ctx(tmp_path)
    later = 'Defect 3 fixed.\n### Fix Applied\n- agent_type() reads spawnedAgentType first\nVerdict: fixed, all green.'
    a = _teammate(ctx, desc='', msgs=(TEAM_REPORT, later), final='')
    p = problems._problem(ctx, 'ateam1', a, set())
    assert p['title'] == 'Flow arrows grey'  # dispatch summary attribute when the meta has no description
    # R = TEAM_REPORT (it has the heading); the later heading-less delta is not mixed in
    assert p['solution'] == 'after compares against the latest start. every label is 11px.'
    assert p['root_cause'].startswith('Reviews were counted')
    assert p['verdict'] == 'fixed' and p['state'] == 'fixed'  # run status: newest verdict
    assert p['report'].startswith('Flow page fixes')
    assert p['report_path'].endswith('agent-ateam1.jsonl')  # no report file named: the transcript


def test_later_heading_report_supplies_every_field(tmp_path):
    ctx = _ctx(tmp_path)
    later = """Second defect done.

## Debug Report: head row wrong

### Root causes
1. The head row read the wrong task dir.

### Fix Applied
- head reads the run task dir

Verdict: fixed."""
    a = _teammate(ctx, msgs=(TEAM_REPORT, later), final='')
    p = problems._problem(ctx, 'ateam1', a, {'L1'})
    assert p['root_cause'] == 'The head row read the wrong task dir.'
    assert p['solution'] == 'head reads the run task dir'
    assert p['impact'] == 'head row wrong'
    assert p['report'].startswith('Second defect done')


def test_headingless_delta_not_mixed_into_solution(tmp_path):
    ctx = _ctx(tmp_path)
    a_msg = """## Debug Report: wrong task

### Root causes
1. The task dir was chosen by mtime.

### Fix Applied
- choose the task dir from the run
"""
    b_msg = """Defect 3 follow-up
- Fix: new agent_type(meta) helper."""
    a = _teammate(ctx, msgs=(a_msg, b_msg), final='')
    p = problems._problem(ctx, 'ateam1', a, set())
    assert p['solution'] == 'choose the task dir from the run'
    assert 'agent_type' not in p['solution'] and p['root_cause'] == 'The task dir was chosen by mtime.'


def test_handback_unchanged_wins_over_messages(tmp_path):
    ctx = _ctx(tmp_path)
    a = _teammate(ctx)
    a.seq.append((1, 'SubagentHandback', {'message': 'nothing useful'}, 'x'))
    p = problems._problem(ctx, 'ateam1', a, set())
    assert p['root_cause'] == '' and p['solution'] == '' and p['state'] == 'open'


# ---- page: problem columns say why a field is empty ----

_STUB = r"""
const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync(process.argv[1],'utf8');
const snap=html.match(/<script id="snapshot" type="application\/json">([\s\S]*?)<\/script>/)[1];
const js=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].pop()[1];
class N{constructor(t){this.tag=t;this.children=[];this.attrs={};this.style={};this._t='';this.className='';}
 appendChild(c){this.children.push(c);return c;} removeChild(c){this.children=this.children.filter(x=>x!==c);}
 querySelectorAll(){return [];} addEventListener(){}
 get firstChild(){return this.children[0]||null;} get lastChild(){return this.children[this.children.length-1]||null;}
 setAttribute(k,v){this.attrs[k]=String(v);} set textContent(v){this._t=String(v);this.children=[];}
 get textContent(){return this._t+this.children.map(c=>c.textContent).join('');}}
const ids={};['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg'].forEach(i=>ids[i]=new N('div'));
ids.snapshot={textContent:snap};
vm.runInNewContext(js,{document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
 createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:{},
 fetch:()=>new Promise(()=>{}),setInterval:()=>0,setTimeout:()=>0,Date,JSON,Math,Number,String,isNaN,Object});
function walk(n,f){f(n);n.children.forEach(c=>walk(c,f));}
function tab(id){const o={th:[],rows:[],details:0};walk(ids[id],n=>{if(n.tag==='th')o.th.push(n.textContent);
 if(n.tag==='details')o.details++;
 if(n.tag==='tr'&&n.children[0]&&n.children[0].tag==='td')o.rows.push(n.children.map(c=>c.textContent));});return o;}
console.log(JSON.stringify({prob:tab('t-prob'),vc:tab('t-vc'),sub:tab('t-sub'),hdr:ids.hdr.textContent}));
"""


def _render(tmp_path, patch):
    """Fixture snapshot (server.py --once), patched, rendered by render_static (the final page), run in node."""
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    root = tmp_path / 'fx'
    mf.build(root, 'debugging', NOW)
    out = tmp_path / 'out'
    subprocess.run([sys.executable, str(HM / 'server.py'), '--home', str(root / 'home'), '--laiath',
                    str(root / 'laiath'), '--artifacts', str(root / 'artifacts'), '--out', str(out), '--once',
                    '--path-map', f'/work/laiath={root / "laiath"},/work/home={root / "home"}'],
                   check=True, timeout=120)
    sp = out / 'snapshot.json'
    snap = json.loads(sp.read_text(encoding='utf-8'))
    patch(snap)
    sp.write_text(json.dumps(snap), encoding='utf-8')
    page = tmp_path / 'final.html'
    subprocess.run([sys.executable, str(HM / 'render_static.py'), '--snapshot', str(sp), '--out', str(page)],
                   check=True, timeout=60)
    r = subprocess.run([node, '-e', _STUB, str(page)], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    return snap, json.loads(r.stdout)


def test_page_problem_columns(tmp_path):
    def patch(snap):
        snap['problems'] = [
            dict(agent_id='a1', state='fixed', verdict='fixed', title='Flow arrows all grey', cases=[], impact='',
                 root_cause='bad edge', solution='', graph=None, report='## Debug Report: x', report_path='C:/r.md'),
            dict(agent_id='a2', state='fixing', verdict='', title='Rows order', cases=[], impact='', root_cause='',
                 solution='', graph=None, report='', report_path=None)]
        snap['debug_graph'] = dict(graphs=[], selected=None, present=False, live=False, path=None, bug=None,
                                   nodes=[], hint=None)
    _s, d = _render(tmp_path, patch)
    p = d['prob']
    assert p['th'] == ['problem / status', 'impact (cases + symptom)', 'root cause', 'solution', 'report', 'graph']
    fixed, fixing = p['rows']
    assert fixed[0] == '#1 fixed\nFlow arrows all grey' and fixed[2] == 'bad edge'
    assert fixed[1] == '(no Observed: line or case id in the report)'
    assert fixed[3] == '(no fix section or NEXT: line in the report)'
    assert 'C:/r.md' in fixed[4] and fixed[5] == 'none (no debug-graph file)'
    assert fixing[0] == '#2 fixing\nRows order' and fixing[1] == fixing[2] == '(debug still running)'
    assert fixing[4] == '(no report text)' and p['details'] == 1


def test_page_rows_newest_first_static(tmp_path):
    snap, d = _render(tmp_path, lambda s: None)
    assert 'last run' in d['vc']['th']
    ids = [r[0] for r in d['vc']['rows']]
    assert ids == [r['id'] for r in snap['validation']['committed']['rows']]  # page keeps the collector order
    seqs = [int(r[0]) for r in d['sub']['rows']]
    assert seqs == sorted(seqs, reverse=True) and seqs[0] == len(seqs)
