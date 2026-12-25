# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Scope-changes ledger section: collector candidate order / counts / fail-soft, and the page half (task 10-21-harness-monitor-refine2 WP9).

Node is required for the page tests (no skips).
"""
import dataclasses
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
INDEX = HM / 'static' / 'index.html'
sys.path.insert(0, str(HM))
sys.path.insert(0, str(HERE))
import test_harness_monitor_fixgaps as fg  # noqa: E402
import render_static  # noqa: E402

collect = fg.collect

_STUB = r"""
const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync(process.argv[1],'utf8');
const snap=html.match(/<script id="snapshot" type="application\/json">([\s\S]*?)<\/script>/)[1];
let js=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].pop()[1];
js=js.replace('window.__monitor={','window.__monitor={render:render,');
class N{constructor(t){this.tag=t;this.children=[];this.attrs={};this.style={};this._t='';this.className='';}
 appendChild(c){this.children.push(c);return c;} removeChild(c){this.children=this.children.filter(x=>x!==c);}
 querySelectorAll(){return [];} addEventListener(){}
 get firstChild(){return this.children[0]||null;} get lastChild(){return this.children[this.children.length-1]||null;}
 setAttribute(k,v){this.attrs[k]=String(v);} set textContent(v){this._t=String(v);this.children=[];}
 get textContent(){return this._t+this.children.map(c=>c.textContent).join('');}}
const ids={};['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg','scope','scopechg'].forEach(i=>ids[i]=new N('div'));
ids['scopechg-fold']=new N('details');ids['scopechg-fold'].open=false;ids['scopechg-h']=new N('h2');
ids.snapshot={textContent:snap};
const win={};
vm.runInNewContext(js,{document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
 createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:win,
 fetch:()=>new Promise(()=>{}),setInterval:()=>0,Date,JSON,Math,Number,String,isNaN,Object,Array});
const out={first:ids.scopechg.textContent};
if(process.argv[2]==='twice'){win.__monitor.render(JSON.parse(snap));out.second=ids.scopechg.textContent;}
const fold=ids['scopechg-fold'];
function find(n,tag){if(n.tag===tag)return n;for(const c of n.children){const r=find(c,tag);if(r)return r;}return null;}
function rowsOf(){const tb=find(ids.scopechg,'tbody');return tb?tb.children.map(tr=>({cls:tr.className,cells:tr.children.map(td=>{const sp=td.children[0];return {cls:td.className,text:td.textContent,title:sp&&sp.title!==undefined?sp.title:null};})})):[];}
out.init={open:fold.open,h:ids['scopechg-h'].textContent,rows:rowsOf()};
if(process.argv[2]==='script'){out.log=[];
 for(const st of JSON.parse(process.argv[3]||'[]')){
  if(st.render!==undefined){const s=JSON.parse(snap);s.scope_changes=st.render;win.__monitor.render(s);out.log.push({open:fold.open,h:ids['scopechg-h'].textContent});}
  else if(st.close){fold.open=false;}
  else if(st.fire){if(fold.ontoggle)fold.ontoggle();}}}
console.log(JSON.stringify(out));
"""

ROW = dict(id='SC1', agent='check', task='t', phase='review', time='2026-10-21T01:00:00Z',
           before='NemotronH rows in batched decode', after='single-path decode', reason='FIX1 moved rows',
           scope_missed='scope stage listed no decode paths', review='pending', evidence=['a.py:10'])


def _doc(*reviews):
    items = [dict(ROW, id='SC%d' % (i + 1), review=r) for i, r in enumerate(reviews)]
    return {'schema': 'laiath.scope-changes/v1', 'task': 't', 'items': items, 'updated_at': 'x'}


def _put(p, doc):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc), encoding='utf-8')
    return p


def _ctx(tmp_path, **kw):
    return dataclasses.replace(fg._ctx(tmp_path / 'fx'), **kw)


def test_scopechg_candidates_order(tmp_path):
    base = _ctx(tmp_path)
    lay = _put(tmp_path / 'a' / 'lay.json', _doc('pending'))
    art = tmp_path / 'art'
    _put(art / 'scope-changes.json', _doc('confirmed', 'confirmed'))
    td = tmp_path / 'td'
    _put(td / 'scope-changes.json', _doc('overturned'))
    home = tmp_path / 'home'
    hr = home / '.claude' / 'harness_resolve'
    old = _put(hr / 'scope-changes_old.json', _doc('pending', 'pending', 'pending'))
    new = _put(hr / 'scope-changes_new.json', _doc('pending', 'pending', 'pending', 'pending'))
    os.utime(old, (1000, 1000))
    os.utime(new, (2000, 2000))
    args = types.SimpleNamespace(home=str(home))

    def sect(mode, layout):
        return collect.scope_changes_section(dataclasses.replace(base, mode=mode, layout=layout, task_dir=td, args=args))

    s = sect('local', {'scope_changes': str(lay), 'artifacts': str(art)})
    assert s['path'] == str(lay) and len(s['rows']) == 1
    s = sect('local', {'artifacts': str(art)})
    assert s['path'] == str(art / 'scope-changes.json') and len(s['rows']) == 2
    s = sect('local', {})
    assert s['path'] == str(td / 'scope-changes.json') and len(s['rows']) == 1
    s = sect('dump', {})  # task_dir is read in every mode: scope_change.py writes only there
    assert s['path'] == str(td / 'scope-changes.json') and len(s['rows']) == 1
    s = collect.scope_changes_section(dataclasses.replace(base, mode='dump', layout={}, task_dir=None, args=args))
    assert s['path'] == str(new) and len(s['rows']) == 4  # no task dir: newest harness_resolve file wins


def test_scopechg_live_mid_run_reads_task_dir(tmp_path):
    """external live mode mid-run: artifacts/ has no scope-changes.json yet (copied only at capture), the ledger is in the task dir."""
    art = tmp_path / 'art'
    art.mkdir()
    td = tmp_path / 'laiath' / '.laiath' / 'tasks' / 't'
    _put(td / 'scope-changes.json', _doc('confirmed', 'confirmed'))
    _put(td / 'subtasks.json', {'items': []})
    ctx = _ctx(tmp_path, mode='live', layout={'artifacts': str(art)}, task_dir=td,
               args=types.SimpleNamespace(home=str(tmp_path / 'home')))
    s = collect.scope_changes_section(ctx)
    assert s['present'] is True and s['path'] == str(td / 'scope-changes.json')
    assert [r['id'] for r in s['rows']] == ['SC1', 'SC2'] and s['counts']['confirmed'] == 2
    assert collect._ledger_cands(ctx, 'subtasks', 'subtasks')[0] is None  # subtasks lookup unchanged: task_dir stays local-only


def test_scopechg_counts(tmp_path):
    td = tmp_path / 'td'
    _put(td / 'scope-changes.json', _doc('pending', 'confirmed', 'confirmed', 'overturned', 'bogus'))
    s = collect.scope_changes_section(_ctx(tmp_path, mode='local', layout={}, task_dir=td))
    assert s['present'] is True
    assert s['counts'] == dict(pending=1, confirmed=2, overturned=1)
    assert len(s['rows']) == 5


def test_scopechg_absent(tmp_path):
    td = tmp_path / 'td'
    td.mkdir()
    ctx = _ctx(tmp_path, mode='local', layout={}, task_dir=td)
    exp = dict(present=False, path=None, rows=[], counts=dict(pending=0, confirmed=0, overturned=0))
    assert collect.scope_changes_section(ctx) == exp
    (td / 'scope-changes.json').write_text('{not json', encoding='utf-8')
    assert collect.scope_changes_section(ctx) == exp
    (td / 'scope-changes.json').write_text(json.dumps({'items': {'a': 1}}), encoding='utf-8')
    assert collect.scope_changes_section(ctx) == exp
    assert collect.build_snapshot(ctx)['scope_changes']['present'] is False


def _node(tmp_path, scope_changes, mode='', steps=None):
    node = shutil.which('node')
    assert node, 'node not on PATH'
    snap = json.loads(json.dumps(collect.build_snapshot(fg._ctx(tmp_path / 'fx')), default=str))
    snap['scope_changes'] = scope_changes
    sp = tmp_path / 's.json'
    sp.write_text(json.dumps(snap), encoding='utf-8')
    page = tmp_path / 'p.html'
    page.write_text(render_static.render_snapshot(sp), encoding='utf-8')
    r = subprocess.run([node, '-e', _STUB, str(page), mode, json.dumps(steps or [])], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    d['page'] = page.read_text(encoding='utf-8')
    return d


def _section(rows, present=True):
    c = dict(pending=0, confirmed=0, overturned=0)
    for r in rows:
        c[r['review']] += 1
    return dict(present=present, path='x', rows=rows, counts=c)


def test_scopechg_collapsed_and_remembered(tmp_path):
    d = _node(tmp_path, _section([ROW]), 'twice')
    html = d['page']
    i = html.index('<details id="scopechg-fold"')
    assert html[i:].startswith('<details id="scopechg-fold"><summary>')  # no open attribute: collapsed by default
    assert '<div id="scopechg"></div></details>' in html[i:]  # re-render clears only the inner div, so the browser keeps the open state
    assert d['second'] == d['first'] and d['first']


def test_scopechg_rows_rendered(tmp_path):
    rows = [ROW, dict(ROW, id='SC2', agent='debug', review='confirmed', before='B2', after='A2', reason='R2')]
    d = _node(tmp_path, _section(rows))
    t = d['first']
    for w in ('check', 'NemotronH rows in batched decode', 'single-path decode', 'FIX1 moved rows', 'pending', 'confirmed',
              'debug', 'B2', 'A2', 'R2', 'a.py:10'):
        assert w in t, w
    assert 'undefined' not in t and '[object Object]' not in t
    e = _node(tmp_path, _section([], present=False))
    assert 'no scope changes recorded' in e['first']


# ---- Scope changes display (task 10-29-harness-monitor-problems-skills WP7: plan K9 / K9b) ----

import re  # noqa: E402

import pytest  # noqa: E402

import harness_sim as hs  # noqa: E402
from test_harness_monitor_sim import snaps  # noqa: E402,F401

NEEDS_CHROME = pytest.mark.skipif(not hs.CHROME.exists(), reason='Chrome not installed')

FMT_TIME_BASE = (
    "function fmtTime(v){if(v===null||v===undefined||v==='')return '-';var d=new Date(typeof v==='number'?v*1000:v);if(isNaN(d.getTime()))return String(v);\n"
    "  function z(n){return (n<10?'0':'')+n;}return z(d.getMonth()+1)+'-'+z(d.getDate())+' '+z(d.getHours())+':'+z(d.getMinutes())+':'+z(d.getSeconds());}")


def _css_rules():
    """[(selector part, body)] of the page <style>, comments stripped (one entry per comma-separated selector)."""
    html = INDEX.read_text(encoding='utf-8')
    css = re.sub(r'/\*.*?\*/', '', html[html.index('<style>'):html.index('</style>')], flags=re.S)
    out = []
    for sel, body in re.findall(r'([^{}]+)\{([^}]*)\}', css):
        for part in sel.split(','):
            out.append((part.strip(), body))
    return out


def _js_between(a, b):
    html = INDEX.read_text(encoding='utf-8')
    return html[html.index(a):html.index(b)]


def test_scopechg_arrow_inline():
    rules = _css_rules()
    assert any(s == '#s-scopechg>details>summary' for s, _ in rules)
    assert any(s == '#s-scopechg>details>summary h2' and 'display:inline' in b for s, b in rules)


def test_scopechg_opens_on_pending_and_keeps_user_close(tmp_path):
    pend, done = _section([ROW]), _section([dict(ROW, review='confirmed')])
    assert _node(tmp_path, pend)['init']['open'] is True
    assert _node(tmp_path, _section([]))['init']['open'] is False
    assert _node(tmp_path, done)['init']['open'] is False
    assert _node(tmp_path, pend)['init']['h'] == 'Scope changes (1 pending, 0 confirmed, 0 overturned)'
    assert _node(tmp_path, _section([], present=False))['init']['h'] == 'Scope changes'
    # the user closes the fold (toggle fires after the render returned), a re-render with pending keeps it closed
    d = _node(tmp_path, pend, 'script', [{'close': True}, {'fire': True}, {'render': pend}])
    assert d['init']['open'] is True and d['log'][0]['open'] is False
    # a programmatic open followed by its queued toggle is not a user choice: confirmed-only rows then close it
    d = _node(tmp_path, pend, 'script', [{'fire': True}, {'render': done}, {'render': pend}])
    assert [x['open'] for x in d['log']] == [False, True]


def test_scopechg_time_zone_marked(tmp_path):
    d = _node(tmp_path, _section([ROW]))
    cell = d['init']['rows'][0]['cells'][3]
    assert re.fullmatch(r'\d\d-\d\d \d\d:\d\d:\d\d UTC[+-]\d\d:\d\d', cell['text']), cell
    assert cell['title'] == ROW['time']
    html = INDEX.read_text(encoding='utf-8')
    assert html[html.index('function fmtTime('):html.index('function fmtTimeZ(')].rstrip('\n') == FMT_TIME_BASE


def test_scopechg_pending_row_colour(tmp_path):
    rows = [ROW, dict(ROW, id='SC2', review='confirmed'), dict(ROW, id='SC3', review='overturned')]
    d = _node(tmp_path, _section(rows))
    cls = [r['cls'] for r in d['init']['rows']]
    assert 'pend' in cls[0].split() and 'done' in cls[1].split() and 'running' in cls[2].split()
    assert any(s == 'tr.pend td:first-child' and 'var(--idle)' in b for s, b in _css_rules())


def test_scopechg_long_columns_css():
    spec = _js_between('function renderScopeChanges', 'function renderSubtasks')
    for h in ('before', 'after', 'reason', 'scope stage missed because'):
        assert re.search(r"h:'%s'[^\n]*cls:'title sclong'" % re.escape(h), spec), h
    assert spec.count('sclong') == 4
    rules = _css_rules()
    long_rule = [b for s, b in rules if s == '#scopechg td.sclong']
    assert len(long_rule) == 1 and 'width:16%' in long_rule[0] and 'overflow-wrap:break-word' in long_rule[0]
    for s, b in rules:
        if re.search(r'sclong|scev|screv|sctime|scopechg', s):
            assert s.startswith('#scopechg ') or s in ('#s-scopechg>details>summary', '#s-scopechg>details>summary h2'), s
            assert 'max-height' not in b, s
    tb = _js_between('function table(', 'function capRows(')
    assert 'sclong' not in tb and 'scopechg' not in tb


def _chrome_rows():
    long_reason = ' '.join(['wordy'] * 600)  # 3000 chars, word separated
    return [dict(ROW, id='SC1', review='pending', reason=long_reason),
            dict(ROW, id='SC2', review='confirmed', evidence=['/'.join(['dir'] * 50)]),
            dict(ROW, id='SC3', review='overturned', review_note='the fix moved the rows back into the batched path')]


@NEEDS_CHROME
def test_dom_scopechg_long_columns_width(snaps, tmp_path):  # noqa: F811
    s = json.loads(json.dumps(snaps('S4'), default=str))
    s['scope_changes'] = _section(_chrome_rows())
    p = tmp_path / 'sc.json'
    p.write_text(json.dumps(s), encoding='utf-8')
    for w in (1280, 1600):
        d = hs.dom_probe(p, tmp_path / str(w), width=w)
        assert d is not None and d['errors'] == []
        sc = d['scopechg']
        assert sc and sc['open'], sc
        assert sc['share'] >= 0.60, (w, sc)
        assert sc['docScrollW'] <= sc['vw'] + 1, (w, sc)
        assert sc['rowH'][0] > 3 * sc['lh'], (w, sc)
