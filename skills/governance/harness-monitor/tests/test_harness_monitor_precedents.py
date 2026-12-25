# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`precedents` snapshot key + "In-repo precedents" page section: the `## In-repo precedents` table of plan.md / plan-lite.md
(`.claude/agents/plan.md` Step 2) with outcome counts, a visible `missing` state, and the `precedent-missed` lines of
check-findings.md (`.claude/agents/check.md` step 5).

Collector tests use a bare ctx (task_dir only); the page test needs node; the shot test needs Chrome and the
chrome-headless-shot skill (`shot.py`; this file never starts Chrome itself, `dom_probe` uses the seeded profile).
PNGs land in env `PRECEDENTS_SHOTS_OUT` (default: the pytest tmp dir).
"""
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
sys.path.insert(0, str(HM))
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402
import render_static  # noqa: E402
import test_harness_monitor_epicshots as es  # noqa: E402
import test_harness_monitor_fixgaps as fg  # noqa: E402

collect = fg.collect

LONG_WHERE = ', '.join('skills/governance/harness-monitor/scripts/very-long-directory-name-%d/collect.py:%d' % (i, 100 + i)
                       for i in range(3))
PLAN = f"""# plan

## Goal

Something.

## In-repo precedents

| feature | precedent | where | outcome |
|---------|-----------|-------|---------|
| loader | `qwen3` loader | `laiath/crates/a/src/load.rs:10` | reuse: same loader |
| attention arm | gemma4 attention | `laiath/crates/a/src/attn.rs:20` | **extend**: one arm |
| layout | gemma4 layout | {LONG_WHERE} | Borrow: follows the gemma4 layout, differs in X |
| router | none | searched: qwen3, gemma4 | new: weighed qwen3, gemma4; none fits |
| norm | none | searched: all | n/a |
| escaped | pipe | a\\|b | n/a too |

## Files

| x | y | z | w |
"""
FINDINGS = """# check findings

- FINDING MED laiath/x.rs:12 precedent-missed duplicates the gemma4 loader
- FINDING MED laiath/y.rs:7 precedent-missed duplicates the qwen3 norm | FIXED: reused it
- FINDING LOW a.md:1 missing-alignment-checklist
"""


def _wjson(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding='utf-8')


def _ctx(tmp_path, ttype=None):
    td = tmp_path / 'laiath' / '.laiath' / 'tasks' / 't'
    td.mkdir(parents=True)
    if ttype:
        _wjson(td / 'task.json', dict(id='t', status='in_progress', meta=dict(task_type=ttype)))
    return td, types.SimpleNamespace(task_dir=td, args=types.SimpleNamespace(laiath=str(tmp_path / 'laiath')))


def test_precedents_states(tmp_path):
    assert collect.precedents_section(types.SimpleNamespace(task_dir=None))['state'] == 'no-task'
    td, ctx = _ctx(tmp_path / 'a')
    assert collect.precedents_section(ctx)['state'] == 'no-plan'
    td, ctx = _ctx(tmp_path / 'b', 'model-enable')
    (td / 'plan.md').write_text('# plan\n\n## Goal\n\nx\n', encoding='utf-8')
    before = sorted(p.name for p in td.iterdir())
    s = collect.precedents_section(ctx)
    assert s['state'] == 'missing' and s['file'] == 'plan.md' and s['task_type'] == 'model-enable'
    assert sorted(p.name for p in td.iterdir()) == before  # read-only
    td, ctx = _ctx(tmp_path / 'c', 'feature-lite')
    (td / 'plan.md').write_text('# plan\n', encoding='utf-8')
    assert collect.precedents_section(ctx)['state'] == 'not-required'
    td, ctx = _ctx(tmp_path / 'd', 'model-enable')
    (td / 'plan.md').write_text('## In-repo precedents\n\n| feature | precedent | where | outcome |\n|---|---|---|---|\n',
                                encoding='utf-8')
    assert collect.precedents_section(ctx)['state'] == 'empty'
    d = collect.DEFAULTS['precedents'](None)
    assert d['state'] == 'error' and d['rows'] == [] and d['findings'] == []
    assert sorted(d['counts']) == ['borrow', 'extend', 'new', 'other', 'reuse'] and not any(d['counts'].values())


def test_precedents_rows(tmp_path):
    td, ctx = _ctx(tmp_path / 'a', 'feature-enable')
    (td / 'plan.md').write_text(PLAN, encoding='utf-8')
    s = collect.precedents_section(ctx)
    assert s['state'] == 'ok' and s['file'] == 'plan.md'
    assert [r['kind'] for r in s['rows']] == ['reuse', 'extend', 'borrow', 'new', 'other', 'other']
    assert s['counts'] == dict(reuse=1, extend=1, borrow=1, new=1, other=2)
    assert not any(r['feature'] == 'x' for r in s['rows'])  # the `## Files` row is not read
    esc = s['rows'][5]
    assert esc['where'] == 'a\\|b' and esc['outcome'] == 'n/a too' and esc['feature'] == 'escaped'
    td, ctx = _ctx(tmp_path / 'b', 'feature-lite')
    (td / 'plan-lite.md').write_text(PLAN, encoding='utf-8')
    s = collect.precedents_section(ctx)
    assert s['file'] == 'plan-lite.md' and len(s['rows']) == 6
    td, ctx = _ctx(tmp_path / 'c', 'feature-lite')
    (td / 'plan.md').write_text('# plan\n', encoding='utf-8')
    (td / 'plan-lite.md').write_text(PLAN, encoding='utf-8')
    s = collect.precedents_section(ctx)
    assert s['file'] == 'plan-lite.md' and len(s['rows']) == 6


def test_precedents_numbered_heading(tmp_path):
    row = '| loader | l | w | reuse: same |\n'
    tbl = '\n| feature | precedent | where | outcome |\n|---|---|---|---|\n' + row
    for i, (head, want) in enumerate([('## In-repo precedents', 1), ('## 7. In-repo precedents', 1),
                                      ('### 7) In-repo precedents', 1), ('## In-repo precedents notes', None),
                                      ('## 7.x In-repo precedents', None)]):
        td, ctx = _ctx(tmp_path / str(i), 'model-enable')
        (td / 'plan.md').write_text('# plan\n\n' + head + '\n' + tbl, encoding='utf-8')
        s = collect.precedents_section(ctx)
        if want is None:
            assert s['state'] == 'missing', head
        else:
            assert s['state'] == 'ok' and len(s['rows']) == want, head


def test_precedents_findings(tmp_path):
    td, ctx = _ctx(tmp_path, 'model-enable')
    (td / 'plan.md').write_text('# plan\n', encoding='utf-8')
    (td / 'check-findings.md').write_text(FINDINGS, encoding='utf-8')
    s = collect.precedents_section(ctx)
    assert s['state'] == 'missing'
    assert len(s['findings']) == 2
    f = s['findings'][0]
    assert f['severity'] == 'MED' and f['where'] == 'laiath/x.rs:12' and not f['text'].startswith('- ')
    assert 'FINDING MED laiath/x.rs:12 precedent-missed' in f['text']


def test_precedents_wiring():
    keys = [k for k, _ in collect.SECTIONS]
    assert keys.index('precedents') == keys.index('precheck') + 1
    html = (HM / 'static' / 'index.html').read_text(encoding='utf-8')
    assert html.index('<section id="s-precheck">') < html.index('<section id="s-prec"') < html.index('<section id="s-epic"')
    top = next(ln for ln in html.splitlines() if ln.startswith('var TOP_KEYS='))
    assert "'precheck','precedents'" in top
    assert 'renderPrecheck(s);renderPrecedents(s);' in html
    assert 'renderGauges(s);renderLLM(s);renderStages(s);renderScope(s);' in html
    doc = (HM.parent / 'modules' / 'operations-and-sources.md').read_text(encoding='utf-8')
    assert any(ln.startswith('| precedents |') for ln in doc.splitlines())


_STUB = r"""
const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync(process.argv[1],'utf8');
const snap=html.match(/<script id="snapshot" type="application\/json">([\s\S]*?)<\/script>/)[1];
let js=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].pop()[1];
class N{constructor(t){this.tag=t;this.children=[];this.attrs={};this.style={};this._t='';this.className='';}
 appendChild(c){this.children.push(c);return c;} removeChild(c){this.children=this.children.filter(x=>x!==c);}
 querySelectorAll(){return [];} addEventListener(){}
 get firstChild(){return this.children[0]||null;} get lastChild(){return this.children[this.children.length-1]||null;}
 setAttribute(k,v){this.attrs[k]=String(v);} set textContent(v){this._t=String(v);this.children=[];}
 get textContent(){return this._t+this.children.map(c=>c.textContent).join('');}}
const ids={};['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg','scope','scopechg','mf','precheck','prec','prec-sum'].forEach(i=>ids[i]=new N('div'));
ids.snapshot={textContent:snap};
vm.runInNewContext(js,{document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
 createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:{},
 fetch:()=>new Promise(()=>{}),setInterval:()=>0,Date,JSON,Math,Number,String,isNaN,Object,Array});
const rows=[];(function w(n){if(n.tag==='tr'&&n.children.length&&n.children[0].tag==='td')
 rows.push(n.children.map(c=>{const k=c.children[0]||{children:[]};const b=(k.children||[])[0]||{};
  return {text:c.textContent,cls:k.className||'',badge:b.className||'',lines:(k.children||[]).map(x=>x.textContent),codes:(k.children||[]).filter(x=>x.tag==='code').map(x=>x.textContent)};}));
 n.children.forEach(w);})(ids.prec);
console.log(JSON.stringify({text:ids.prec.textContent,sum:ids['prec-sum'].textContent,rows:rows}));
"""


def _page(tmp_path, precedents):
    node = shutil.which('node')
    assert node, 'node not on PATH'
    snap = json.loads(json.dumps(collect.build_snapshot(fg._ctx(tmp_path / 'fx')), default=str))
    if precedents is None:
        snap.pop('precedents', None)
    else:
        snap['precedents'] = precedents
    sp = tmp_path / 's.json'
    sp.write_text(json.dumps(snap), encoding='utf-8')
    page = tmp_path / 'p.html'
    page.write_text(render_static.render_snapshot(sp), encoding='utf-8')
    r = subprocess.run([node, '-e', _STUB, str(page), ''], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_precedents_page_section(tmp_path):
    td, ctx = _ctx(tmp_path / 'ok', 'feature-enable')
    (td / 'plan.md').write_text(PLAN, encoding='utf-8')
    (td / 'check-findings.md').write_text(FINDINGS, encoding='utf-8')
    o = _page(tmp_path / 'p1', collect.precedents_section(ctx))
    assert len(o['rows']) == 6
    assert o['rows'][0][0]['text'] == 'loader'
    assert [r[3]['badge'] for r in o['rows']] == ['pcst ok', 'pcst ok', 'pcst ok', 'pcst ok', 'pcst missing', 'pcst missing']
    assert '1 reuse, 1 extend, 1 borrow, 1 new' in o['sum'] and '1 precedent-missed' in o['sum'] and '1 resolved' in o['sum']
    assert o['rows'][0][1]['text'] == 'qwen3 loader' and o['rows'][0][1]['codes'] == ['qwen3']
    assert '**' not in o['rows'][1][3]['text'] and 'extend: one arm' in o['rows'][1][3]['text']
    assert o['rows'][5][2]['text'] == 'a|b'
    assert 'precedent-missed findings (2' in o['text']
    td, ctx = _ctx(tmp_path / 'miss', 'model-enable')
    (td / 'plan.md').write_text('# plan\n', encoding='utf-8')
    o = _page(tmp_path / 'p2', collect.precedents_section(ctx))
    assert 'missing' in o['sum'] and 'has no "## In-repo precedents" table' in o['text'] and o['rows'] == []
    o = _page(tmp_path / 'p3', None)
    assert 'no precedent data (older monitor snapshot)' in o['text']


PREC_CFG = {'root': '#s-prec', 'groups': [['#s-prec > details > summary', '#prec > div > .tw']]}
_OPEN = ('<details id="prec-fold">', '<details id="prec-fold" open>')


def test_precedents_shot(tmp_path):
    """Real Chrome at 1280 px: the open In-repo precedents section with long cells and two findings has no horizontal
    overflow, no sideways scroll, no clipped cell and no overlap; then one PNG through shot.py."""
    print('')
    if not hs.CHROME.exists():
        pytest.skip('SKIP: Chrome not installed')
    if not es.SHOT_PY.is_file():
        pytest.skip('SKIP: chrome-headless-shot skill missing')
    out_root = Path(os.environ.get('PRECEDENTS_SHOTS_OUT') or (tmp_path / 'shots'))
    out_root.mkdir(parents=True, exist_ok=True)
    sim = hs.s20_scope_stage(tmp_path / 'sim')
    tj = sim.td / 'task.json'
    d = json.loads(tj.read_text(encoding='utf-8')) if tj.is_file() else dict(id='t', status='in_progress')
    d.setdefault('meta', {})['task_type'] = 'feature-enable'
    _wjson(tj, d)
    (sim.td / 'plan.md').write_text(PLAN, encoding='utf-8')
    (sim.td / 'check-findings.md').write_text(FINDINGS, encoding='utf-8')
    snap_path, snap = es._collect(sim, tmp_path / 'collect')
    assert snap['precedents']['state'] == 'ok' and len(snap['precedents']['findings']) == 2
    static = tmp_path / 'static' / 'index.html'
    es._render(snap_path, static)
    static.write_text(static.read_text(encoding='utf-8').replace(*_OPEN, 1), encoding='utf-8')
    base = es._page_edit(PREC_CFG)
    o = hs.dom_probe(snap_path, tmp_path / 'probe', width=es.W, page_edit=lambda p: base(p.replace(*_OPEN, 1)))
    assert o is not None and not o.get('errors'), o
    lay = o['layout']
    assert isinstance(lay, dict) and 'error' not in lay and lay['shown'] == 1, lay
    es._layout_clean('precedents', lay)
    print(f'PRECEDENTSSHOT shown=1 {es.LAYOUT_TAIL}', flush=True)
    # control: an overwide table inside the section must be reported
    ctl = hs.dom_probe(snap_path, tmp_path / 'ctl', width=es.W,
                       page_edit=lambda p: es._page_edit(PREC_CFG, '#prec table{min-width:3000px}')(p.replace(*_OPEN, 1)))
    assert ctl and ctl['layout']['hscroll'] >= 1, ctl and ctl.get('layout')
    es._shot('precedents', static.resolve().as_uri(), out_root, lay['bottom'])
