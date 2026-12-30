# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`feature_graph` snapshot key and the `feature-graph-lint` problem row: data comes from
`feature_graph_state.status_doc` through one shared loader (`collect._feature_graph_doc`) and one cache entry.
Collector tests use a bare ctx (task_dir only, no `cache`) or a ctx with `cache={}`.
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
import problems  # noqa: E402


class _FakeState:
    def __init__(self, doc):
        self.doc = doc
        self.calls = 0

    def status_doc(self, path):
        self.calls += 1
        return self.doc


def _patch(monkeypatch, doc):
    fake = _FakeState(doc)
    monkeypatch.setattr(collect, '_feature_graph_state', lambda ctx=None: fake)
    return fake


def _ctx(tmp_path, cache=True):
    td = tmp_path / 'laiath' / '.laiath' / 'tasks' / 't'
    td.mkdir(parents=True)
    ns = types.SimpleNamespace(task_dir=td, args=types.SimpleNamespace(laiath=str(tmp_path / 'laiath')), warnings=[])
    if cache:
        ns.cache = {}
    return ns


def test_wiring():
    keys = [k for k, _ in collect.SECTIONS]
    assert keys.index('feature_graph') == keys.index('precedents') + 1
    assert keys.index('precedents') == keys.index('precheck') + 1
    assert collect.DEFAULTS['feature_graph'](None) == dict(present=False)


def test_section_absent_real_state(tmp_path, monkeypatch):
    monkeypatch.delenv('FEATURE_GRAPH_PATH', raising=False)
    out = collect.feature_graph_section(_ctx(tmp_path))
    assert out['present'] is False


def test_section_no_task(monkeypatch):
    monkeypatch.delenv('FEATURE_GRAPH_PATH', raising=False)
    assert collect.feature_graph_section(types.SimpleNamespace(task_dir=None)) == dict(present=False)


def test_section_present_bare_ctx_no_cache(tmp_path, monkeypatch):
    monkeypatch.delenv('FEATURE_GRAPH_PATH', raising=False)
    fake = _patch(monkeypatch, dict(present=True, lint=[], features=[{'id': 'ar'}]))
    ctx = _ctx(tmp_path, cache=False)
    assert not hasattr(ctx, 'cache')
    assert collect.feature_graph_section(ctx)['features'] == [{'id': 'ar'}]
    collect.feature_graph_section(ctx)
    assert fake.calls == 2  # uncached


def test_env_path_override(tmp_path, monkeypatch):
    seen = []
    fake = types.SimpleNamespace(status_doc=lambda p: seen.append(p) or dict(present=False))
    monkeypatch.setattr(collect, '_feature_graph_state', lambda ctx=None: fake)
    monkeypatch.setenv('FEATURE_GRAPH_PATH', str(tmp_path / 'g.json'))
    collect.feature_graph_section(types.SimpleNamespace(task_dir=None))
    assert seen == [str(tmp_path / 'g.json')]


def test_problem_row_on_error_and_shared_cache(tmp_path, monkeypatch):
    monkeypatch.delenv('FEATURE_GRAPH_PATH', raising=False)
    fake = _patch(monkeypatch, dict(present=True, lint=[
        dict(level='warning', rule='w1', id='a', msg='soft'),
        dict(level='error', rule='fg-cycle', id='ar', msg='cycle')]))
    ctx = _ctx(tmp_path)
    sec = collect.feature_graph_section(ctx)
    rows = problems._feature_graph_problems(ctx)
    assert fake.calls == 1 and ctx.cache['feature_graph'] is sec
    assert len(rows) == 1 and rows[0]['kind'] == 'feature-graph-lint'
    assert rows[0]['solution'] == 'python .laiath/scripts/feature_graph.py lint <task>'
    assert 'fg-cycle' in rows[0]['impact']


def test_problem_none_when_clean_or_absent(tmp_path, monkeypatch):
    monkeypatch.delenv('FEATURE_GRAPH_PATH', raising=False)
    _patch(monkeypatch, dict(present=True, lint=[dict(level='warning', rule='w', id='a', msg='m')]))
    assert problems._feature_graph_problems(_ctx(tmp_path / 'a')) == []
    _patch(monkeypatch, dict(present=False, lint=[]))
    assert problems._feature_graph_problems(_ctx(tmp_path / 'b')) == []


DOC = dict(
    present=True, graph='feature-graph.json',
    lint=[dict(level='error', rule='fg-cycle', id='ar', msg='cycle'), dict(level='warning', rule='w1', id='a', msg='soft')],
    features=[dict(id='ar', mode='core', phase='p1', default='T01', state='done', items=[dict(wp='W1', item='t1', status='completed')]),
              dict(id='radix', mode='', phase='p1', default='', state='in-progress', items=[dict(wp='W2', item='t2', status='pending')])],
    edges=[dict(id='e1', **{'from': 'radix', 'to': 'spec'}, kind='hard', contract='kv',
                obligations=[dict(id='kv-pages', owner='radix', wp='W2', state='implemented',
                                  verify=[dict(ref='T05@spec', resolved=True, record='no-record')]),
                             dict(id='x', owner='spec', wp='', state='na', na='unused', verify=[])])],
    counts=dict(features={}, obligations=dict(open=0, na=1, implemented=1)))

_PAGE_STUB = r"""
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
const ids={};['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg','scope','scopechg','mf','precheck','prec','prec-sum','s-fgraph','fgraph','fgraph-sum'].forEach(i=>ids[i]=new N('div'));
ids.snapshot={textContent:snap};
vm.runInNewContext(js,{document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
 createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:{},
 fetch:()=>new Promise(()=>{}),setInterval:()=>0,Date,JSON,Math,Number,String,isNaN,Object,Array});
const badges=[];(function w(n){if(/(^| )pcst /.test(n.className||''))badges.push(n.className+':'+n.textContent);n.children.forEach(w);})(ids.fgraph);
console.log(JSON.stringify({text:ids.fgraph.textContent,sum:ids['fgraph-sum'].textContent,display:ids['s-fgraph'].style.display,badges:badges}));
"""


def _page(tmp_path, fgdoc):
    node = shutil.which('node')
    assert node, 'node not on PATH'
    snap = json.loads(json.dumps(collect.build_snapshot(fg._ctx(tmp_path / 'fx')), default=str))
    snap['feature_graph'] = fgdoc
    sp = tmp_path / 's.json'
    sp.write_text(json.dumps(snap), encoding='utf-8')
    page = tmp_path / 'p.html'
    page.write_text(render_static.render_snapshot(sp), encoding='utf-8')
    r = subprocess.run([node, '-e', _PAGE_STUB, str(page), ''], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_wiring_page_html():
    html = (HM / 'static' / 'index.html').read_text(encoding='utf-8')
    assert html.index('<section id="s-prec"') < html.index('<section id="s-fgraph"') < html.index('<section id="s-epic"')
    top = next(ln for ln in html.splitlines() if ln.startswith('var TOP_KEYS='))
    assert "'precheck','precedents','feature_graph'" in top
    assert 'renderPrecheck(s);renderPrecedents(s);renderFeatureGraph(s);renderBoxes(s);' in html
    doc = (HM.parent / 'modules' / 'operations-and-sources.md').read_text(encoding='utf-8').splitlines()
    names = [ln for ln in doc if ln.startswith('| precedents |') or ln.startswith('| feature_graph |')]
    assert [n.split('|')[1].strip() for n in names] == ['precedents', 'feature_graph']


def test_page_renders_section(tmp_path):
    o = _page(tmp_path / 'a', DOC)
    assert o['display'] == ''
    assert '1/2 features done' in o['sum'] and '1 lint error' in o['sum']
    for w in ('radix -> spec (hard)', 'kv-pages', 'T05@spec: no-record', 'n/a: unused', 'error fg-cycle ar: cycle', '@combo'):
        assert w in o['text'], w
    assert 'pcst ok:done' in o['badges'] and 'pcst partly:implemented' in o['badges'] and 'pcst missing:na' in o['badges']


def test_page_combos_table_and_open_fold(tmp_path):
    combos = [dict(id='spec+batch', supported=True, instances=['T05@batch+spec']),
              dict(id='vision+spec', supported=False, reason='no-vision-draft', instances=[])]
    o = _page(tmp_path / 'c', dict(DOC, combos=combos))
    for w in ('Combos', 'spec+batch', 'T05@batch+spec', 'vision+spec'):
        assert w in o['text'], w
    assert 'pcst ok:supported' in o['badges'] and 'pcst missing:unsupported' in o['badges']
    assert 'no-vision-draft' in o['text']
    html = (HM / 'static' / 'index.html').read_text(encoding='utf-8')
    assert '<details id="fgraph-fold" open>' in html


def test_page_hidden_when_absent(tmp_path):
    assert _page(tmp_path / 'b', dict(present=False))['display'] == 'none'


FG_CFG = {'root': '#s-fgraph', 'groups': [['#s-fgraph > details > summary', '#fgraph > div > .tw']]}


def test_feature_graph_shot(tmp_path):
    """Real Chrome at 1280 px: the open Feature graph section lays out cleanly; one PNG into FEATURE_GRAPH_SHOTS_OUT.
    Input dir FEATURE_GRAPH_SHOT_DIR: its feature-graph.json (when present) replaces the stub DOC."""
    print('')
    shot_dir = os.environ.get('FEATURE_GRAPH_SHOT_DIR')
    missing = [n for n, ok in (('FEATURE_GRAPH_SHOT_DIR not set', bool(shot_dir)),
                               ('LAIATH_HEADLESS_SHOT not set', bool(os.environ.get('LAIATH_HEADLESS_SHOT'))),
                               ('Chrome not installed', hs.CHROME.exists()),
                               ('chrome-headless-shot skill missing', es.SHOT_PY.is_file())) if not ok]
    if missing:
        pytest.skip('SKIP: ' + '; '.join(missing))
    out_root = Path(os.environ.get('FEATURE_GRAPH_SHOTS_OUT') or shot_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    doc = DOC
    gp = Path(shot_dir) / 'feature-graph.json'
    if gp.is_file():
        doc = collect._feature_graph_state(None).status_doc(str(gp))
    sim = hs.s20_scope_stage(tmp_path / 'sim')
    snap_path, snap = es._collect(sim, tmp_path / 'collect')
    snap['feature_graph'] = doc
    snap_path.write_text(json.dumps(snap, default=str), encoding='utf-8')
    static = tmp_path / 'static' / 'index.html'
    es._render(snap_path, static)
    o = hs.dom_probe(snap_path, tmp_path / 'probe', width=es.W, page_edit=es._page_edit(FG_CFG))
    assert o is not None and not o.get('errors'), o
    lay = o['layout']
    assert isinstance(lay, dict) and 'error' not in lay and lay['shown'] == 1, lay
    es._layout_clean('feature_graph', lay)
    print(f'FEATUREGRAPHSHOT shown=1 {es.LAYOUT_TAIL}', flush=True)
    ctl = hs.dom_probe(snap_path, tmp_path / 'ctl', width=es.W,
                       page_edit=es._page_edit(FG_CFG, '#fgraph table{min-width:3000px}'))
    assert ctl and ctl['layout']['hscroll'] >= 1, ctl and ctl.get('layout')
    es._shot('feature_graph', static.resolve().as_uri(), out_root, lay['bottom'])
