# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Header context card: ctx_of window / percent rule, compaction split main vs sub, fullest running subagent, page card."""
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
import hra_lib  # noqa: E402

spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)


def _row(t, tokens=0, model='claude-opus-4-5', out=0):
    """usage tuple (t, model, inp, out, cr, cc5, cc1h): tokens split over input / cache read / cache creation."""
    return (t, model, tokens - 2 * (tokens // 3), out, tokens // 3, tokens // 3, 0)


def _agent(aid='MAIN', typ='main', model=None, rows=(), comp=0):
    a = hra_lib.Agent(aid=aid, type=typ, model=model, comp=comp)
    for i, r in enumerate(rows):
        a.usage[f'm{i}'] = r
    return a


# ---- ctx_of ----

_CASES = {
    '200k': (dict(rows=[_row(1, 50_000)]), None, (25, 50_000, 200_000)),
    '1m-by-id': (dict(model='claude-opus-4-5[1m]', rows=[_row(1, 300_000, model='claude-opus-4-5[1m]')]), None,
                 (30, 300_000, 1_000_000)),
    '1m-by-usage': (dict(rows=[_row(1, 250_000), _row(2, 100_000)]), None, (10, 100_000, 1_000_000)),
    '1m-by-hint': (dict(rows=[_row(1, 100_000)]), 'opus[1m]', (10, 100_000, 1_000_000)),
    'no-usage': (dict(rows=[]), None, (None, None, 200_000)),
    'drop-after-compaction': (dict(rows=[_row(1, 180_000), _row(2, 20_000)]), None, (10, 20_000, 200_000)),
    'over-100': (dict(rows=[_row(1, 1_050_000)]), None, (105, 1_050_000, 1_000_000)),
    'output-excluded': (dict(rows=[_row(1, 50_000, out=900_000)]), None, (25, 50_000, 200_000)),
    'synthetic-newest': (dict(rows=[_row(1, 120_000), (2, '<synthetic>', 0, 0, 0, 0, 0)]), None,
                         (60, 120_000, 200_000)),
    'zero-newest': (dict(rows=[_row(1, 120_000), (2, 'claude-opus-4-5', 0, 0, 0, 0, 0)]), None,
                    (60, 120_000, 200_000)),
    'none-t-first': (dict(rows=[_row(None, 80_000), _row(5, 40_000)]), None, (20, 40_000, 200_000)),
}


@pytest.mark.parametrize('name', list(_CASES))
def test_ctx_percent_window_and_unknown(name):
    kw, hint, want = _CASES[name]
    assert collect.ctx_of(_agent(**kw), hint) == want


def test_ctx_synthetic_rows_skip_window_scan():
    # a synthetic row with a large token sum must not widen the window to 1M
    a = _agent(rows=[_row(1, 100_000), (2, '<synthetic>', 500_000, 0, 0, 0, 0)])
    assert collect.ctx_of(a) == (50, 100_000, 200_000)


# ---- header: compactions and fullest running subagent ----

def _hdr(tmp_path, monkeypatch, agents, running):
    mf.build(tmp_path, 'debugging', NOW)
    ctx = collect.load_ctx(Namespace(
        home=tmp_path / 'home', laiath=tmp_path / 'laiath', artifacts=tmp_path / 'artifacts', dump=None, work=None,
        path_map=f'/work/laiath={tmp_path / "laiath"},/work/home={tmp_path / "home"}', now=NOW, issue=123, build=9,
        run_url='http://j/9', env='e', model='m', timeout_h='2', cost_limit='50'))
    ctx.run.agents = {a.aid: a for a in agents}
    monkeypatch.setattr(collect, 'agent_running', lambda a, p, now, ended=False: a.aid in running)
    return collect.header(ctx)


def test_ctx_compactions_main_vs_sub(tmp_path, monkeypatch):
    h = _hdr(tmp_path, monkeypatch, [_agent('MAIN', comp=2), _agent('d1', 'debug', comp=1),
                                     _agent('p1', 'plan', comp=3)], set())
    assert h['compactions'] == 6 and h['compactions_main'] == 2 and h['compactions_sub'] == 4
    assert h['compactions_sub_by'] == {'debug': 1, 'plan': 3}


def test_ctx_main_fields(tmp_path, monkeypatch):
    h = _hdr(tmp_path / 'm', monkeypatch, [_agent('MAIN', rows=[_row(1, 50_000)])], set())
    assert (h['ctx_main_pct'], h['ctx_main_tokens'], h['ctx_main_window']) == (25, 50_000, 200_000)
    assert h['ctx_sub'] is None
    h = _hdr(tmp_path / 'n', monkeypatch, [_agent('MAIN')], set())
    assert h['ctx_main_pct'] is None and h['compactions_main'] == 0 and h['compactions_sub_by'] == {}


def test_ctx_fullest_running_subagent(tmp_path, monkeypatch):
    ag = [_agent('MAIN', rows=[_row(1, 10_000)]),
          _agent('a1', 'debug', rows=[_row(1, 80_000)]),    # 40%
          _agent('a2', 'plan', rows=[_row(1, 120_000)]),    # 60%
          _agent('a3', 'check', rows=[_row(1, 180_000)])]   # 90%, ended
    h = _hdr(tmp_path / 'a', monkeypatch, ag, {'a1', 'a2'})
    assert h['ctx_sub'] == dict(type='plan', aid='a2', pct=60, window=200_000)
    # equal pct -> smaller (type, aid)
    ag = [_agent('MAIN'), _agent('b2', 'runner', rows=[_row(1, 60_000)]), _agent('b1', 'runner', rows=[_row(1, 60_000)]),
          _agent('b0', 'plan', rows=[_row(1, 60_000)])]
    h = _hdr(tmp_path / 'b', monkeypatch, ag, {'b0', 'b1', 'b2'})
    assert (h['ctx_sub']['type'], h['ctx_sub']['aid']) == ('plan', 'b0')
    ag = [_agent('MAIN'), _agent('b2', 'runner', rows=[_row(1, 60_000)]), _agent('b1', 'runner', rows=[_row(1, 60_000)])]
    h = _hdr(tmp_path / 'c', monkeypatch, ag, {'b1', 'b2'})
    assert h['ctx_sub']['aid'] == 'b1'
    # none running / running without usage -> None
    h = _hdr(tmp_path / 'd', monkeypatch, ag, set())
    assert h['ctx_sub'] is None
    h = _hdr(tmp_path / 'e', monkeypatch, [_agent('MAIN'), _agent('z', 'plan')], {'z'})
    assert h['ctx_sub'] is None


# ---- page card ----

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
const cards=[];
walk(ids.hdr,n=>{if(/(^| )card( |$)/.test(n.className)&&n.children[1]){const v=n.children[1];
 cards.push({label:n.children[0].textContent,value:v._t,title:v.title||null,smalls:v.children.map(c=>c.textContent),
             smallTitles:v.children.map(c=>c.title||null)});}});
console.log(JSON.stringify(cards));
"""


def _cards(tmp_path, patch):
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
    patch(snap['header'])
    sp.write_text(json.dumps(snap), encoding='utf-8')
    page = tmp_path / 'final.html'
    subprocess.run([sys.executable, str(HM / 'render_static.py'), '--snapshot', str(sp), '--out', str(page)],
                   check=True, timeout=60)
    r = subprocess.run([node, '-e', _STUB, str(page)], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_ctx_card_rendered(tmp_path):
    def with_ctx(h):
        h.update(ctx_main_pct=25, ctx_main_tokens=50_000, ctx_main_window=200_000,
                 ctx_sub=dict(type='plan', aid='a2', pct=60, window=200_000),
                 compactions_main=2, compactions_sub=4, compactions_sub_by=dict(debug=1, plan=3))
        for k in ('ctx_main_compact_window', 'ctx_main_compact_pct'):  # old-keys-only header: page falls back (WP5c)
            h.pop(k, None)
    cards = _cards(tmp_path / 'a', with_ctx)
    labels = [c['label'] for c in cards]
    assert labels.index('main ctx') == labels.index('cases pass') + 1
    c = cards[labels.index('main ctx')]
    assert c['value'] == '25%' and c['smalls'] == ['50.0k / 200.0k', 'plan 60%']
    assert '50000 / 200000' in c['title'] and 'compaction' not in json.dumps(c)
    k = cards[labels.index('main ctx') + 1]
    assert k['label'] == 'compactions' and k['value'] == 'main 2' and k['smalls'] == ['sub 4']
    assert k['title'] == 'debug 1, plan 3'

    def no_usage(h):
        h.update(ctx_main_pct=None, ctx_main_tokens=None, ctx_main_window=None, ctx_sub=None,
                 compactions_main=0, compactions_sub=0, compactions_sub_by={})
    cards = _cards(tmp_path / 'b', no_usage)
    labels = [c['label'] for c in cards]
    c = cards[labels.index('main ctx')]
    assert c['value'] == '-' and c['smalls'] == [] and c['title'] == 'no usage record yet'
    k = cards[labels.index('main ctx') + 1]
    assert k['label'] == 'compactions' and k['value'] == 'main 0' and k['smalls'] == ['sub 0']


# ---- auto-compact window from run meta (D31 D33 D45 A5; RT-01, RT-23: W without min()) ----

def _sim_hdr(sim):
    """Header of a #79-shaped sim: model id without [1m], main ctx 175000 tokens (no row above 200000)."""
    sim.main_bash('echo ctx')
    sim.t += 10
    sim.main.append(mf._asst(sim.t, 'mmctx', [mf._tu('tu_ctx', 'Bash', command='echo big')], inp=100, cr=100_000,
                             cc=74_900))
    sim.main.append(mf._result(sim.t + 3, 'tu_ctx', 'ok'))
    sim.t += 10
    sim.flush()
    import server
    return collect.header(collect.load_ctx(server.parse_args(['--once', '--out', str(sim.root / 'out'), *sim.args()])))


def _hs():
    sys.path.insert(0, str(HERE))
    import harness_sim
    return harness_sim


def test_compact_window_from_run_config(tmp_path):
    sim = _hs().Sim(tmp_path / 'w')
    sim.set_run_config(350_000)
    h = _hdr_sim_checked(sim)
    assert h['resolve_state'] == 'running'
    assert h['ctx_main_tokens'] == 175_000
    assert h['ctx_main_compact_window'] == 350_000 and h['ctx_main_compact_pct'] == 50
    assert h['ctx_main_window'] == 1_000_000


def test_compact_window_from_resolve_meta(tmp_path):
    sim = _hs().Sim(tmp_path / 'w')
    sim.finish_meta(auto_compact_window=350_000)
    h = _hdr_sim_checked(sim)
    assert h['resolve_state'] == 'ended'
    assert h['ctx_main_compact_window'] == 350_000 and h['ctx_main_compact_pct'] == 50
    assert h['ctx_main_window'] == 1_000_000
    # run_config.json wins over resolve_meta.json
    sim2 = _hs().Sim(tmp_path / 'w2')
    sim2.set_run_config(300_000)
    sim2.finish_meta(auto_compact_window=350_000)
    h2 = _hdr_sim_checked(sim2)
    assert h2['ctx_main_compact_window'] == 300_000 and h2['ctx_main_compact_pct'] == 58


def _hdr_sim_checked(sim):
    h = _sim_hdr(sim)
    assert 'ctx_main_compact_window' in h and 'ctx_main_compact_pct' in h
    return h


def test_compact_window_unknown(tmp_path):
    sim = _hs().Sim(tmp_path / 'w')
    h = _hdr_sim_checked(sim)
    assert h['ctx_main_tokens'] == 175_000
    assert h['ctx_main_compact_window'] is None and h['ctx_main_compact_pct'] is None
    assert (h['ctx_main_pct'], h['ctx_main_window']) == (88, 200_000)  # model fill as before
    # rendered: the known window shows the fill against it, an unknown one says so
    def known(hd):
        hd.update(ctx_main_pct=18, ctx_main_tokens=175_000, ctx_main_window=1_000_000, ctx_main_compact_window=350_000,
                  ctx_main_compact_pct=50, ctx_sub=None)
    cards = _cards(tmp_path / 'k', known)
    c = cards[[x['label'] for x in cards].index('main ctx')]
    assert c['value'] == '50%' and c['smalls'] == ['of auto-compact 350.0k (model 1.00M)']

    def unknown(hd):
        hd.update(ctx_main_pct=88, ctx_main_tokens=175_000, ctx_main_window=200_000, ctx_main_compact_window=None,
                  ctx_main_compact_pct=None, ctx_sub=None)
    cards = _cards(tmp_path / 'u', unknown)
    c = cards[[x['label'] for x in cards].index('main ctx')]
    assert c['value'] == '88%*' and 'auto-compact window unknown' in json.dumps(c)
