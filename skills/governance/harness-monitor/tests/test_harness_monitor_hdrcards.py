# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V07: header cards `api turns`, `tokens`, `lines of code` (R8 / R9) and the local cost note line.

Node DOM stub copied from test_harness_monitor_llmpage.py: the page script runs on hand-built snapshots.
"""
import json
import re
import shutil
import subprocess
from pathlib import Path

PAGE = Path(__file__).resolve().parent.parent / 'scripts' / 'static' / 'index.html'

_STUB = r"""
const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync(process.argv[1],'utf8');
const js=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].pop()[1];
class N{constructor(t){this.tag=t;this.children=[];this.attrs={};this.style={};this._t='';this.className='';this.title='';}
 appendChild(c){this.children.push(c);return c;} removeChild(c){this.children=this.children.filter(x=>x!==c);}
 querySelectorAll(){return [];}
 get firstChild(){return this.children[0]||null;} get lastChild(){return this.children[this.children.length-1]||null;}
 setAttribute(k,v){this.attrs[k]=String(v);} set textContent(v){this._t=String(v);this.children=[];}
 get textContent(){return this._t+this.children.map(c=>c.textContent).join('');}}
function walk(n,f){f(n);n.children.forEach(c=>walk(c,f));}
const IDS=['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg','s-epic','leg-epic','t-epic',
  's-llm','llm','t-st','st-tiles'];
const out=[];
for(const src of process.argv.slice(2)){
  const ids={};IDS.forEach(i=>ids[i]=new N('div'));
  ids.snapshot={textContent:src};
  ids.hdr.offsetHeight=173;const rootVars={};
  vm.runInNewContext(js,{document:{documentElement:{style:{setProperty:(k,v)=>{rootVars[k]=v;}}},createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
   createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:{},
   fetch:()=>new Promise(()=>{}),setInterval:()=>0,Date,JSON,Math,Number,String,isNaN,Object});
  const r={cards:[],topKeys:null};
  walk(ids.hdr,n=>{
    if(n.className==='cards')n.children.forEach(c=>{
      const titles=[c.title];walk(c,x=>{if(x.title)titles.push(x.title);});
      const smalls=[];walk(c,x=>{if(x.tag==='small')smalls.push({t:x.textContent,display:x.style.display||''});});
      r.cards.push({label:c.children[0].textContent,text:c.textContent,title:titles.filter(Boolean).join(' | '),smalls:smalls});
    });
  });
  out.push(r);
}
console.log(JSON.stringify(out));
"""

TURNS = {'turns': 1113, 'in_tokens': 111780000, 'out_tokens': 821500, 'uncached_in': 5000000, 'cache_read': 100000000,
         'cache_write': 6780000, 'source': 'telemetry',
         'main': {'turns': 184, 'in_tokens': 50000000, 'out_tokens': 300000},
         'sub': {'turns': 929, 'in_tokens': 61780000, 'out_tokens': 521500},
         'other': {'turns': 0, 'in_tokens': 0, 'out_tokens': 0},
         'outside': {'turns': 0, 'in_tokens': 0, 'out_tokens': 0}}
PR_OK = {'state': 'ok', 'source': 'resolve.diff', 'total': 2035, 'effective': 310, 'code': 250, 'other': 60, 'tests': 1672, 'comments': 18,
         'blank': 35, 'deleted': 12, 'files': 9, 'binary_files': 0}
PR_EMPTY = {'state': 'empty', 'source': 'resolve.diff', 'total': 0, 'effective': 0, 'tests': 0, 'comments': 0,
            'blank': 0, 'deleted': 0, 'files': 0, 'binary_files': 0}


def _snap(llm='absent', pr='absent', cost_estimate=False):
    hdr = {'resolve_state': 'running', 'cost_usd': 12.5, 'cost_usd_incl_aux': 13.0, 'cost_source': 'telemetry',
           'cost_unpriced': [], 'model': 'm-hdr', 'cases_pass': 1, 'cases_total': 3}
    snap = {'schema': 'harness-monitor/v1', 'generated_at': 0, 'collect_ms': 1, 'mode': 'live', 'warnings': [],
            'header': hdr, 'flow': {'nodes': [], 'edges': []}, 'subtasks': {'present': False},
            'stages': {}, 'validation': {'present': False}, 'problems': {'present': False},
            'debug_graph': {'present': False}, 'refresh_s': 60}
    if llm != 'absent':
        if isinstance(llm, dict):
            llm = dict(llm, cost_estimate=cost_estimate)
        snap['llm'] = llm
    if pr != 'absent':
        snap['pr'] = pr
    return snap


def _llm(turns=None, **kw):
    d = {'backend': {'kind': 'local', 'source': 'run_config', 'key': 'k', 'model': 'm-x', 'base_url': None,
                     'host': 'h.example:1', 'context_tokens': None}, 'requests': None, 'server': None}
    if turns is not None:
        d['turns'] = turns
    d.update(kw)
    return d


def _run(*snaps):
    node = shutil.which('node')
    assert node, 'node not on PATH (a missing node is a test failure, not a skip)'
    r = subprocess.run([node, '-e', _STUB, str(PAGE)] + [json.dumps(s) for s in snaps],
                       capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _labels(r):
    return [c['label'] for c in r['cards']]


def _card(r, label):
    got = [c for c in r['cards'] if c['label'] == label]
    assert len(got) == 1, (label, _labels(r))
    return got[0]


def test_hdrcards_turns_tokens():
    other = dict(TURNS, other={'turns': 2, 'in_tokens': 10, 'out_tokens': 5})
    plain, withpr, withother = _run(_snap(_llm(TURNS)), _snap(_llm(TURNS), PR_OK), _snap(_llm(other)))
    head = ['elapsed', 'cost', 'api turns', 'tokens']
    assert _labels(plain)[:5] == head + ['cases pass'], _labels(plain)
    assert 'lines of code' not in _labels(plain)
    assert _labels(withpr)[:6] == head + ['lines of code', 'cases pass'], _labels(withpr)
    t = _card(plain, 'api turns')
    for want in ('184', '929', 'main', 'sub'):
        assert want in t['text'], t
    assert 'other' not in t['text']
    assert 'one API request' in t['title'] and 'source: telemetry' in t['title'], t['title']
    o = _card(withother, 'api turns')
    assert 'other' in o['text'] and '2' in o['text'], o
    k = _card(plain, 'tokens')
    assert '111.78M' in k['text'] and '821.5k' in k['text'], k
    assert 'cache read' in k['title'] and 'cache write' in k['title'] and 'uncached' in k['title'], k['title']
    assert 'main' in k['title'] and 'sub' in k['title']
    for c in (t, k):
        assert 'NaN' not in c['text'] and 'undefined' not in c['text']


def test_hdrcards_pr_lines():
    ok, empty = _run(_snap(_llm(TURNS), PR_OK), _snap(_llm(TURNS), PR_EMPTY))
    c = _card(ok, 'lines of code')
    assert c['text'].startswith('lines of code2035') and 'effective 310 (code 250) · resolve.diff' in c['text'], c
    assert 'docs/data 60' in c['title'] and 'deleted' in c['title'] and 'tests' in c['title'] and 'comments' in c['title'], c['title']
    e = _card(empty, 'lines of code')
    assert '0' in e['text'] and 'no PR: empty patch' in e['text'], e


def test_hdrcards_absent_older_snapshot():
    older, nollm, nullllm = _run(_snap(_llm(None)), _snap(), _snap(None))
    for r in (older, nollm, nullllm):
        for lab in ('api turns', 'tokens', 'lines of code'):
            assert lab not in _labels(r), (lab, _labels(r))
        assert _labels(r)[:3] == ['elapsed', 'cost', 'cases pass'], _labels(r)
    html = PAGE.read_text(encoding='utf-8')
    m = re.search(r'var TOP_KEYS=\[([^\]]*)\]', html)
    assert m and "'pr'" in m.group(1)
    assert m.group(1).index("'pr'") < m.group(1).index("'llm'")


def test_hdrcards_cost_note_line():
    loc, cloud = _run(_snap(_llm(TURNS), cost_estimate=True), _snap(_llm(TURNS), cost_estimate=False))
    c = _card(loc, 'cost')
    note = [s for s in c['smalls'] if 'not real spend' in s['t']]
    assert len(note) == 1 and note[0]['display'] == 'block', c
    assert '(incl aux' not in c['text']
    cc = _card(cloud, 'cost')
    assert '(incl aux' in cc['text'] and 'not real spend' not in cc['text'], cc
    assert all(s['display'] != 'block' for s in cc['smalls']), cc


BY_BACKEND = {'cloud': {'turns': 600, 'in_tokens': 70000000, 'out_tokens': 500000},
              'local': {'turns': 513, 'in_tokens': 41780000, 'out_tokens': 321500}}


def _bk(kind):
    return {'kind': kind, 'source': 'run_config', 'key': 'k', 'model': 'm-x', 'base_url': None,
            'host': 'h.example:1', 'context_tokens': None}


def _hyb_snap(kind='hybrid', by_backend=BY_BACKEND, cost_source='telemetry', cost_estimate=False):
    s = _snap(_llm(dict(TURNS, by_backend=by_backend), backend=_bk(kind)), cost_estimate=cost_estimate)
    s['header']['cost_source'] = cost_source
    return s


def _cloud_only(card):
    return [x for x in card['smalls'] if 'cloud only' in x['t'] and x['display'] == 'block']


def test_hdrcards_hybrid_split():
    hyb, loc, cld = _run(_hyb_snap(), _hyb_snap('local', None), _hyb_snap('cloud', None))
    assert _labels(hyb)[:5] == ['elapsed', 'cost', 'api turns', 'tokens', 'cases pass'], _labels(hyb)
    c = _card(hyb, 'cost')
    assert len(_cloud_only(c)) == 1 and '(incl aux' in c['text'], c
    assert 'local model m-x excluded' in c['title'], c['title']
    t = _card(hyb, 'api turns')
    assert t['text'] == 'api turns600cloud513local', t
    assert 'main 184' in t['title'] and 'cloud / local by request model' in t['title'] and 'source: telemetry' in t['title'], t['title']
    k = _card(hyb, 'tokens')
    assert k['text'] == 'tokens70.00Mcloud in500.0kcloud out41.78Mlocal in321.5klocal out', k
    for want in ('total 111.78M in / 821.5k out', 'cloud 70.00M in / 500.0k out', 'local 41.78M in / 321.5k out'):
        assert want in k['title'], (want, k['title'])
    # RT-15: kind hybrid x cost_source x by_backend (set | null)
    combos = [(src, bb) for src in ('telemetry', 'estimate') for bb in (BY_BACKEND, None)]
    cases = _run(*[_hyb_snap('hybrid', bb, src) for src, bb in combos],
                 _hyb_snap('hybrid', BY_BACKEND, 'telemetry', cost_estimate=True))
    for (src, bb), r in zip(combos, cases):
        cc = _card(r, 'cost')
        if bb is None:
            assert not _cloud_only(cc) and 'cloud only' not in cc['text'], (src, cc)
            assert 'excluded' not in cc['title'], (src, cc['title'])
        else:
            assert len(_cloud_only(cc)) == 1, (src, cc)
            if src == 'estimate':
                assert 'est.' in cc['text'] and cc['text'].index('est.') < cc['text'].index('cloud only'), cc
    assert len(_cloud_only(_card(cases[-1], 'cost'))) == 1, cases[-1]
    # cloud / local runs: today's columns, no cloud-only note
    for r in (loc, cld):
        assert _card(r, 'api turns')['text'] == 'api turns184main929sub', _card(r, 'api turns')
        assert _card(r, 'tokens')['text'] == 'tokens111.78Min821.5kout', _card(r, 'tokens')
        assert 'cloud only' not in _card(r, 'cost')['text']
    for r in [hyb, loc, cld] + cases:
        for cd in r['cards']:
            assert 'NaN' not in cd['text'] and 'undefined' not in cd['text'], cd
