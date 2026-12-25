# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V02: monitor page model for snapshot.llm (LLM backend panel, backend band item, cost estimate labels).

Node DOM stub (pattern of test_harness_monitor_page.py `_COST_STUB`): the page script runs on hand-built snapshots.
Fixture names (model, host, port) live only in this test; the page itself carries none (R6).
"""
import copy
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
class N{constructor(t){this.tag=t;this.children=[];this.attrs={};this.style={};this._t='';this.className='';}
 appendChild(c){this.children.push(c);return c;} removeChild(c){this.children=this.children.filter(x=>x!==c);}
 querySelectorAll(){return [];}
 get firstChild(){return this.children[0]||null;} get lastChild(){return this.children[this.children.length-1]||null;}
 setAttribute(k,v){this.attrs[k]=String(v);} set textContent(v){this._t=String(v);this.children=[];}
 get textContent(){return this._t+this.children.map(c=>c.textContent).join('');}}
function walk(n,f){f(n);n.children.forEach(c=>walk(c,f));}
const IDS=['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg','s-epic','leg-epic','t-epic',
  's-llm','llm','t-st','st-tiles'];
function ths(n){const o=[];walk(n,x=>{if(x.tag==='th')o.push(x.textContent);});return o;}
function rows(n){const o=[];walk(n,x=>{if(x.tag==='tr'&&x.children[0]&&x.children[0].tag==='td')o.push(x.children.map(c=>c.textContent));});return o;}
const out=[];
for(const src of process.argv.slice(2)){
  const ids={};IDS.forEach(i=>ids[i]=new N('div'));
  ids.snapshot={textContent:src};
  ids.hdr.offsetHeight=173;const rootVars={};
  vm.runInNewContext(js,{document:{documentElement:{style:{setProperty:(k,v)=>{rootVars[k]=v;}}},createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
   createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:{},
   fetch:()=>new Promise(()=>{}),setInterval:()=>0,Date,JSON,Math,Number,String,isNaN,Object});
  const r={};
  r.display=ids['s-llm'].style.display;
  r.rootVars=rootVars;
  r.llmText=ids.llm.textContent;
  r.llmid=[];r.legend=[];r.empty=[];r.cards=[];
  r.paneLegend=[];r.paneEmpty=[];
  let paneN=0;
  function walkP(n,pi){
    if(n.className==='llmpane')pi=paneN++;
    if(n.className==='llmid')r.llmid.push(n.textContent);
    if(n.className==='legend'){r.legend.push(n.textContent);r.paneLegend.push([pi,n.textContent]);}
    if(n.className==='empty'){r.empty.push(n.textContent);r.paneEmpty.push([pi,n.textContent]);}
    if(n.className==='card sm'){const v=n.children[1];r.cards.push({l:n.children[0].textContent,v:v._t,s:v.children[0]?v.children[0].textContent:'',t:n.attrs.title||'',pane:pi});}
    n.children.forEach(c=>walkP(c,pi));
  }
  walkP(ids.llm,-1);
  r.th=ths(ids.llm);r.rows=rows(ids.llm);
  r.band=[];
  walk(ids.hdr,n=>{if(n.className==='band')n.children.forEach(c=>{if(c.className==='item'&&c.children[0]&&c.children[0].className==='k')
    r.band.push([c.children[0]._t,c.children[1]._t]);});});
  r.cost=null;
  walk(ids.hdr,n=>{if(n.className==='card'&&n.children[0]&&n.children[0].textContent==='cost'){const v=n.children[1];
    r.cost={v:v._t,s:v.children[0]?v.children[0].textContent:''};}});
  r.thStages=ths(ids['t-st']);r.thSub=ths(ids['t-sub']);r.thEpic=ths(ids['t-epic']);
  out.push(r);
}
console.log(JSON.stringify(out));
"""

LOCAL_BACKEND = {'kind': 'local', 'source': 'run_config', 'key': 'm-key', 'model': 'Served-Model-X',
                 'base_url': 'http://h.example:9000', 'host': 'h.example:9000', 'context_tokens': 65536}
CLOUD_BACKEND = {'kind': 'cloud', 'source': 'run_config', 'key': None, 'model': 'claude-x', 'base_url': None,
                 'host': None, 'context_tokens': None}
LEGACY_BACKEND = {'kind': 'cloud', 'source': None, 'key': None, 'model': None, 'base_url': None, 'host': None,
                  'context_tokens': None}
SERVER_OK = {'state': 'ok', 'reason': None, 'url': 'http://h.example:9000/metrics', 'sampled_at': 1700000000,
             'elapsed_ms': 12, 'running': 2, 'waiting': 1, 'kv_pct': 37.5, 'gen_tps': None}
REQS = {'n': 7, 'out_tokens': 12345, 'in_tokens': 987654, 'decode_basis': 'ttft', 'decode_tps_p50': 41.27,
        'decode_tps_run': 38.5, 'ttft_p50_ms': 812, 'latency_p50_ms': 3400, 'latency_p95_ms': 9100,
        'by_type': [
            {'type': 'implement', 'n': 4, 'out_tokens': 9000, 'decode_tps': 45.0, 'ttft_p50_ms': 700,
             'latency_p50_ms': 3000, 'latency_p95_ms': 8000},
            {'type': 'check', 'n': 3, 'out_tokens': 3345, 'decode_tps': 30.04, 'ttft_p50_ms': None,
             'latency_p50_ms': 4000, 'latency_p95_ms': 9100}]}
SERVER_LABELS = ['running', 'waiting', 'KV cache', 'gen tok/s']
REQ_LABELS = ['requests', 'decode tok/s', 'TTFT p50', 'latency p50', 'tokens out']


def _llm(backend, requests=REQS, server=None, cost_estimate=False):
    return {'backend': copy.deepcopy(backend), 'requests': copy.deepcopy(requests), 'server': copy.deepcopy(server),
            'cost_estimate': cost_estimate}


def _snap(llm='absent', epic=False):
    hdr = {'resolve_state': 'running', 'cost_usd': 12.5, 'cost_usd_incl_aux': 13.0, 'cost_source': 'telemetry',
           'cost_unpriced': [], 'model': 'm-hdr'}
    sub = {'seq': 1, 'id': 't1', 'status': 'done', 'cost_usd': 1.5, 'owner': 'implement'}
    snap = {'schema': 'harness-monitor/v1', 'generated_at': 0, 'collect_ms': 1, 'mode': 'live', 'warnings': [],
            'header': hdr, 'flow': {'nodes': [], 'edges': []}, 'subtasks': {'present': True, 'rows': [sub]},
            'stages': {'x': {'calls': 1, 'wall_s': 1, 'cost_usd': 1.0, 'tokens': {}, 'billable': 0}},
            'validation': {'present': False}, 'problems': {'present': False}, 'debug_graph': {'present': False},
            'refresh_s': 60}
    if epic:
        snap['epic'] = {'present': True, 'rows': [], 'stages': [], 'total': {}}
    if llm != 'absent':
        snap['llm'] = llm
    return snap


def _run(*snaps):
    node = shutil.which('node')
    assert node, 'node not on PATH (a missing node is a test failure, not a skip)'
    r = subprocess.run([node, '-e', _STUB, str(PAGE)] + [json.dumps(s) for s in snaps],
                       capture_output=True, text=True, encoding='utf-8', timeout=60)  # node writes UTF-8 ('·')
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _no_junk(text):
    assert 'NaN' not in text and 'undefined' not in text and 'null' not in text, text


def test_llmpage_panel_local():
    many = copy.deepcopy(REQS)
    many['by_type'] = [{'type': 't%02d' % i, 'n': 20 - i, 'out_tokens': 10, 'decode_tps': 1.0, 'ttft_p50_ms': 5,
                        'latency_p50_ms': 1000, 'latency_p95_ms': 2000} for i in range(14)]
    loc, big = _run(_snap(_llm(LOCAL_BACKEND, REQS, SERVER_OK, True)),
                    _snap(_llm(LOCAL_BACKEND, many, SERVER_OK, True)))
    assert loc['display'] == ''
    assert loc['llmid'] == ['Local · Served-Model-X @ h.example:9000 · context 65,536']
    assert len(loc['legend']) == 2
    assert re.fullmatch(r'server \(vLLM /metrics, \d\d:\d\d:\d\d\)', loc['legend'][0]), loc['legend']
    assert loc['legend'][1] == 'requests (Claude Code telemetry)'
    assert loc['empty'] == []
    assert [c['l'] for c in loc['cards']] == SERVER_LABELS + REQ_LABELS
    assert [c['v'] for c in loc['cards']] == ['2', '1', '37.5%', '-', '7', '38.5', '812', '3.4 s', '12,345']
    assert [c['s'] for c in loc['cards']] == ['', '', '', '', '', 'whole run, per-request p50 41.3', 'ms', 'p95 9.1 s',
                                              'in 987,654']
    # C-CARD: only the tok/s card carries a tooltip, naming both figures
    tips = [c['t'] for c in loc['cards']]
    assert tips[5].startswith('whole run = total decode tokens / total decode time') and 'per-request p50' in tips[5]
    assert [t for i, t in enumerate(tips) if i != 5] == [''] * 8
    assert loc['th'] == ['agent type', 'model', 'requests', 'tokens out', 'tok/s', 'TTFT p50', 'p50', 'p95']
    assert loc['rows'] == [['implement', '-', '4', '9,000', '45.0', '700 ms', '3.0 s', '8.0 s'],
                           ['check', '-', '3', '3,345', '30.0', '-', '4.0 s', '9.1 s']]
    _no_junk(loc['llmText'])
    # more than 12 types: 11 rows + a "+K more" row (K = 14 - 11)
    assert len(big['rows']) == 12 and big['rows'][-1][0] == '+3 more' and big['rows'][0][0] == 't00', big['rows']
    # R6: the page script carries no literal model / host / port
    html = PAGE.read_text(encoding='utf-8')
    for lit in ('Served-Model-X', 'h.example', 'Qwen', '10.239.', ':8000'):
        assert lit not in html, lit


def test_llmpage_panel_cloud_and_legacy():
    cloud, legacy, zero, absent, legacy_reqs = _run(
        _snap(_llm(CLOUD_BACKEND, REQS, None, False)),
        _snap(_llm(LEGACY_BACKEND, None, None, False)),
        _snap(_llm(LEGACY_BACKEND, dict(REQS, n=0), None, False)),
        _snap('absent'),
        _snap(_llm(LEGACY_BACKEND, dict(REQS), None, False)))
    assert cloud['display'] == '' and cloud['llmid'] == ['Cloud · claude-x']
    assert [c['l'] for c in cloud['cards']] == REQ_LABELS
    assert not [x for x in cloud['legend'] if x.startswith('server')] and cloud['empty'] == []
    _no_junk(cloud['llmText'])
    for r in (legacy, zero, absent):
        assert r['display'] == 'none', r
        assert r['llmText'] == '' and r['cards'] == []
    # older run with request telemetry but no backend record: panel shows (as cloud), no band item
    assert legacy_reqs['display'] == '' and legacy_reqs['llmid'] == ['Cloud']
    assert not [b for b in legacy_reqs['band'] if b[0] == 'backend']


def test_llmpage_panel_server_unavailable_and_not_polled():
    unavail = dict(SERVER_OK, state='unavailable', reason='timeout after 3.0s', running=None, waiting=None, kv_pct=None)
    notp = {'state': 'not-polled', 'reason': 'dump mode'}
    nobase = {'state': 'unavailable', 'reason': 'no local_server.base_url in run_config.json'}
    a, b, c = _run(_snap(_llm(LOCAL_BACKEND, REQS, unavail, True)), _snap(_llm(LOCAL_BACKEND, REQS, notp, True)),
                   _snap(_llm(LOCAL_BACKEND, REQS, nobase, True)))
    assert a['empty'] == ['server metrics unavailable: timeout after 3.0s']
    assert b['empty'] == ['server metrics not polled (dump mode)']
    assert c['empty'] == ['server metrics unavailable: no local_server.base_url in run_config.json']
    for r in (a, b, c):
        assert [x['l'] for x in r['cards']] == REQ_LABELS, r['cards']
        assert not [x for x in r['legend'] if x.startswith('server')]
        _no_junk(r['llmText'])


def test_llmpage_panel_e2e_label():
    e2e = dict(REQS, decode_basis='e2e', decode_tps_p50=20.0, decode_tps_run=19.0, ttft_p50_ms=None)
    nul = dict(REQS, decode_basis=None, decode_tps_p50=None, decode_tps_run=None, ttft_p50_ms=None,
               latency_p50_ms=None, latency_p95_ms=None,
               by_type=[{'type': 'x', 'n': 1, 'out_tokens': 0, 'decode_tps': None, 'ttft_p50_ms': None,
                         'latency_p50_ms': None, 'latency_p95_ms': None}])
    a, b = _run(_snap(_llm(LOCAL_BACKEND, e2e, SERVER_OK, True)), _snap(_llm(LOCAL_BACKEND, nul, SERVER_OK, True)))
    tps = [c for c in a['cards'] if c['l'] == 'output tok/s']
    assert len(tps) == 1 and tps[0]['v'] == '19.0' and tps[0]['s'] == 'whole run (end-to-end), per-request p50 20.0', a['cards']
    assert tps[0]['t'].startswith('whole run = total output tokens / total request time'), tps[0]['t']
    assert not [c for c in a['cards'] if c['l'] in ('decode tok/s', 'TTFT p50')]
    tps = [c for c in b['cards'] if c['l'] == 'decode tok/s']
    assert len(tps) == 1 and tps[0]['v'] == '-' and tps[0]['s'] == '', b['cards']
    assert not [c for c in b['cards'] if c['l'] == 'TTFT p50']
    assert b['rows'] == [['x', '-', '1', '0', '-', '-', '-', '-']]
    _no_junk(a['llmText'])
    _no_junk(b['llmText'])


def test_llmpage_band_item_and_cost_est():
    loc, cloud, legacy, plain = _run(
        _snap(_llm(LOCAL_BACKEND, REQS, SERVER_OK, True), epic=True),
        _snap(_llm(CLOUD_BACKEND, REQS, None, False), epic=True),
        _snap(_llm(LEGACY_BACKEND, REQS, None, False), epic=True),
        _snap('absent', epic=True))
    keys = [k for k, _ in loc['band']]
    assert 'backend' in keys and keys.index('backend') == keys.index('model') + 1, loc['band']
    assert dict(loc['band'])['backend'] == 'Local · Served-Model-X @ h.example:9000'
    assert loc['cost'] == {'v': '$12.50 est.', 's': 'Claude list-rate estimate, not real spend'}
    assert 'cost (est.)' in loc['thStages'] and 'cost (est.)' in loc['thSub'] and 'cost (est.)' in loc['thEpic']
    assert dict(cloud['band'])['backend'] == 'Cloud'
    for r in (cloud, legacy, plain):
        assert 'est.' not in r['cost']['v'] and 'not real spend' not in r['cost']['s']
        assert 'cost' in r['thStages'] and 'cost (est.)' not in r['thStages']
        assert 'cost' in r['thSub'] and 'cost (est.)' not in r['thSub']
        assert 'cost' in r['thEpic'] and 'cost (est.)' not in r['thEpic']
    for r in (legacy, plain):
        assert 'backend' not in [k for k, _ in r['band']]


def test_llmpage_section_order():
    html = PAGE.read_text(encoding='utf-8')
    assert html.index('id="s-gauge"') < html.index('id="s-llm"') < html.index('id="s-art"')
    m = re.search(r'var TOP_KEYS=\[([^\]]*)\]', html)
    assert m and "'llm'" in m.group(1)
    assert 'renderGauges(s);renderLLM(s);renderStages(s);renderScope(s);' in html


def test_llmpage_anchor_offset():
    """DA-8: an anchored section lands below the sticky header: --hdr-h = the header's rendered height."""
    snap, = _run(_snap(_llm(LOCAL_BACKEND, REQS, SERVER_OK, True)))
    assert snap['rootVars'] == {'--hdr-h': '173px'}, snap['rootVars']
    html = PAGE.read_text(encoding='utf-8')
    assert re.search(r'section\{scroll-margin-top:var\(--hdr-h,0px\)\}', html)


HYBRID_BACKEND = {'kind': 'hybrid', 'source': 'run_config', 'key': 'm-key', 'model': 'Served-Model-X',
                  'base_url': 'http://h.example:9000', 'host': 'h.example:9000', 'context_tokens': 65536,
                  'cloud_model': 'claude-opus-x', 'cloud_alias': 'cloud-alias-x', 'local_agent_types': ['runner']}


def _side(n, out, types):
    if not n:
        return {'n': 0, 'out_tokens': 0, 'in_tokens': 0, 'decode_basis': None, 'decode_tps_p50': None,
                'decode_tps_run': None, 'ttft_p50_ms': None, 'latency_p50_ms': None, 'latency_p95_ms': None,
                'types': []}
    return {'n': n, 'out_tokens': out, 'in_tokens': out * 10, 'decode_basis': 'ttft', 'decode_tps_p50': 40.0,
            'decode_tps_run': 38.0, 'ttft_p50_ms': 800, 'latency_p50_ms': 3000, 'latency_p95_ms': 8000, 'types': types}


def _hyb_reqs(cloud=None, local=None, by_backend='default'):
    reqs = {'n': 7, 'out_tokens': 670, 'in_tokens': 6700, 'decode_basis': 'ttft', 'decode_tps_p50': 40.0,
            'decode_tps_run': 38.0, 'ttft_p50_ms': 800, 'latency_p50_ms': 3000, 'latency_p95_ms': 8000,
            'by_type': [
                {'type': 'runner', 'model': 'Served-Model-X', 'backend': 'local', 'n': 2, 'out_tokens': 170,
                 'decode_tps': 40.0, 'ttft_p50_ms': 800, 'latency_p50_ms': 3000, 'latency_p95_ms': 8000},
                {'type': 'plan', 'model': 'claude-opus-x', 'backend': 'cloud', 'n': 3, 'out_tokens': 300,
                 'decode_tps': 40.0, 'ttft_p50_ms': 800, 'latency_p50_ms': 3000, 'latency_p95_ms': 8000},
                {'type': 'research', 'model': 'claude-sonnet-x', 'backend': 'cloud', 'n': 2, 'out_tokens': 200,
                 'decode_tps': 40.0, 'ttft_p50_ms': 800, 'latency_p50_ms': 3000, 'latency_p95_ms': 8000}]}
    reqs['by_backend'] = ({'cloud': cloud or _side(5, 500, ['plan', 'research']),
                           'local': local or _side(2, 170, ['runner'])} if by_backend == 'default' else by_backend)
    return reqs


def test_llmpage_panel_hybrid():
    hyb, no_cloud, no_reqs, no_bb, no_lat = _run(
        _snap(_llm(HYBRID_BACKEND, _hyb_reqs(), SERVER_OK, False), epic=True),
        _snap(_llm(HYBRID_BACKEND, _hyb_reqs(cloud=_side(0, 0, [])), SERVER_OK, False)),
        _snap(_llm(dict(HYBRID_BACKEND, cloud_model=None), None, SERVER_OK, False), epic=True),
        _snap(_llm(HYBRID_BACKEND, _hyb_reqs(by_backend=None), SERVER_OK, False)),
        _snap(_llm(dict(HYBRID_BACKEND, local_agent_types=None), _hyb_reqs(), SERVER_OK, False)))
    assert hyb['display'] == ''
    assert dict(hyb['band'])['backend'] == 'Hybrid · cloud claude-opus-x + local Served-Model-X'
    assert hyb['llmid'] == ['Hybrid', 'cloud claude-opus-x (alias cloud-alias-x)',
                            'local Served-Model-X @ h.example:9000 · context 65,536']
    assert len([x for x in hyb['legend'] if x.startswith('server')]) == 1
    assert 'cloud requests (Claude Code telemetry)' in hyb['legend'] and 'local requests (Claude Code telemetry)' in hyb['legend']
    leg = {pi: [t for p, t in hyb['paneLegend'] if p == pi] for pi in (-1, 0, 1)}
    assert leg[-1] == ['all requests: 7 · tokens out 670 · in 6,700'], leg
    assert leg[0] == ['agent types: plan, research', 'cloud requests (Claude Code telemetry)'], leg
    assert leg[1][0] == 'agent types: runner (LOCAL_AGENT_TYPES)' and leg[1][-1] == 'local requests (Claude Code telemetry)', leg
    assert re.fullmatch(r'server \(vLLM /metrics, \d\d:\d\d:\d\d\)', leg[1][1]), leg
    assert hyb['th'][:3] == ['agent type', 'model', 'requests']
    assert [r[:3] for r in hyb['rows']] == [['runner', 'local Served-Model-X', '2'], ['plan', 'cloud claude-opus-x', '3'],
                                            ['research', 'cloud claude-sonnet-x', '2']]
    # RT-2: each pane carries its own side's figures, never the top-level ones
    pane = {pi: {c['l']: c['v'] for c in hyb['cards'] if c['pane'] == pi} for pi in (0, 1)}
    assert pane[0]['requests'] == '5' and pane[0]['tokens out'] == '500', pane
    assert pane[1]['requests'] == '2' and pane[1]['tokens out'] == '170' and pane[1]['running'] == '2', pane
    assert not [c for c in hyb['cards'] if c['pane'] == -1], hyb['cards']
    assert '7' not in pane[0].values() and '7' not in pane[1].values() and '670' not in pane[0].values()
    _no_junk(hyb['llmText'])
    # a side with no request shows its own empty note, the other side keeps its cards
    assert [t for p, t in no_cloud['paneEmpty'] if p == 0] == ['no cloud request telemetry yet']
    assert [c['v'] for c in no_cloud['cards'] if c['pane'] == 1 and c['l'] == 'requests'] == ['2']
    _no_junk(no_cloud['llmText'])
    # RT-5: no request telemetry at all / no by_backend: both panes stay, empty notes, band from the alias
    assert dict(no_reqs['band'])['backend'] == 'Hybrid · cloud cloud-alias-x + local Served-Model-X'
    assert [t for p, t in no_reqs['paneEmpty'] if p in (0, 1)] == ['no cloud request telemetry yet', 'no local request telemetry yet']
    assert no_reqs['th'] == [] and no_reqs['rows'] == []
    assert not [x for x in no_reqs['legend'] if x.startswith('all requests')]
    _no_junk(no_reqs['llmText'])
    assert [t for p, t in no_bb['paneEmpty'] if p in (0, 1)] == ['no cloud request telemetry yet', 'no local request telemetry yet']
    assert no_bb['th'][:2] == ['agent type', 'model'] and len(no_bb['rows']) == 3
    _no_junk(no_bb['llmText'])
    # RT-6: local_agent_types null: the LOCAL legend lists by_backend.local.types
    assert [t for p, t in no_lat['paneLegend'] if p == 1][0] == 'agent types: runner'
    _no_junk(no_lat['llmText'])


def test_llmpage_model_column():
    by_type = [{'type': 'implement', 'model': 'claude-x', 'n': 4, 'out_tokens': 9000, 'decode_tps': 45.0,
                'ttft_p50_ms': 700, 'latency_p50_ms': 3000, 'latency_p95_ms': 8000},
               {'type': 'check', 'n': 3, 'out_tokens': 3345, 'decode_tps': 30.04, 'ttft_p50_ms': None,
                'latency_p50_ms': 4000, 'latency_p95_ms': 9100}]
    reqs = dict(REQS, by_type=by_type)
    cloud, local = _run(_snap(_llm(CLOUD_BACKEND, reqs, None, False)),
                        _snap(_llm(LOCAL_BACKEND, reqs, SERVER_OK, True)))
    for r in (cloud, local):
        assert r['th'][:3] == ['agent type', 'model', 'requests'], r['th']
        assert [row[1] for row in r['rows']] == ['claude-x', '-'], r['rows']
        assert [row[2] for row in r['rows']] == ['4', '3']
        _no_junk(r['llmText'])
