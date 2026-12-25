# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""L15 (page half): static monitor page contract."""
import re
from pathlib import Path

PAGE = Path(__file__).resolve().parent.parent / 'scripts' / 'static' / 'index.html'
TOP_KEYS = ['schema', 'generated_at', 'collect_ms', 'mode', 'warnings', 'header', 'flow', 'epic_bar',
            'subtasks', 'validation', 'problems', 'skills_used', 'skills_by_stage', 'live_evidence', 'debug_graph', 'refresh_s']
HEADER_FIELDS = ['build', 'run_url', 'env', 'issue', 'model', 'task', 'resolve_state', 'elapsed_s',
                 'stop_reason', 'cost_usd', 'cost_usd_incl_aux', 'cost_limit_usd', 'timeout_h',
                 'plan_review_fail', 'code_review_fail', 'result_review_fail', 'problems_fixed',
                 'problems_open', 'cases_pass', 'cases_total', 'gate_clear', 'head_commit', 'repo_head',
                 'main_model',
                 'current_agents', 'last_activity_age_s', 'compactions', 'pending_records',
                 'cost_source', 'cost_unpriced',
                 'ctx_main_pct', 'ctx_main_tokens', 'ctx_main_window', 'ctx_sub', 'compactions_main',
                 'compactions_sub', 'compactions_sub_by']


def _text():
    return PAGE.read_text(encoding='utf-8')


def test_static_has_no_external_refs():
    t = _text()
    pats = [r"""(?:src|href)\s*=\s*["']?\s*https?://""", r'@import[^;]*https?://', r'url\([^)]*https?://']
    for p in pats:
        assert not re.search(p, t, re.I), p
    assert not re.search(r'<link\b', t, re.I)
    assert not re.search(r'<script[^>]+\bsrc=', t, re.I)


def test_page_contract():
    t = _text()
    tags = re.findall(r'<script\b[^>]*id="snapshot"[^>]*>(.*?)</script>', t, re.S)
    assert len(tags) == 1 and tags[0] == ''
    assert '<script id="snapshot" type="application/json"></script>' in t
    assert not re.search(r'innerHTML\s*=', t)
    js = t[t.rindex('<script>'):]
    for k in TOP_KEYS + HEADER_FIELDS:
        assert re.search(r'\b%s\b' % re.escape(k), js), k


def test_stale_badge_live_only_and_epoch_seconds():
    js = _text()[_text().rindex('<script>'):]
    assert "typeof g==='number'?g*1000" in js  # generated_at is epoch seconds (collect.py)
    assert '!staticMode&&' in js  # final (embedded) page never shows STALE


# ---- stub-DOM render (node): flow layout + row highlighting on the debugging fixture ----
_STUB = r"""
const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync(process.argv[1],'utf8');
const snap=html.match(/<script id="snapshot" type="application\/json">([\s\S]*?)<\/script>/)[1];
const js=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].pop()[1];
class N{constructor(t){this.tag=t;this.children=[];this.attrs={};this.style={};this._t='';this.className='';}
 appendChild(c){this.children.push(c);return c;} removeChild(c){this.children=this.children.filter(x=>x!==c);}
 querySelectorAll(){return [];}
 get firstChild(){return this.children[0]||null;} get lastChild(){return this.children[this.children.length-1]||null;}
 setAttribute(k,v){this.attrs[k]=String(v);} set textContent(v){this._t=String(v);this.children=[];}
 get textContent(){return this._t+this.children.map(c=>c.textContent).join('');}}
const ids={};['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg','s-epic','leg-epic','t-epic'].forEach(i=>ids[i]=new N('div'));
ids.snapshot={textContent:snap};
vm.runInNewContext(js,{document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
 createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:{},
 fetch:()=>new Promise(()=>{}),setInterval:()=>0,Date,JSON,Math,Number,String,isNaN,Object});
function walk(n,f){f(n);n.children.forEach(c=>walk(c,f));}
const svg=ids.flowwrap.children[0],boxes=[],rows=[];
walk(svg,n=>{if(n.tag==='g'&&n.attrs['data-id']!==undefined){const m=n.attrs.transform.match(/translate\(([-\d.]+),([-\d.]+)\)/);boxes.push([+m[1],+m[2]]);}});
walk(ids['t-sub'],n=>{if(n.tag==='tr')rows.push([n.className,n.children[1].textContent]);});
const vc={th:[],rows:[]};
walk(ids['t-vc'],n=>{if(n.tag==='th')vc.th.push(n.textContent);if(n.tag==='tr'&&n.children[0]&&n.children[0].tag==='td')vc.rows.push(n.children.map(c=>c.textContent));});
console.log(JSON.stringify({w:+svg.attrs.width,h:+svg.attrs.height,boxes,rows,hdr:ids.hdr.textContent,vc}));
"""


def test_render_fixture_layout_and_running_rows(tmp_path):
    import importlib.util
    import json
    import shutil
    import subprocess
    import sys
    import time
    import pytest
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    here = Path(__file__).resolve().parent
    spec = importlib.util.spec_from_file_location('make_fixture', here / 'fixtures' / 'make_fixture.py')
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    root = tmp_path / 'fx'
    mf.build(root, 'debugging', time.time())
    hm = PAGE.parent.parent
    out = tmp_path / 'out'
    subprocess.run([sys.executable, str(hm / 'server.py'), '--home', str(root / 'home'), '--laiath',
                    str(root / 'laiath'), '--artifacts', str(root / 'artifacts'), '--out', str(out), '--once',
                    '--path-map', f'/work/laiath={root / "laiath"},/work/home={root / "home"}'],
                   check=True, timeout=120)
    page = tmp_path / 'final.html'
    subprocess.run([sys.executable, str(hm / 'render_static.py'), '--snapshot', str(out / 'snapshot.json'),
                    '--out', str(page)], check=True, timeout=60)
    r = subprocess.run([node, '-e', _STUB, str(page)], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    boxes = d['boxes']
    assert len(boxes) >= 10
    for x, y in boxes:  # 130x34 boxes inside the svg
        assert x >= 0 and y >= 0 and x + 130 <= d['w'] and y + 34 <= d['h']
    for i, (ax, ay) in enumerate(boxes):
        for bx, by in boxes[i + 1:]:
            assert abs(ax - bx) >= 130 or abs(ay - by) >= 34, 'flow node boxes overlap'
    assert ['running', 't11'] in d['rows']  # in_progress subtask highlighted
    assert 'STALE' not in d['hdr']
    # gap 8: validation column is `reruns` = max(0, run_count - 1), not raw runs
    assert 'reruns' in d['vc']['th'] and 'runs' not in d['vc']['th']
    col = d['vc']['th'].index('reruns')
    by_id = {r[0]: r[col] for r in d['vc']['rows']}
    assert by_id['C02'] == '4' and by_id['C01'] == '0' and by_id['C03'] == '0'  # run_count 5 / 1 / 0


def test_validation_legend_and_reruns_column():
    t = _text()
    assert "{h:'reruns',f:function(r){return Math.max(0,r.run_count-1);},cls:'nw'}" in t
    assert "h:'runs'" not in t
    assert 'reruns = runs after the first' in t
    assert "r.running||r.status==='running'" in t  # subtask rows honour the joined agent-running flag


def test_poll_scheduled_from_refresh_s():
    t = _text()
    assert 'setInterval(poll' not in t
    assert 'refresh_s' in t and 'setTimeout(poll' in t
    assert 'Math.max(2,' in t and 'Math.min(600,' in t


_COST_STUB = r"""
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
const out=[];
for(const src of [process.argv[2],process.argv[3]]){
  const ids={};['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg','s-epic','leg-epic','t-epic'].forEach(i=>ids[i]=new N('div'));
  ids.snapshot={textContent:src};
  vm.runInNewContext(js,{document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
   createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:{},
   fetch:()=>new Promise(()=>{}),setInterval:()=>0,Date,JSON,Math,Number,String,isNaN,Object});
  let card=null,th=[],cells=[];
  walk(ids.hdr,n=>{if(n.className==='card'&&n.children[0]&&n.children[0].textContent==='cost')card=n.children[1];});
  walk(ids['t-sub'],n=>{if(n.tag==='th')th.push(n.textContent);if(n.tag==='tr'&&n.children[0]&&n.children[0].tag==='td')cells.push(n.children.map(c=>c.textContent));});
  out.push({card:card.textContent,small:card.children[0].textContent,th,cells});
}
console.log(JSON.stringify(out));
"""


def _cost_snap(source):
    import json
    hdr = {'resolve_state': 'running', 'cost_usd': 12.5, 'cost_usd_incl_aux': 13.0, 'cost_source': source,
           'cost_unpriced': ['claude-fable-5-1'] if source == 'estimate' else []}
    sub = {'seq': 1, 'id': 't1', 'status': 'done', 'cost_usd': 1.5, 'owner': 'implement'}
    snap = {'schema': 'harness-monitor/v1', 'generated_at': 0, 'collect_ms': 1, 'mode': 'live', 'warnings': [],
            'header': hdr, 'flow': {'nodes': [], 'edges': []}, 'subtasks': {'present': True, 'rows': [sub]},
            'validation': {'present': False}, 'problems': {'present': False}, 'debug_graph': {'present': False},
            'refresh_s': 60}
    return json.dumps(snap)


_POLL_STUB = _COST_STUB.split('const out=[];')[0] + r"""
(async()=>{
const res={};
for(const [k,rs] of [['none',null],['one',1],['big',5000]]){
  const snap=JSON.parse(process.argv[2]);delete snap.refresh_s;if(rs!==null)snap.refresh_s=rs;
  const ids={};['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg','s-epic','leg-epic','t-epic'].forEach(i=>ids[i]=new N('div'));
  ids.snapshot={textContent:''};
  const delays=[];
  vm.runInNewContext(js,{document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
   createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:{},
   fetch:()=>Promise.resolve({json:()=>snap}),setInterval:()=>0,setTimeout:(f,d)=>{delays.push(d);return 0;},
   Date,JSON,Math,Number,String,isNaN,Object});
  for(let i=0;i<20;i++)await new Promise(r=>setImmediate(r));
  res[k]=delays;
}
console.log(JSON.stringify(res));
})();
"""


def test_poll_delay_from_refresh_s_behaviour():
    import json
    import shutil
    import subprocess
    import pytest
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    r = subprocess.run([node, '-e', _POLL_STUB, str(PAGE), _cost_snap('telemetry')],
                       capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d['none'][0] == 60000 and d['one'][0] == 2000 and d['big'][0] == 600000, d


def test_cost_estimate_labels(tmp_path):
    import json
    import shutil
    import subprocess
    import pytest
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    r = subprocess.run([node, '-e', _COST_STUB, str(PAGE), _cost_snap('estimate'), _cost_snap('telemetry')],
                       capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    est, tel = json.loads(r.stdout)
    assert est['card'].endswith(' est.') or ' est.' in est['card']
    assert 'unpriced: claude-fable-5-1' in est['small'] and 'incl aux' not in est['small']
    assert 'cost (est.)' in est['th'] and est['cells'][0][est['th'].index('cost (est.)')].startswith('~')
    assert '(incl aux ' in tel['small'] and 'est.' not in tel['card']
    assert 'cost' in tel['th'] and 'cost (est.)' not in tel['th']


# ---- epic section (V04): snapshot built by epic_view.build over epic.py-generated dirs ----
_EPIC_STUB = _COST_STUB.split('const out=[];')[0] + r"""
const withEl=process.argv[3]==='1';
const ids={};['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg'].forEach(i=>ids[i]=new N('div'));
if(withEl)['s-epic','leg-epic','t-epic'].forEach(i=>ids[i]=new N('div'));
ids.snapshot={textContent:process.argv[2]};
vm.runInNewContext(js,{document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
 createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:{},
 fetch:()=>new Promise(()=>{}),setInterval:()=>0,Date,JSON,Math,Number,String,isNaN,Object});
const th=[],rows=[];let imgs=0;
if(withEl){walk(ids['t-epic'],n=>{if(n.tag==='th')th.push(n.textContent);if(n.tag==='img')imgs++;
 if(n.tag==='tr'&&n.children[0]&&n.children[0].tag==='td')rows.push({cls:n.className,cells:n.children.map(c=>c.textContent),cellCls:n.children.map(c=>c.className)});});}
const byid={};if(withEl)walk(ids['t-epic'],n=>{if(n.attrs&&n.attrs.id)byid[n.attrs.id]={t:n.textContent,c:n.className};});
console.log(JSON.stringify({th,rows,imgs,byid,text:withEl?ids['t-epic'].textContent:'',display:withEl?ids['s-epic'].style.display:null,hdr:ids.hdr.textContent,leg:withEl?ids['leg-epic'].children.map(c=>c.textContent):[]}));
"""


def _epic_page(tmp_path, with_el=True, mutate=None):
    import json
    import shutil
    import subprocess
    import sys
    import pytest
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import epic_fixtures
    ep = epic_fixtures.snapshot_epic(tmp_path)
    if mutate:
        mutate(ep)
    snap = json.loads(_cost_snap('telemetry'))
    snap['epic'] = ep
    r = subprocess.run([node, '-e', _EPIC_STUB, str(PAGE), json.dumps(snap), '1' if with_el else '0'],
                       capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    return ep, json.loads(r.stdout)


def _epic_row(d, stage, session):
    for r in d['rows']:
        if r['cells'][0] == stage and r['cells'][2] == session:
            return r
    raise AssertionError((stage, session))


def test_epic_link_columns(tmp_path):
    ep, d = _epic_page(tmp_path)
    assert d['th'] == ['stage', 'feature', 'session', 'path', 'score', 'task', 'status', 'verdict', 'commit',
                       'base commit', 'inherits from', 'cost', 'span']
    assert d['display'] == ''
    rows = {(r['stage'], r['session']): r for r in ep['rows']}
    q2 = rows[('S2', 'quality')]
    cells = _epic_row(d, 'S2', 'quality')['cells']
    assert cells[5] == q2['task'] and cells[8] == q2['commit'][:8]
    assert cells[9].startswith(q2['base_commit'][:8]) and ('[%s]' % q2['base_link']) in cells[9]
    assert 'S1:' in cells[10]
    assert cells[3] == '' and cells[4] == ''  # model epic: empty path / score cells

    # inherits.testset / smoke_cases text (RT-15): a mutated copy of the same generated snapshot
    def mut(e):
        for r in e['rows']:
            if r['stage'] == 'S2' and r['session'] == 'quality':
                r['inherits'] = {'testset': 'ts-inherited.yaml', 'smoke_cases': ['SMK-1', 'SMK-2']}
    _, d2 = _epic_page(tmp_path / 'm', mutate=mut)
    c2 = _epic_row(d2, 'S2', 'quality')['cells'][10]
    assert 'testset ts-inherited.yaml' in c2 and 'smoke SMK-1, SMK-2' in c2

    # path epic: path / path_parts / score_total cells
    def mutp(e):
        for r in e['rows']:
            if r['stage'] == 'S1':
                r['path'], r['path_parts'], r['score_total'] = 'spec_solo', ['spec_solo'], 36
            elif r['stage'] == 'S2' and r['session'] == 'quality':
                r['path'], r['path_parts'], r['score_total'] = 'batch', ['cb_ar', 'cb_spec'], 7.5
    _, d3 = _epic_page(tmp_path / 'p', mutate=mutp)
    c3 = _epic_row(d3, 'S2', 'quality')['cells']
    assert c3[3] == 'batch (cb_ar+cb_spec)' and c3[4] == '7.5'
    s1 = [r for r in d3['rows'] if r['cells'][0] == 'S1' and r['cells'][2] != 'subtotal'][0]['cells']
    assert s1[3] == 'spec_solo (spec_solo)' and s1[4] == '36'


def test_epic_rollup_rows(tmp_path):
    ep, d = _epic_page(tmp_path)
    subs = [r for r in d['rows'] if r['cls'].startswith('sub')]
    assert [r['cells'][0] for r in subs] == [s['stage'] for s in ep['stages']]
    assert all(r['cells'][2] == 'subtotal' for r in subs)
    tot = [r for r in d['rows'] if r['cls'] == 'total']
    assert len(tot) == 1 and tot[0]['cells'][0] == 'total'
    assert tot[0]['cells'][11] == '-'  # no cost: a dash, never 0

    def mut(e):
        e['total']['cost_usd'] = 2.5
        e['total']['cost_missing'] = 3
        e['stages'][0]['cost_usd'] = 1.0
        e['stages'][0]['cost_missing'] = 1
        e['unbound'] = {'sessions': 2, 'cost_usd': 0.5, 'cost_missing': 0}
    _, d2 = _epic_page(tmp_path / 'm', mutate=mut)
    tot2 = [r for r in d2['rows'] if r['cls'] == 'total'][0]
    assert tot2['cells'][11] == '$2.50 (partial, 3 without cost)'
    sub2 = [r for r in d2['rows'] if r['cls'].startswith('sub')][0]
    assert 'partial, 1 without cost' in sub2['cells'][11]
    assert 'unbound: 2 sessions' in d2['text']


def test_epic_strings_textcontent_only(tmp_path):
    bad = '<img src=x onerror=alert(1)>'

    def mut(e):
        for r in e['rows']:
            if r['waiver']:
                r['waiver']['user_quote'] = bad
    _, d = _epic_page(tmp_path, mutate=mut)
    assert d['imgs'] == 0
    assert bad in d['text']


def test_page_without_epic_element(tmp_path):
    _, d = _epic_page(tmp_path, with_el=False)
    assert d['hdr']  # render ran to completion with no s-epic / t-epic element


def test_epic_verdict_cells(tmp_path):
    ep, d = _epic_page(tmp_path)
    rows = {(r['stage'], r['session']): r for r in ep['rows']}
    skipped = _epic_row(d, 'S1', 'perf')
    assert skipped['cells'][7] == 'skipped' and 'v-skipped' in skipped['cellCls'][7]
    assert skipped['cells'][11] == '' and skipped['cells'][12] == ''
    sr = rows[('S1', 'perf')]['skip_reason']
    if sr:
        assert 'skipped: ' + sr in d['text']
    perf = _epic_row(d, 'S2', 'perf')
    w = rows[('S2', 'perf')]['waiver']
    assert perf['cells'][7] == 'waived' and 'v-waived' in perf['cellCls'][7]
    assert w['by'] in d['text'] and w['user_quote'] in d['text'] and str(w['at']) in d['text']
    assert _epic_row(d, 'S2', 'quality')['cells'][7] == 'n/a'
    assert 'known limits: ' + rows[('S2', 'perf')]['known_limits'][0] in d['text']

    def mut(e):
        for r in e['rows']:
            r['waiver'] = None
            if r['stage'] == 'S2' and r['session'] == 'perf':
                r['perf']['verdict'] = 'shortfall'
    _, d2 = _epic_page(tmp_path / 's', mutate=mut)
    sp = _epic_row(d2, 'S2', 'perf')
    assert sp['cells'][7] == 'shortfall' and 'v-shortfall' in sp['cellCls'][7]
    for v in ('met', 'pending'):
        def mv(e, v=v):
            for r in e['rows']:
                if r['stage'] == 'S2' and r['session'] == 'perf':
                    r['perf']['verdict'] = v
        _, d3 = _epic_page(tmp_path / v, mutate=mv)
        c = _epic_row(d3, 'S2', 'perf')
        assert c['cells'][7] == v and ('v-' + v) in c['cellCls'][7]


def test_epic_verdict_class_and_plural(tmp_path):
    import re
    html = PAGE.read_text(encoding='utf-8') if hasattr(PAGE, 'read_text') else open(PAGE, encoding='utf-8').read()
    # cause of the missing colour: `tr.done td` / `tr.running td` (specificity 0,1,2) beat a bare `.v-x` (0,1,0);
    # the verdict rules must be `tr td.v-x` and no bare `.v-x{` rule may remain
    for v in ('met', 'shortfall', 'waived', 'pending', 'skipped', 'na'):
        assert re.search(r'tr td\.v-%s[{,]' % v, html), v
    assert not re.search(r'(^|[}\s,])\.v-(met|shortfall|waived|pending|skipped|na)\s*[{,]', html)
    ep, d = _epic_page(tmp_path)
    for r in d['rows']:
        if r['cls'] in ('total', 'detail') or len(r['cells']) < 8 or r['cells'][2] == 'subtotal':
            continue
        assert 'v-' + re.sub(r'[^a-z]', '', r['cells'][7]) in r['cellCls'][7]
    assert len(d['leg']) >= 2 + 5
    for w in ('met', 'shortfall', 'waived', 'pending', 'n/a'):
        assert any('verdict ' in x and w in x for x in d['leg']), w

    def mut(n):
        def f(e):
            e['unbound'] = {'sessions': n, 'cost_usd': 0.5, 'cost_missing': 0}
            e['total']['sessions'] = n
        return f
    _, d1 = _epic_page(tmp_path / 'one', mutate=mut(1))
    assert 'unbound: 1 session outside' in d1['text'] and '1 sessions' not in d1['text']
    tot = [r for r in d1['rows'] if r['cls'] == 'total'][0]
    assert tot['cells'][2] == '1 session'
    _, d2 = _epic_page(tmp_path / 'two', mutate=mut(2))
    assert 'unbound: 2 sessions outside' in d2['text']
    assert [r for r in d2['rows'] if r['cls'] == 'total'][0]['cells'][2] == '2 sessions'


# ---- C-PAGE (V05): source line, combined-session line, cur / nreq classes, why detail rows ----
def _plain_rows(d):
    return [r for r in d['rows'] if r['cls'] not in ('total', 'detail') and not r['cls'].startswith('sub')
            and len(r['cells']) > 7]


def test_epic_source_line(tmp_path):
    _, d = _epic_page(tmp_path)
    assert d['byid']['epic-src']['t'] == 'sessions from: epic (handoff.json)'
    assert 'epic-merged' not in d['byid']

    def road(e):
        e['source'] = 'scope-roadmap'
    _, d2 = _epic_page(tmp_path / 'r', mutate=road)
    assert d2['byid']['epic-src']['t'] == 'sessions from: scope roadmap (no epic created)'
    assert d2['display'] == '' and 'epic-merged' not in d2['byid']

    def old(e):  # a snapshot with no `source` key (older collector): no line, section still renders
        e.pop('source', None)
    _, d3 = _epic_page(tmp_path / 'o', mutate=old)
    assert 'epic-src' not in d3['byid'] and len(_plain_rows(d3)) > 0


def test_epic_merged_highlight_classes(tmp_path):
    ep0, _ = _epic_page(tmp_path / 'b')
    cur_keys = {(r['stage'], r['session']) for r in ep0['rows'][:2]}

    def mut(e):
        e['source'] = 'scope-roadmap'
        e['merged'] = {'selected': 2, 'total': len(e['rows']), 'at': '2026-11-08T00:00:00Z', 'by': 'headless'}
        for r in e['rows']:
            if (r['stage'], r['session']) in cur_keys:
                r['current'], r['status'] = True, 'in_progress'
            else:
                r['current'], r['status'] = False, 'not_requested'
    ep, d = _epic_page(tmp_path, mutate=mut)
    assert d['byid']['epic-merged']['t'] == 'combined session (headless): 2 of %d sessions done in this session' % len(ep['rows'])
    plain = _plain_rows(d)
    assert len(plain) == len(ep['rows'])
    for r in plain:
        key = (r['cells'][0], r['cells'][2])
        cls = r['cls'].split()
        if key in cur_keys:
            assert 'cur' in cls and 'nreq' not in cls and r['cells'][6] == 'in_progress', r
        else:
            assert 'nreq' in cls and 'cur' not in cls and r['cells'][6] == 'not_requested', r
    assert any('done in this session' in x for x in d['leg']) and any('not requested' in x for x in d['leg'])
    # CSS: both classes are styled, and the highlight differs from the plain row background
    html = PAGE.read_text(encoding='utf-8')
    assert 'tr.cur td{background:' in html and 'tr.nreq td{color:' in html


def test_epic_merged_detail_rows_textcontent(tmp_path):
    bad = '<img src=x onerror=alert(1)>'

    def mut(e):
        rs = [r for r in e['rows'] if not r.get('skip_reason')]
        a, b, c = rs[0], rs[1], rs[2]
        a.update(current=True, why='request', quote='<b>prefix cache</b> please', reason=None)
        b.update(current=True, why='dependency', quote=None, reason='needed by S2/quality')
        c.update(current=False, why=None, quote=None, reason=bad, status='not_requested')
    ep, d = _epic_page(tmp_path, mutate=mut)
    details = [r['cells'][0] for r in d['rows'] if r['cls'] == 'detail']
    assert 'in request: "<b>prefix cache</b> please"' in details
    assert 'needed by S2/quality' in details and 'needed by needed by' not in d['text']
    assert 'not in request: ' + bad in details
    assert d['imgs'] == 0  # text only: the markup in a quote / reason is never parsed


def test_epic_mode_current_row_class(tmp_path):
    ep0, _ = _epic_page(tmp_path / 'b')
    pick = ep0['rows'][1]

    def mut(e):  # interactive epic: no merge record, the bound child's row is current
        for r in e['rows']:
            r['current'] = (r['stage'], r['session']) == (pick['stage'], pick['session'])
    _, d = _epic_page(tmp_path, mutate=mut)
    plain = _plain_rows(d)
    cur = [r for r in plain if 'cur' in r['cls'].split()]
    assert len(cur) == 1 and [cur[0]['cells'][0], cur[0]['cells'][2]] == [pick['stage'], pick['session']]
    assert not [r for r in plain if 'nreq' in r['cls'].split()]
    assert 'epic-merged' not in d['byid'] and d['byid']['epic-src']['t'] == 'sessions from: epic (handoff.json)'


# ---- epic bar (live page only) ----
_BAR_STUB = r"""
const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync(process.argv[1],'utf8');
const mode=process.argv[2],snaps=JSON.parse(process.argv[3]),noBar=process.argv[4]==='nobar';
const js=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].pop()[1];
class N{constructor(t){this.tag=t;this.children=[];this.attrs={};this.style={};this._t='';this.className='';this.href=null;}
 appendChild(c){this.children.push(c);return c;} removeChild(c){this.children=this.children.filter(x=>x!==c);}
 querySelectorAll(){return [];}
 get firstChild(){return this.children[0]||null;} get lastChild(){return this.children[this.children.length-1]||null;}
 setAttribute(k,v){this.attrs[k]=String(v);} set textContent(v){this._t=String(v);this.children=[];}
 get textContent(){return this._t+this.children.map(c=>c.textContent).join('');}}
const ids={};['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg','s-epic','leg-epic','t-epic'].forEach(i=>ids[i]=new N('div'));
if(!noBar)ids.epicbar=new N('div');
ids.snapshot={textContent:mode==='static'?JSON.stringify(snaps[0]):''};
const queue=snaps.slice();let cb=null;const warns=[];
const ctx={document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
 createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:{},
 fetch:()=>{const s=queue.length>1?queue.shift():queue[0];return Promise.resolve({headers:{get:()=>null},json:()=>s});},
 setTimeout:f=>{cb=f;return 0;},clearTimeout:()=>{},sessionStorage:{},console:{warn:m=>warns.push(String(m))},
 setInterval:()=>0,Date,JSON,Math,Number,String,isNaN,Object,Array};
vm.runInNewContext(js,ctx);
const at=(c,k)=>c.attrs[k]===undefined?null:c.attrs[k];
const dump=()=>ids.epicbar?ids.epicbar.children.map(c=>({tag:c.tag,cls:c.className,k:at(c,'data-k'),state:at(c,'data-state'),cur:at(c,'aria-current'),href:c.href,text:c.textContent})):null;
(async()=>{
 const out=[];
 const rounds=mode==='rerender'?snaps.length:1;
 for(let i=0;i<rounds;i++){
  await new Promise(r=>setImmediate(r));
  out.push(dump());
  if(cb){const f=cb;cb=null;f();}
 }
 console.log(JSON.stringify({bars:out,hdr:ids.hdr.children.length,warns}));
})();
"""

_FLOW = 'https://ci.example/job/16/Epic_20Flow/'


def _bar(current, **kw):
    d = {'schema': 'laiath.epic-live-bar/v1', 'build': '16', 'issue': 74, 'state': 'running', 'flow_url': _FLOW,
         'current': current,
         'sessions': [
             {'k': 0, 'state': 'done', 'page': _FLOW + 'sessions/s0/index.html', 'report': 'https://ci.example/r0'},
             {'k': 1, 'state': 'done', 'page': _FLOW + 'sessions/s1/index.html', 'report': None},
             {'k': 2, 'state': 'running', 'page': None, 'report': None},
             {'k': 3, 'state': 'pending', 'page': None, 'report': None}]}
    d.update(kw)
    return d


def _snap(bar):
    return {'schema': 'harness-monitor/v1', 'header': {}, 'refresh_s': 2, 'epic_bar': bar}


def _run_bar(mode, snaps, nobar=False):
    import json
    import shutil
    import subprocess
    import pytest
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    r = subprocess.run([node, '-e', _BAR_STUB, str(PAGE), mode, json.dumps(snaps)] + (['nobar'] if nobar else []),
                       capture_output=True, text=True, encoding='utf-8', timeout=60)  # node writes UTF-8 ('←', '·')
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_epic_bar_live_renders_chips():
    d = _run_bar('live', [_snap(_bar(2))])
    kids = d['bars'][0]
    assert kids[0]['tag'] == 'a' and kids[0]['cls'] == 'back' and kids[0]['href'] == _FLOW
    assert kids[0]['text'] == '← Epic flow'
    assert kids[2]['cls'] == 'lbl' and kids[2]['text'] == 'Epic #74 running · epic build #16'
    chips = [c for c in kids if 'chip' in c['cls'].split()]
    assert [c['k'] for c in chips] == ['0', '1', '2', '3']
    assert chips[2]['text'].endswith(' (this page)') and chips[2]['cur'] == 'page'
    assert [c['text'].endswith('(this page)') for c in chips] == [False, False, True, False]
    assert [c['tag'] for c in chips] == ['a', 'a', 'span', 'span']
    assert chips[0]['href'].endswith('sessions/s0/index.html') and chips[1]['href'].endswith('sessions/s1/index.html')
    reps = [i for i, c in enumerate(kids) if c['cls'] == 'rep']
    assert len(reps) == 1 and kids[reps[0] - 1]['k'] == '0' and kids[reps[0]]['href'] == 'https://ci.example/r0'


def test_epic_bar_hidden_in_static_snapshot():
    assert _run_bar('static', [_snap(_bar(2))])['bars'][0] == []
    assert _run_bar('live', [_snap(None)])['bars'][0] == []
    d = _run_bar('live', [_snap(_bar(2))], nobar=True)  # old stub without the epicbar id
    assert d['bars'][0] is None and d['hdr'] >= 0


def test_epic_bar_page_contract():
    t = _text()
    assert t.index('id="epicbar"') < t.index('id="hdr"')
    assert '#epicbar:empty{display:none}' in t
    rule = re.search(r'#epicbar\{[^}]*\}', t).group(0)
    assert 'position:sticky' not in rule and 'position:fixed' not in rule


def test_epic_bar_rerender_and_transition():
    d = _run_bar('rerender', [_snap(_bar(2)), _snap(_bar(2)), _snap(_bar(0))])
    for kids in d['bars'][:2]:
        assert len([c for c in kids if 'chip' in c['cls'].split()]) == 4
        assert len([c for c in kids if c['cls'] == 'back']) == 1
        assert len([c for c in kids if c['text'].endswith('(this page)')]) == 1
    last = [c for c in d['bars'][2] if c['text'].endswith('(this page)')]
    assert len(last) == 1 and last[0]['k'] == '0'
    assert len([c for c in d['bars'][2] if c['cls'] == 'back']) == 1


def test_epic_bar_bad_shape_no_throw():
    d = _run_bar('live', [_snap({'sessions': [], 'current': 7})])
    assert d['hdr'] > 0 and d['bars'][0] is not None
    d = _run_bar('live', [_snap({'sessions': [{'k': 0, 'state': 'running', 'page': None,
                                               'report': 'https://x/r'}], 'current': 0})])
    kids = d['bars'][0]
    i = [n for n, c in enumerate(kids) if 'chip' in c['cls'].split()]
    assert len(i) == 1 and kids[i[0]]['tag'] == 'span' and kids[i[0] + 1]['cls'] == 'rep'
    assert d['hdr'] > 0


def test_epic_bar_bundle_patch_anchors():
    t = _text()
    # external harness_epic.py l.878-888 MONITOR_PATCHES anchors (bundle patching); each must occur exactly once.
    anchors = ['s.src=u;document.head.appendChild(s);',
               "s.src=href+'.js';document.head.appendChild(s);",
               "var l=document.createElement('link');l.rel='stylesheet';"
               "l.href='vendor/diff2html.min.css';document.head.appendChild(l);",
               'function artJs(']
    for a in anchors:
        assert t.count(a) == 1, a


def test_epic_feature_column(tmp_path):
    ep, d = _epic_page(tmp_path)
    assert d['th'][1] == 'feature' and d['th'][2] == 'session'
    rows = {(r['stage'], r['session']): r for r in ep['rows']}
    assert rows[('S2', 'quality')]['feature_name'] == 'spec' and rows[('S2', 'quality')]['capabilities'] == ['mtp_spec']
    for sess in ('quality', 'perf'):  # quality and perf rows of a stage carry the same cell: first capability only
        assert _epic_row(d, 'S2', sess)['cells'][1] == 'mtp_spec'
    sub = [r for r in d['rows'] if r['cls'].startswith('sub')][0]
    assert sub['cells'][1] == ''

    def mut(e):  # a stage with no roadmap entry: dash, reason in the title attribute (data side)
        for r in e['rows']:
            if r['stage'] == 'S2':
                r['feature_name'], r['capabilities'], r['feature_why'] = None, [], 'no roadmap entry'
    _, d2 = _epic_page(tmp_path / 'm', mutate=mut)
    assert _epic_row(d2, 'S2', 'quality')['cells'][1] == '-'
