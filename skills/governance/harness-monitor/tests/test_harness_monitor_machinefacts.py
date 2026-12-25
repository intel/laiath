# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""machine_facts snapshot key + "Machine facts" page section (task 10-26-harness-machine-facts WP3, plan.md section M4).

Collector tests use a bare ctx (only task_dir is read); page tests need node (no skips).
"""
import json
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
const ids={};['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg','scope','scopechg','mf'].forEach(i=>ids[i]=new N('div'));
ids.snapshot={textContent:snap};
const win={};
vm.runInNewContext(js,{document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
 createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:win,
 fetch:()=>new Promise(()=>{}),setInterval:()=>0,Date,JSON,Math,Number,String,isNaN,Object,Array});
const rows=[],cells=[],srcs=[];(function w(n){if(n.tag==='tr'&&n.children.length&&n.children[0].tag==='td'){rows.push(n.children.map(c=>c.textContent));
 cells.push(n.children.map(c=>{const k=c.children[0]||{children:[],attrs:{}};return {cls:k.className||'',title:(k.attrs||{}).title||null,lines:(k.children||[]).map(x=>x.textContent)};}));}
 if(n.tag==='details'){srcs.push({cls:n.className,open:!!n.open,lines:n.children.map(c=>c.textContent)});}
 n.children.forEach(w);})(ids.mf);
const out={first:ids.mf.textContent,rows:rows,cells:cells,srcs:srcs};
if(process.argv[2]==='twice'){win.__monitor.render(JSON.parse(snap));out.second=ids.mf.textContent;}
console.log(JSON.stringify(out));
"""


FACT_IDS = ['device', 'memory_check', 'memory_reading', 'helpers', 'engine']


def _doc():
    facts = {}
    for i in FACT_IDS:
        facts[i] = dict(status='known', summary='%s summary' % i, source='src of %s' % i, reason=None, value={'k': 1})
    facts['engine'] = dict(status='unknown', summary='unknown: no engine', source='engines.toml', reason='no engine', value=None)
    return {'schema': 'laiath.machine-facts/v1', 'task': 't', 'generated_at': '2026-10-26T01:02:03Z',
            'generator': '.laiath/scripts/machine_facts.py', 'target': {'machine': 'ptl1', 'exec': 'local'}, 'facts': facts}


def _put(td, doc):
    p = td / 'scope' / 'machine-facts.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding='utf-8')
    return p


def _ctx(td):
    return types.SimpleNamespace(task_dir=td)


def test_machine_facts_absent(tmp_path):
    td = tmp_path / 'td'
    td.mkdir()
    s = collect.machine_facts_section(_ctx(td))
    assert s['present'] is False and s['error'] is None and s['facts'] == []
    assert s['path'] == str(td / 'scope' / 'machine-facts.json')
    assert not (td / 'scope').exists()  # read-only: nothing written
    assert collect.DEFAULTS['machine_facts'](None)['present'] is False
    assert [k for k, _ in collect.SECTIONS][3:5] == ['scope', 'machine_facts']


def test_machine_facts_present(tmp_path):
    td = tmp_path / 'td'
    _put(td, _doc())
    s = collect.machine_facts_section(_ctx(td))
    assert s['present'] is True and s['error'] is None
    assert s['generated_at'] == '2026-10-26T01:02:03Z' and s['target'] == {'machine': 'ptl1', 'exec': 'local'}
    assert [f['id'] for f in s['facts']] == FACT_IDS
    for f in s['facts']:
        assert sorted(f) == ['applicable', 'id', 'reason', 'source', 'status', 'summary', 'unknown_fields']
        assert f['applicable'] is True
        assert f['unknown_fields'] == {}
    dev = s['facts'][0]
    assert (dev['status'], dev['summary'], dev['source'], dev['reason']) == ('known', 'device summary', 'src of device', None)
    assert s['facts'][4]['status'] == 'unknown' and s['facts'][4]['reason'] == 'no engine'


def test_machine_facts_bad_schema(tmp_path):
    td = tmp_path / 'td'
    for body in (dict(_doc(), schema='laiath.machine-facts/v9'), '{not json', '[1]', dict(_doc(), facts=[1])):
        p = _put(td, body)
        s = collect.machine_facts_section(_ctx(td))
        assert s['present'] is False and s['error'] and s['facts'] == [] and s['path'] == str(p)


def test_machine_facts_no_task():
    s = collect.machine_facts_section(_ctx(None))
    assert s == dict(present=False, path=None, error=None, generated_at=None, target=None, facts=[])


def _node(tmp_path, section):
    node = shutil.which('node')
    assert node, 'node not on PATH'
    snap = json.loads(json.dumps(collect.build_snapshot(fg._ctx(tmp_path / 'fx')), default=str))
    snap['machine_facts'] = section
    sp = tmp_path / 's.json'
    sp.write_text(json.dumps(snap), encoding='utf-8')
    page = tmp_path / 'p.html'
    page.write_text(render_static.render_snapshot(sp), encoding='utf-8')
    r = subprocess.run([node, '-e', _STUB, str(page), ''], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    d['page'] = page.read_text(encoding='utf-8')
    return d


def test_machine_facts_rows_rendered(tmp_path):
    td = tmp_path / 'td'
    _put(td, _doc())
    d = _node(tmp_path, collect.machine_facts_section(_ctx(td)))
    t = d['first']
    for h in ('fact', 'status', 'value', 'unknown'):
        assert h in t
    for i in FACT_IDS[:4]:
        assert i in t and '%s summary' % i in t
    assert 'unknown: no engine' not in t  # an unknown fact's summary is not shown, its reason is shown once
    assert t.count('no engine') == 1 and 'ptl1' in t
    assert [r[0] for r in d['rows']] == FACT_IDS
    assert all('src of' not in c for r in d['rows'] for c in r)  # sources are not table cells
    assert [c[0]['title'] for c in d['cells']] == ['src of %s' % i for i in FACT_IDS[:4]] + ['engines.toml']
    srcs = d['srcs']
    assert len(srcs) == 1 and srcs[0]['cls'] == 'mfsrcs' and srcs[0]['open'] is False
    assert srcs[0]['lines'] == ['sources'] + ['%s: src of %s' % (i, i) for i in FACT_IDS[:4]] + ['engine: engines.toml']
    page = d['page']
    assert '<section id="s-mf"><details id="mf-fold"><summary>' in page and '<div id="mf"></div></details></section>' in page
    assert page.index('id="s-scope"') < page.index('id="s-mf"') < page.index('id="s-sub"')
    script = page[page.rindex('<script>'):]
    assert 'mf-fold' not in script and "'machine_facts'" in script


def test_machine_facts_page_not_present(tmp_path):
    d = _node(tmp_path, collect.machine_facts_section(_ctx(None)))
    assert 'not present' in d['first'] and 'fact' not in d['first'].replace('facts', '')
    d = _node(tmp_path, dict(present=False, path='p', error='unsupported schema: x', generated_at=None, target=None, facts=[]))
    assert 'not present' in d['first'] and 'unsupported schema: x' in d['first']


NINE_IDS = FACT_IDS + ['gpu', 'gpu_memory', 'host', 'pages_limit']


def _doc9():
    d = _doc()
    for i in NINE_IDS[5:]:
        d['facts'][i] = dict(status='known', summary='%s summary' % i, source='src of %s' % i, reason=None, value={'k': 1})
    d['facts']['gpu_memory']['value'] = {'max_bandwidth': None, 'unknown_fields': {'max_bandwidth': 'not reported by Sysman'}}
    d['facts']['pages_limit']['status'] = 'unknown'
    d['facts']['pages_limit']['reason'] = 'no page limit'
    d['facts']['pages_limit']['value'] = None
    return d


def test_machine_facts_unknown_fields_snapshot(tmp_path):
    td = tmp_path / 'td'
    _put(td, _doc9())
    s = collect.machine_facts_section(_ctx(td))
    assert [f['id'] for f in s['facts']] == NINE_IDS
    by = {f['id']: f for f in s['facts']}
    assert by['gpu_memory']['unknown_fields'] == {'max_bandwidth': 'not reported by Sysman'}
    assert by['pages_limit']['unknown_fields'] == {} and by['engine']['unknown_fields'] == {}
    assert all(f['unknown_fields'] == {} for i, f in by.items() if i != 'gpu_memory')
    _put(td, _doc())  # old five-fact file: every fact carries an empty unknown_fields
    assert all(f['unknown_fields'] == {} for f in collect.machine_facts_section(_ctx(td))['facts'])


def test_machine_facts_new_facts_rendered(tmp_path):
    td = tmp_path / 'td'
    _put(td, _doc9())
    d = _node(tmp_path, collect.machine_facts_section(_ctx(td)))
    rows = d['rows']
    assert len(rows) == 9
    assert [r[0] for r in rows] == NINE_IDS
    doc = _doc9()['facts']
    for r in rows:
        assert len(r) == 4
        assert r[2] == ('' if doc[r[0]]['status'] == 'unknown' else doc[r[0]]['summary'])
        assert doc[r[0]]['source'] not in r


def test_machine_facts_partly_unknown_reason(tmp_path):
    td = tmp_path / 'td'
    _put(td, _doc9())
    d = _node(tmp_path, collect.machine_facts_section(_ctx(td)))
    by = {r[0]: r for r in d['rows']}
    assert by['gpu_memory'][1] == 'partly' and by['gpu_memory'][2] == 'gpu_memory summary'
    assert by['gpu_memory'][3] == 'max_bandwidth: not reported by Sysman'
    assert by['engine'][1] == 'unknown' and by['engine'][2] == '' and by['engine'][3] == 'no engine'
    assert by['pages_limit'][2] == '' and by['pages_limit'][3] == 'no page limit'
    assert by['gpu'][1] == 'known' and by['gpu'][3] == '' and by['device'][3] == ''
    badge = {r[0]: c[1]['cls'] for r, c in zip(d['rows'], d['cells'])}
    assert badge['gpu_memory'] == 'mfst partly' and badge['engine'] == 'mfst unknown' and badge['gpu'] == 'mfst known'


def test_machine_facts_partly_one_line_per_field_no_repeat(tmp_path):
    td = tmp_path / 'td'
    doc = _doc9()
    doc['facts']['gpu_memory']['value'] = {'unknown_fields': {'bus_width': 'busWidth -1', 'max_bandwidth': 'rc=0x78000003'}}
    _put(td, doc)
    d = _node(tmp_path, collect.machine_facts_section(_ctx(td)))
    i = [r[0] for r in d['rows']].index('gpu_memory')
    assert d['cells'][i][3]['lines'] == ['bus_width: busWidth -1', 'max_bandwidth: rc=0x78000003']
    for r in d['rows']:  # no text appears twice in a row
        filled = [c for c in r[2:] if c]
        assert len(filled) == len(set(filled))
        assert not (r[2] and r[3] and (r[3] in r[2] or r[2] in r[3]))


# PTL (.laiath/tmp/mf-try/ptl-3.json shape): gpu_memory unknown because every field is unknown for its own reason
# (top-level unknown_fields, value null, reason the joined text); host unknown for one fact-level cause.
PTL_GM = {'type': 'zes_mem_type_t 2147483647 (ZES_MEM_TYPE_FORCE_UINT32 sentinel, zes_api.h:5194): not reported by the driver',
          'bus_width': 'busWidth -1 (not reported by the driver)',
          'channels': 'numChannels -1 (not reported by the driver)',
          'max_bandwidth': 'zesMemoryGetBandwidth rc=0x78000003'}
PTL_HOST = 'target OS windows: host fields are read only from Linux sources (/etc/os-release, /proc, /sys)'


def _doc_ptl():
    d = _doc9()
    reason = '; '.join('%s: %s' % kv for kv in PTL_GM.items())
    d['facts']['gpu_memory'] = dict(status='unknown', summary='unknown: ' + reason[:151], source='src of gpu_memory',
                                    reason=reason, value=None, unknown_fields=dict(PTL_GM))
    d['facts']['host'] = dict(status='unknown', summary='unknown: ' + PTL_HOST, source='src of host', reason=PTL_HOST,
                              value=None)
    return d


def test_machine_facts_unknown_composite_fields_snapshot(tmp_path):
    td = tmp_path / 'td'
    _put(td, _doc_ptl())
    by = {f['id']: f for f in collect.machine_facts_section(_ctx(td))['facts']}
    assert by['gpu_memory']['status'] == 'unknown' and by['gpu_memory']['unknown_fields'] == PTL_GM
    assert by['gpu_memory']['reason'].startswith('type: zes_mem_type_t')  # reason passed unchanged
    assert by['host']['unknown_fields'] == {}


def test_machine_facts_unknown_composite_one_line_per_field(tmp_path):
    td = tmp_path / 'td'
    _put(td, _doc_ptl())
    d = _node(tmp_path, collect.machine_facts_section(_ctx(td)))
    ids = [r[0] for r in d['rows']]
    i, h = ids.index('gpu_memory'), ids.index('host')
    assert d['rows'][i][1] == 'unknown' and d['cells'][i][1]['cls'] == 'mfst unknown' and d['rows'][i][2] == ''
    assert d['cells'][i][3]['lines'] == ['%s: %s' % kv for kv in PTL_GM.items()]
    assert '; bus_width:' not in d['rows'][i][3]  # not the joined reason
    assert d['rows'][h][1] == 'unknown' and d['rows'][h][3] == PTL_HOST and d['cells'][h][3]['lines'] == []


B70_HELPERS = ('host helpers on the GPU target (v1) ok: pages-limit; missing: none; '
               'call as host-helper <name> <args> -- <cmd>; missing exits 75')


def test_machine_facts_value_one_line_per_top_level_part(tmp_path):
    td = tmp_path / 'td'
    doc = _doc9()
    doc['facts']['helpers']['summary'] = B70_HELPERS
    doc['facts']['gpu']['summary'] = 'model Arc (a; b) x; driver "q; r" y; [m; n] z'
    doc['facts']['host']['summary'] = "can't read; os linux"
    doc['facts']['pages_limit']['reason'] = 'no page limit (sysfs; procfs); helper missing'  # fact-level reason, no unknown_fields
    _put(td, doc)
    d = _node(tmp_path, collect.machine_facts_section(_ctx(td)))
    by = {r[0]: c for r, c in zip(d['rows'], d['cells'])}
    assert by['helpers'][2]['lines'] == ['host helpers on the GPU target (v1) ok: pages-limit', 'missing: none',
                                         'call as host-helper <name> <args> -- <cmd>', 'missing exits 75']
    assert by['gpu'][2]['lines'] == ['model Arc (a; b) x', 'driver "q; r" y', '[m; n] z']  # not split inside () "" []
    assert by['host'][2]['lines'] == ["can't read", 'os linux']  # an apostrophe in a word is not a quote
    assert by['device'][2]['lines'] == [] and {r[0]: r for r in d['rows']}['device'][2] == 'device summary'  # unchanged
    assert by['pages_limit'][3]['lines'] == ['no page limit (sysfs; procfs)', 'helper missing']


# A windows target: pages_limit is known with value.applicable false -> badge n/a (not the unknown style), no reason.
PL_NA = 'not applicable on a windows target (Linux TTM parameter /sys/module/ttm/parameters/pages_limit)'


def _doc_na():
    d = _doc9()
    d['facts']['pages_limit'] = dict(status='known', summary=PL_NA, source='src of pages_limit', reason=None,
                                     value={'applicable': False, 'target_os': 'windows'})
    return d


def test_machine_facts_not_applicable_snapshot(tmp_path):
    td = tmp_path / 'td'
    _put(td, _doc_na())
    by = {f['id']: f for f in collect.machine_facts_section(_ctx(td))['facts']}
    assert by['pages_limit']['applicable'] is False and by['pages_limit']['status'] == 'known'
    assert all(f['applicable'] is True for i, f in by.items() if i != 'pages_limit')


def test_machine_facts_not_applicable_badge(tmp_path):
    td = tmp_path / 'td'
    _put(td, _doc_na())
    d = _node(tmp_path, collect.machine_facts_section(_ctx(td)))
    by = {r[0]: (r, c) for r, c in zip(d['rows'], d['cells'])}
    r, c = by['pages_limit']
    assert r[1] == 'n/a' and c[1]['cls'] == 'mfst na'
    assert r[2] == PL_NA and r[3] == ''
    assert by['gpu'][0][1] == 'known' and by['engine'][1][1]['cls'] == 'mfst unknown'
    page = d['page']
    assert '.mfst.na{' in page


def test_machine_facts_byte_sizes_in_mib(tmp_path):
    td = tmp_path / 'td'
    doc = _doc9()
    doc['facts']['memory_reading']['summary'] = ('scope-time reading; varies at runtime; L0 device 0 loc=system '
                                                 'free=63089605632 size=63401561088 (shared host RAM)')
    doc['facts']['gpu']['summary'] = 'free=12 GiB size=4096B total=0x1000 used=7; max_size=1048576 pages 25165824'
    doc['facts']['engine']['reason'] = 'size_bytes 0 in MEM 0 loc=device free=0 size=0'
    doc['facts']['gpu_memory']['value'] = {'unknown_fields': {'channels': 'MEM 1 loc=device free=2097152 size=3145728'}}
    _put(td, doc)
    d = _node(tmp_path, collect.machine_facts_section(_ctx(td)))
    by = {r[0]: (r, c) for r, c in zip(d['rows'], d['cells'])}
    assert by['memory_reading'][1][2]['lines'][-1] == ('L0 device 0 loc=system free=60167 MiB size=60464 MiB '
                                                       '(shared host RAM)')
    # a token that already has a unit, a hex value, a non-size key and a bare count stay unchanged
    assert by['gpu'][1][2]['lines'] == ['free=12 GiB size=4096B total=0x1000 used=0 MiB',
                                        'max_size=1048576 pages 25165824']
    assert by['engine'][0][3] == 'size_bytes 0 in MEM 0 loc=device free=0 MiB size=0 MiB'
    assert by['gpu_memory'][1][3]['lines'] == ['channels: MEM 1 loc=device free=2 MiB size=3 MiB']
    assert by['device'][0][2] == 'device summary'
    # display only: the snapshot keeps bytes
    snap = collect.machine_facts_section(_ctx(td))
    assert 'free=63089605632' in {f['id']: f for f in snap['facts']}['memory_reading']['summary']
