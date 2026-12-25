# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`precheck` snapshot key + "Pre-check" page section: the records of the flow `precheck` stage (task type, host readiness,
platform, model intake), and their Artifacts registration.

Collector tests use a bare ctx (task_dir + args.laiath); the page test needs node; the shot test needs Chrome and the
chrome-headless-shot skill (`shot.py`; this file never starts Chrome itself, `dom_probe` uses the seeded profile).
PNGs land in env `PRECHECK_SHOTS_OUT` (default: the pytest tmp dir).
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
import artifacts  # noqa: E402
import harness_sim as hs  # noqa: E402
import render_static  # noqa: E402
import test_harness_monitor_epicshots as es  # noqa: E402
import test_harness_monitor_fixgaps as fg  # noqa: E402

collect = fg.collect

LONG_PATH = '/work/models/' + 'very-long-directory-name/' * 6 + 'Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf'
LONG_QUOTE = 'run it on the PTL Linux box at <ip-11> under the oneAPI docker image, ' * 3


def _wjson(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj), encoding='utf-8')


def _write(td, laiath, host=True, plat=True, prof='trusted', intake=True, ttype='model-enable'):
    _wjson(td / 'task.json', dict(id='t', status='in_progress', meta=dict(task_type=ttype) if ttype else {}))
    if host:
        _wjson(td / 'host-ready.json', dict(
            schema='laiath.host-ready/v1', target=dict(os='linux', exec='ssh', ref='ops@<ip-11>', source='user'),
            checked_at='2026-11-08T01:02:03Z', items=[
                dict(id='ram', status='ok', detail='62 GiB', fix=None, needed_for='build'),
                dict(id='disk_weights', status='fail', detail='free 12 GiB < 40 GiB needed for the weights dir ' * 2,
                     fix='free space under /work/models or point LAIATH_WEIGHTS_DIR elsewhere', needed_for='intake'),
                dict(id='icpx', status='unknown', detail='not probed', fix=None, needed_for='build')]))
    if plat:
        _wjson(td / 'platforms-input.json', [dict(id='ptl-linux', os='linux', exec_target=dict(kind='ssh', ref='ops@<ip-11>'),
                                                    source='user', user_quote=LONG_QUOTE)])
        if prof:
            _wjson(laiath / '.laiath' / 'platforms' / 'ptl-linux.json', dict(
                schema='laiath.platform/v1', id='ptl-linux', trusted=prof != 'untrusted',
                reasons=['bandwidth spread 18% > 10%'] if prof == 'untrusted' else [],
                confirmed_by='user' if prof == 'confirmed' else None))
    if intake:
        _wjson(td / 'intake.json', dict(form='gguf', source='user', gguf_path=LONG_PATH, converted=False,
                                           sha256='0123456789abcdef' * 4))


def _ctx(tmp_path):
    laiath = tmp_path / 'laiath'
    td = laiath / '.laiath' / 'tasks' / 't'
    td.mkdir(parents=True)
    return td, laiath, types.SimpleNamespace(task_dir=td, args=types.SimpleNamespace(laiath=str(laiath)))


def _rows(s):
    return {r['step']: r for r in s['rows']}


def test_precheck_absent(tmp_path):
    td, laiath, ctx = _ctx(tmp_path)
    s = collect.precheck_section(ctx)
    assert s['present'] is False
    assert [(r['step'], r['status']) for r in s['rows']] == [
        ('task type', 'missing'), ('host readiness', 'missing'), ('platform', 'missing'), ('model intake', 'missing')]
    assert sorted(p.name for p in td.iterdir()) == []  # read-only
    assert collect.precheck_section(types.SimpleNamespace(task_dir=None))['present'] is False
    assert collect.DEFAULTS['precheck'](None) == dict(present=False, rows=[])
    assert ('machine_facts', collect.machine_facts_section) in collect.SECTIONS
    keys = [k for k, _ in collect.SECTIONS]
    assert keys.index('precheck') == keys.index('machine_facts') + 1


def test_precheck_rows(tmp_path):
    td, laiath, ctx = _ctx(tmp_path)
    _write(td, laiath, prof='confirmed')
    r = _rows(collect.precheck_section(ctx))
    assert r['task type']['status'] == 'ok' and r['task type']['lines'] == ['model-enable']
    h = r['host readiness']
    assert h['status'] == 'fail' and h['file'] == 'host-ready.json'
    assert h['lines'][0] == '1 ok, 1 fail, 1 unknown; linux ssh:ops@<ip-11>'
    assert h['lines'][1].startswith('disk_weights: free 12 GiB') and h['lines'][1].endswith('(fix: free space under /work/models '
                                                                                            'or point LAIATH_WEIGHTS_DIR elsewhere)')
    assert len(h['lines']) == 2  # only failed items are listed
    p = r['platform']
    assert p['status'] == 'ok'
    assert p['lines'][:2] == ['ptl-linux: linux, ssh:ops@<ip-11>', '  profile trusted, confirmed by user']
    i = r['model intake']
    assert i['status'] == 'ok' and i['lines'] == [LONG_PATH, 'gguf, sha256 0123456789ab']


@pytest.mark.parametrize('prof,want,line', [
    (None, 'partly', '  profile missing'),
    ('trusted', 'partly', '  profile trusted, not confirmed by the user'),
    ('untrusted', 'fail', '  profile untrusted: bandwidth spread 18% > 10%')])
def test_precheck_platform_profile_states(tmp_path, prof, want, line):
    td, laiath, ctx = _ctx(tmp_path)
    _write(td, laiath, prof=prof)
    p = _rows(collect.precheck_section(ctx))['platform']
    assert p['status'] == want and p['lines'][1] == line


def test_precheck_unreadable_and_partial(tmp_path):
    td, laiath, ctx = _ctx(tmp_path)
    _write(td, laiath, host=False, plat=False, ttype=None)
    (td / 'host-ready.json').write_text('{bad', encoding='utf-8')
    (td / 'platforms-input.json').write_text('{"id": "x"}', encoding='utf-8')
    s = collect.precheck_section(ctx)
    r = _rows(s)
    assert s['present'] is True
    assert r['task type']['status'] == 'missing'
    assert r['host readiness']['status'] == 'fail' and r['host readiness']['lines'][0].startswith('unreadable: ')
    assert r['platform']['status'] == 'fail' and r['platform']['lines'] == ['not a JSON array']
    assert r['model intake']['status'] == 'ok'


def test_precheck_files_in_artifacts():
    for rel in ('host-ready.json', 'platforms-input.json', 'intake.json'):
        assert artifacts._owner_of(rel) == ('precheck', True)
    assert {artifacts.KNOWN_WRITERS[k] for k in ('host_ready.py', 'platform_measure.py', 'model_intake.py')} == {
        'host-ready.json', 'platforms-input.json', 'intake.json'}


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
const ids={};['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg','scope','scopechg','mf','precheck'].forEach(i=>ids[i]=new N('div'));
ids.snapshot={textContent:snap};
vm.runInNewContext(js,{document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
 createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:{},
 fetch:()=>new Promise(()=>{}),setInterval:()=>0,Date,JSON,Math,Number,String,isNaN,Object,Array});
const rows=[];(function w(n){if(n.tag==='tr'&&n.children.length&&n.children[0].tag==='td')
 rows.push(n.children.map(c=>{const k=c.children[0]||{children:[]};return {text:c.textContent,cls:k.className||'',lines:(k.children||[]).map(x=>x.textContent)};}));
 n.children.forEach(w);})(ids.precheck);
console.log(JSON.stringify({text:ids.precheck.textContent,rows:rows}));
"""


def _page(tmp_path, precheck):
    node = shutil.which('node')
    assert node, 'node not on PATH'
    snap = json.loads(json.dumps(collect.build_snapshot(fg._ctx(tmp_path / 'fx')), default=str))
    snap['precheck'] = precheck
    sp = tmp_path / 's.json'
    sp.write_text(json.dumps(snap), encoding='utf-8')
    page = tmp_path / 'p.html'
    page.write_text(render_static.render_snapshot(sp), encoding='utf-8')
    r = subprocess.run([node, '-e', _STUB, str(page), ''], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_precheck_page_section(tmp_path):
    html = (HM / 'static' / 'index.html').read_text(encoding='utf-8')
    mf_at, su_at = html.index('<section id="s-mf">'), html.index('<section id="s-precheck">')
    assert mf_at < su_at < html.index('<section id="s-epic"')
    assert '#s-precheck>details>summary{' in html.replace('#s-precheck>details>summary,', '#s-precheck>details>summary{')
    td, laiath, ctx = _ctx(tmp_path)
    _write(td, laiath, prof='untrusted')
    o = _page(tmp_path, collect.precheck_section(ctx))
    assert [r[0]['text'] for r in o['rows']] == ['task type', 'host readiness', 'platform', 'model intake']
    assert [r[1]['cls'] for r in o['rows']] == ['pcst ok', 'pcst fail', 'pcst fail', 'pcst ok']
    assert o['rows'][1][2]['lines'][0] == '1 ok, 1 fail, 1 unknown; linux ssh:ops@<ip-11>'
    assert o['rows'][2][2]['lines'][1] == 'profile untrusted: bandwidth spread 18% > 10%'
    assert [r[3]['text'] for r in o['rows']] == ['task.json', 'host-ready.json', 'platforms-input.json', 'intake.json']
    assert _page(tmp_path, dict(present=False, rows=[]))['text'] == 'no pre-check records'


PRECHECK_CFG = {'root': '#s-precheck', 'groups': [['#s-precheck > details > summary', '#precheck > div > .tw']]}
_OPEN = ('<details id="precheck-fold">', '<details id="precheck-fold" open>')


def test_precheck_shot(tmp_path):
    """Real Chrome at 1280 px: the open Pre-check section with long lines (failed host item, long quote, long GGUF path)
    has no horizontal overflow, no sideways scroll, no clipped cell and no overlap; then one PNG through shot.py."""
    print('')
    if not hs.CHROME.exists():
        pytest.skip('SKIP: Chrome not installed')
    if not es.SHOT_PY.is_file():
        pytest.skip('SKIP: chrome-headless-shot skill missing')
    out_root = Path(os.environ.get('PRECHECK_SHOTS_OUT') or (tmp_path / 'shots'))
    out_root.mkdir(parents=True, exist_ok=True)
    sim = hs.s20_scope_stage(tmp_path / 'sim')
    _write(sim.td, sim.root / 'laiath', prof='trusted')
    snap_path, snap = es._collect(sim, tmp_path / 'collect')
    assert snap['precheck']['present'] is True
    assert [r['status'] for r in snap['precheck']['rows']] == ['ok', 'fail', 'partly', 'ok']
    static = tmp_path / 'static' / 'index.html'
    es._render(snap_path, static)
    static.write_text(static.read_text(encoding='utf-8').replace(*_OPEN, 1), encoding='utf-8')
    base = es._page_edit(PRECHECK_CFG)
    o = hs.dom_probe(snap_path, tmp_path / 'probe', width=es.W, page_edit=lambda p: base(p.replace(*_OPEN, 1)))
    assert o is not None and not o.get('errors'), o
    lay = o['layout']
    assert isinstance(lay, dict) and 'error' not in lay and lay['shown'] == 1, lay
    es._layout_clean('precheck', lay)
    print(f'PRECHECKSHOT shown=1 {es.LAYOUT_TAIL}', flush=True)
    # control: an overwide table inside the section must be reported
    ctl = hs.dom_probe(snap_path, tmp_path / 'ctl', width=es.W,
                       page_edit=lambda p: es._page_edit(PRECHECK_CFG, '#precheck table{min-width:3000px}')(p.replace(*_OPEN, 1)))
    assert ctl and ctl['layout']['hscroll'] >= 1, ctl and ctl.get('layout')
    es._shot('precheck', static.resolve().as_uri(), out_root, lay['bottom'])
