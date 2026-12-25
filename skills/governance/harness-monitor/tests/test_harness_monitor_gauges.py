# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Machine gauge panel under Flow (C-GAUGE, C-PIE): CPU / GPU donuts with the percentage inside and a machine + CPU /
GPU name title under them, stale / null / unreachable never 0% / idle, no-file panel, case liveness beside it.
Rendered by index.html under node with a DOM stub that defines #gauges."""
import copy
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HM = ROOT / 'scripts'
INDEX = HM / 'static' / 'index.html'
NOW = 1_800_000_000.0

spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)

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
const ids={};['hdr','drift','flowwrap','gauges','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg'].forEach(i=>ids[i]=new N('div'));
ids.snapshot={textContent:snap};
vm.runInNewContext(js,{document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
 createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:{},
 fetch:()=>new Promise(()=>{}),setInterval:()=>0,setTimeout:()=>0,Date,JSON,Math,Number,String,isNaN,Object,isFinite});
function dump(n){return {tag:n.tag,cls:n.className||n.attrs.class||'',attrs:n.attrs,text:n._t,width:n.style.width===undefined?null:n.style.width,kids:n.children.map(dump)};}
const warn=ids.hdr.children.filter(c=>/(^| )warn( |$)/.test(c.className)).map(c=>c.textContent);
const banners=ids.hdr.children.filter(c=>/(^| )banner( |$)/.test(c.className)).map(c=>c.textContent);
console.log(JSON.stringify({gauges:dump(ids.gauges),warn:warn,banners:banners}));
"""


def _serve(root, out):
    """collector snapshot of a fixture root through server.py --once (wall clock)."""
    subprocess.run([sys.executable, str(HM / 'server.py'), '--home', str(root / 'home'), '--laiath',
                    str(root / 'laiath'), '--artifacts', str(root / 'artifacts'), '--out', str(out), '--once',
                    '--path-map', f'/work/laiath={root / "laiath"},/work/home={root / "home"}'],
                   check=True, timeout=120)
    return json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))


def _render(tmp_path, snap, full=False):
    """snapshot dict -> embedded page -> node -> the #gauges tree (full: {'gauges', 'warn', 'banners' = hdr banner texts})."""
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    tmp_path.mkdir(parents=True, exist_ok=True)
    sp = tmp_path / 'snap.json'
    sp.write_text(json.dumps(snap), encoding='utf-8')
    page = tmp_path / 'final.html'
    subprocess.run([sys.executable, str(HM / 'render_static.py'), '--snapshot', str(sp), '--out', str(page)],
                   check=True, timeout=60)
    r = subprocess.run([node, '-e', _STUB, str(page)], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out['warn'] == [], out['warn']
    return out if full else out['gauges']


@pytest.fixture(scope='module')
def base(tmp_path_factory):
    """snapshot of the 'debugging' fixture with no machine-liveness file anywhere."""
    root = tmp_path_factory.mktemp('gbase') / 'fx'
    mf.build(root, 'debugging', NOW)
    return _serve(root, root.parent / 'out')


def _walk(n):
    yield n
    for k in n['kids']:
        yield from _walk(k)


def _text(n):
    return n['text'] + ''.join(_text(k) for k in n['kids'])


def _gauges(tree):
    return [n for n in _walk(tree) if 'gauge' in n['cls'].split()]


def _with(base, machines=None, liveness=None):
    s = copy.deepcopy(base)
    s['header']['machines'] = machines
    s['header']['liveness'] = liveness
    return s


def _mc(name='local', cpu=3.0, cpu_state='idle', gpus=(), stale=False, age=10.0, os_='linux', **kw):
    d = dict(machine=name, stale=stale, last_sample='x', age_s=age, cpu_state=cpu_state, cpu_busy_pct=cpu,
             gpus=list(gpus), gpu_reason='', npus=[], os=os_, via=None, host_reason='', dut=None, dut_reason='')
    d.update(kw)
    return d


def _gpu(i=0, pct=50.0, state='busy', **kw):
    d = dict(id=f'gt{i}', state=state, busy_pct=pct, name=None, kind=None, card=None, pci=None, dut=False)
    d.update(kw)
    return d


def _tok(n):
    return n['cls'].split()


def _part(g, cls):
    """first descendant of a gauge carrying the class token `cls` (None when absent)."""
    return next((n for n in _walk(g) if cls in _tok(n)), None)


def _pct(g):
    return _text(_part(g, 'g-pct'))


def _sub(g):
    return _text(_part(g, 'g-sub'))


def _title(g):
    return _text(_part(g, 'g-title'))


def _arc(g):
    return _part(g, 'g-arc')


def test_gauges_busy_idle_rows(tmp_path, base):
    t = _render(tmp_path, _with(base, [_mc('a', cpu=80.0, cpu_state='busy'), _mc('b', cpu=0.0, cpu_state='idle')]))
    ga = _gauges(t)
    assert [_pct(g) for g in ga] == ['80%', '0%']
    assert [_sub(g) for g in ga] == ['busy', 'idle']
    assert [_title(g) for g in ga] == ['a · CPU name unknown', 'b · CPU name unknown']
    assert 'g-busy' in _tok(ga[0]) and 'g-idle' in _tok(ga[1])
    assert _arc(ga[0]) is not None
    assert _arc(ga[1]) is None  # a fresh real 0% idle sample is drawn as such: solid ring, no arc, `0%`


def test_gauges_local_entry_cpu_and_gpu(tmp_path, base):
    gp = [_gpu(0, 55.0, 'busy', name='Arc A770'), _gpu(1, 0.0, 'idle', name='Arc B')]
    t = _render(tmp_path, _with(base, [_mc('local', cpu=12.0, cpu_state='busy', gpus=gp)]))
    ga = _gauges(t)
    assert [_pct(g) for g in ga] == ['12%', '55%', '0%']
    assert [_title(g) for g in ga] == ['local · CPU name unknown', 'local · GPU Arc A770', 'local · GPU Arc B']
    assert 'g-idle' in _tok(ga[2]) and _arc(ga[2]) is None  # fresh 0% idle control (D11)


def test_gauges_gt_role_label(tmp_path, base):
    # Linux card + pci + gt label carries the gt role (main / media); no role -> no suffix
    kw = dict(card='card2', pci='0000:87:00.0', dut=True)
    gp = [_gpu(0, 40.0, 'busy', id='card2/device/tile0/gt0', gt_role='main', **kw),
          _gpu(1, 0.0, 'idle', id='card2/device/tile0/gt1', gt_role='media', **kw),
          _gpu(2, 0.0, 'idle', id='card2/device/tile0/gt2', **kw)]
    t = _render(tmp_path, _with(base, [_mc('gpu', gpus=gp)]))
    assert [_title(g) for g in _gauges(t)][1:] == ['gpu · GPU card2 (0000:87:00.0) gt0 (main) [DUT]',
                                                  'gpu · GPU card2 (0000:87:00.0) gt1 (media) [DUT]',
                                                  'gpu · GPU card2 (0000:87:00.0) gt2 [DUT]']


def test_gauges_gpu_machine_present_and_missing(tmp_path, base):
    both = [_mc('gpu', cpu=30.0, cpu_state='busy', gpus=[_gpu(0, 91.0, 'busy')]), _mc('local')]
    t = _render(tmp_path / 'a', _with(base, both))
    ga = _gauges(t)
    assert [_pct(g) for g in ga] == ['30%', '91%', '3%']
    assert _title(ga[1]) == 'gpu · GPU gt0'
    assert 'not sampled' not in _text(t)
    (tmp_path / 'b').mkdir()
    t = _render(tmp_path / 'b', _with(base, [_mc('local')]))
    assert 'gpu: not sampled' in _text(t)
    assert [_pct(g) for g in _gauges(t)] == ['3%']  # no gauge for the missing gpu machine


def test_gauges_stale_machine_not_zero_idle(tmp_path, base):
    m = _mc('local', cpu=0.0, cpu_state='idle', gpus=[_gpu(0, 0.0, 'idle')], stale=True, age=300.0)
    n = _mc('gpu', cpu=0.0, cpu_state='idle', stale=True, age=None)
    t = _render(tmp_path, _with(base, [n, m]))
    ga = _gauges(t)
    assert len(ga) == 3
    for g in ga:
        assert 'g-stale' in _tok(g) and _pct(g) == 'stale'
        assert '%' not in _text(g) and 'idle' not in _text(g)
        assert _arc(g) is None
    assert _sub(ga[0]) == 'stale · last -' and _sub(ga[1]) == 'stale · last 5m 0s ago'
    assert _title(ga[0]) == 'gpu · CPU name unknown' and _title(ga[2]) == 'local · GPU gt0'
    assert '%' not in _text(t) and 'idle' not in _text(t)


def test_gauges_null_and_unreachable_unknown(tmp_path, base):
    loc = _mc('local', cpu=None, cpu_state='unknown', gpus=[_gpu(0, None, 'unknown')], gpu_reason='no driver')
    gpu = _mc('gpu', cpu=None, cpu_state='unknown', reachable=False)
    t = _render(tmp_path, _with(base, [gpu, loc]))
    ga = _gauges(t)
    assert [_sub(g) for g in ga] == ['unknown (unreachable)', 'unknown', 'unknown (no driver)']
    for g in ga:
        assert 'g-unknown' in _tok(g) and _pct(g) == '?' and _arc(g) is None
    full = _text(t)
    assert 'GPU unknown (unreachable)' in full  # unreachable machine with gpus [] (D15)
    for bad in ('%', 'idle', 'not sampled'):
        assert bad not in full


def test_gauges_no_file(tmp_path, base):
    assert base['header']['machines'] is None
    t = _render(tmp_path, base)
    assert 'no machine data' in _text(t)
    assert _gauges(t) == []
    assert 'no case liveness' in _text(t)


def test_gauges_stale_from_collector(tmp_path):
    root = tmp_path / 'fx'
    mf.build(root, 'debugging', NOW)
    now = time.time()
    ent = dict(reachable=True, target='local', uptime_s=1000.0, load1=0.1, gpus=[], gpu_reason='', os='linux')
    mf._wjson(root / 'artifacts' / 'machine-liveness.json', {
        'schema': 'laiath.machine-liveness/v1', 'updated': mf._iso(now), 'writer_pid': 1, 'interval_s': 30.0,
        'machines': {'gpu': dict(ent, last_sample=mf._iso(now - 1), cpu_busy_pct=40.0, cpu_state='busy'),
                     'local': dict(ent, last_sample=mf._iso(now - 600), cpu_busy_pct=0.0, cpu_state='idle')}})
    snap = _serve(root, tmp_path / 'out')
    by = {m['machine']: m for m in snap['header']['machines']}
    assert by['local']['stale'] is True and by['gpu']['stale'] is False
    ga = _gauges(_render(tmp_path, snap))
    assert _pct(ga[0]) == '40%'
    st = ga[1]
    assert 'g-stale' in _tok(st) and _pct(st) == 'stale' and '%' not in _text(st) and _arc(st) is None


def test_gauges_unreachable_from_collector(tmp_path):
    root = tmp_path / 'fx'
    mf.build(root, 'debugging', NOW)
    now = time.time()
    # the writer's shape when the remote sample is None (liveness_judge.machine_delta not-ok branch)
    down = dict(last_sample=mf._iso(now - 1), reachable=False, target=None, uptime_s=None, cpu_busy_pct=None,
                cpu_state='unknown', load1=None, gpus=[], gpu_reason='sample-unavailable', npus=[], os=None,
                via=None, host_reason='', dut=None, dut_reason='')
    up = dict(last_sample=mf._iso(now - 1), reachable=True, target='local', uptime_s=1000.0, load1=0.1,
              cpu_busy_pct=40.0, cpu_state='busy', gpus=[], gpu_reason='', os='linux')
    mf._wjson(root / 'artifacts' / 'machine-liveness.json', {
        'schema': 'laiath.machine-liveness/v1', 'updated': mf._iso(now), 'writer_pid': 1, 'interval_s': 30.0,
        'machines': {'gpu': down, 'local': up}})
    snap = _serve(root, tmp_path / 'out')
    by = {m['machine']: m for m in snap['header']['machines']}
    assert by['gpu']['reachable'] is False and by['local']['reachable'] is True
    t = _render(tmp_path, snap)
    rows = [n for n in _walk(t) if 'g-row' in n['cls'].split()]
    row = next(r for r in rows if _text(r.get('kids')[0]).startswith('gpu'))
    cpu = _gauges(row)[0]
    assert 'g-unknown' in _tok(cpu) and _pct(cpu) == '?' and _sub(cpu) == 'unknown (unreachable)'
    assert _arc(cpu) is None
    spans = [k for k in row['kids'] if 'g-unknown' in _tok(k) and 'gauge' not in _tok(k)]
    assert [_text(k) for k in spans] == ['GPU unknown (sample-unavailable)']
    rt = _text(row)
    for bad in ('GPU n/a', 'not sampled', '%', 'idle'):
        assert bad not in rt


def test_gauges_under_flow_with_liveness(tmp_path, base):
    html = INDEX.read_text(encoding='utf-8')
    i = html.index('id="s-flow"')
    j = html.index('<section', i)
    assert html[j:].startswith('<section id="s-gauge"')  # D8: directly under Flow
    live = [dict(target='gpu', state='suspect', case='V07', last_sample='x', age_s=42.0, cpu_delta_s=0.0,
                 gpu_delta=0, out_delta_b=0),
            dict(target='local', state='progressing', case=None, last_sample='x', age_s=None, cpu_delta_s=1.0,
                 gpu_delta=1, out_delta_b=1)]
    t = _render(tmp_path / 'a', _with(base, [_mc('local')], live))
    txt = _text(t)
    assert 'gpu: suspect [V07] · last 42s ago' in txt
    assert 'local: progressing · last -' in txt
    assert 'no case liveness' not in txt
    (tmp_path / 'b').mkdir()
    t = _render(tmp_path / 'b', _with(base, [_mc('local')], None))
    assert 'no case liveness' in _text(t)


def test_gauges_cpu_name_title(tmp_path, base):
    gp = [_gpu(0, 10.0, 'busy', name='Arc A770')]
    t = _render(tmp_path / 'a', _with(base, [_mc('gpu', gpus=[_gpu(0, 91.0, 'busy')]),
                                              _mc('local', cpu_name='Intel Core Ultra 9 285K', gpus=gp)]))
    assert [_title(g) for g in _gauges(t)] == ['gpu · CPU name unknown', 'gpu · GPU gt0',
                                               'local · Intel Core Ultra 9 285K', 'local · GPU Arc A770']
    (tmp_path / 'b').mkdir()
    t = _render(tmp_path / 'b', _with(base, [_mc('local', cpu_name=None), _mc('x', cpu_name='')]))
    assert [_title(g) for g in _gauges(t)] == ['local · CPU name unknown', 'x · CPU name unknown']
    # collector: a machine-liveness.json entry's cpu_name reaches header.machines[].cpu_name
    root = tmp_path / 'fx'
    mf.build(root, 'debugging', NOW)
    now = time.time()
    ent = dict(reachable=True, target='local', uptime_s=1000.0, load1=0.1, gpus=[], gpu_reason='', os='linux',
               last_sample=mf._iso(now - 1), cpu_busy_pct=5.0, cpu_state='idle')
    mf._wjson(root / 'artifacts' / 'machine-liveness.json', {
        'schema': 'laiath.machine-liveness/v1', 'updated': mf._iso(now), 'writer_pid': 1, 'interval_s': 30.0,
        'machines': {'gpu': dict(ent, cpu_name='AMD EPYC 9654'), 'local': dict(ent)}})
    snap = _serve(root, tmp_path / 'out')
    by = {m['machine']: m for m in snap['header']['machines']}
    assert by['gpu']['cpu_name'] == 'AMD EPYC 9654' and by['local']['cpu_name'] is None
    ga = _gauges(_render(tmp_path / 'c', snap))
    assert [_title(g) for g in ga] == ['gpu · AMD EPYC 9654', 'local · CPU name unknown']


def test_gauges_harness_host_note(tmp_path, base):
    note, tip = ' · incl. harness load', 'CPU load includes the harness'
    unk = 'same host as local: unknown (boot_id unreadable on gpu)'
    rows = [_mc('local', harness_host=True, harness_host_reason='machine-watch runs here'),
            _mc('gpu', harness_host=True, harness_host_reason='same boot_id as local'),
            _mc('gpu2', harness_host=False, harness_host_reason='different boot_id from local'),
            _mc('gpu3', harness_host=None, harness_host_reason='boot_id unreadable on gpu'),
            _mc('old')]
    out = _render(tmp_path / 'a', _with(base, rows), full=True)
    ga = _gauges(out['gauges'])
    assert [_sub(g).endswith(note) for g in ga] == [True, True, False, False, False]
    assert [_sub(g) for g in ga[2:]] == ['idle'] * 3
    assert [_title(g) for g in ga] == [r['machine'] + ' · CPU name unknown' for r in rows]
    tips = [_part(g, 'g-title')['attrs']['title'] for g in ga]
    assert [tip in t for t in tips] == [True, True, False, False, False]
    assert [unk in t for t in tips] == [False, False, False, True, False]
    assert tips[4] == 'old · CPU name unknown' and tips[2] == 'gpu2 · CPU name unknown'
    assert 'case liveness uses the case process tree only' in tips[0]
    hdr = [b for b in out['banners'] if ': CPU ' in b]
    assert len(hdr) == 5
    assert [note in b for b in hdr] == [True, True, False, False, False]
    assert not any('same host as local' in b for b in hdr)
    # RT-9: a stale row gets no note even with harness_host true
    out = _render(tmp_path / 'b', _with(base, [_mc('local', stale=True, harness_host=True)]), full=True)
    g = _gauges(out['gauges'])[0]
    assert _sub(g).startswith('stale · last') and note not in _sub(g)
    assert tip not in _part(g, 'g-title')['attrs']['title'] and not any(note in b for b in out['banners'])
    # RT-6b: a row without the key renders exactly as the same row with harness_host false
    a = _render(tmp_path / 'c', _with(base, [_mc('local')]), full=True)
    b = _render(tmp_path / 'd', _with(base, [_mc('local', harness_host=False)]), full=True)
    assert a == b


def _arc_gauge(tmp_path, base, pct):
    t = _render(tmp_path, _with(base, [_mc('local', cpu=pct, cpu_state='busy')]))
    return _gauges(t)[0]


def _arc_nums(g):
    a = _arc(g)
    assert a['tag'] == 'path'
    m = re.fullmatch(r'M44 44 L([\d.]+) ([\d.]+) A40 40 0 (\d) 1 ([\d.]+) ([\d.]+) Z', a['attrs']['d'])
    assert m, a['attrs']['d']
    return m


def test_gauges_arc_geometry(tmp_path, base):
    m = _arc_nums(_arc_gauge(tmp_path / 'p50', base, 50.0))
    assert (float(m.group(1)), float(m.group(2))) == (44.0, 4.0)  # starts at 12 o'clock
    assert m.group(3) == '0' and (float(m.group(4)), float(m.group(5))) == (44.0, 84.0)
    m = _arc_nums(_arc_gauge(tmp_path / 'p75', base, 75.0))
    assert m.group(3) == '1' and (float(m.group(4)), float(m.group(5))) == (4.0, 44.0)
    g = _arc_gauge(tmp_path / 'p100', base, 100.0)
    a = _arc(g)
    assert a['tag'] == 'circle' and a['attrs']['r'] == '40' and _pct(g) == '100%'
    g = _arc_gauge(tmp_path / 'p0', base, 0.0)
    assert _arc(g) is None and _pct(g) == '0%'
    assert [k['cls'] for k in _part(g, 'g-pie')['kids']] == ['g-ring', 'g-hole', 'g-pct']


def test_gauges_long_cpu_name_title(tmp_path, base):
    name = 'Intel(R) Xeon(R) Platinum 8480+ CPU @ 2.00GHz'.ljust(48, 'x')[:48]
    assert len(name) == 48
    t = _render(tmp_path, _with(base, [_mc('local', cpu_name=name)]))
    node = _part(_gauges(t)[0], 'g-title')
    assert node['attrs']['title'] == 'local · ' + name and _text(node) == 'local · ' + name
    html = INDEX.read_text(encoding='utf-8')
    rule = re.search(r'\.g-title\{([^}]*)\}', html).group(1).replace(' ', '')
    assert 'white-space:normal' in rule and 'overflow-wrap:anywhere' in rule
    assert not any(t in rule for t in ('nowrap', 'overflow:hidden', 'text-overflow:ellipsis'))
    assert '.g-fill' not in html and '.g-txt' not in html
