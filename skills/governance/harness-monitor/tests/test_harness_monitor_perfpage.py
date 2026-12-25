# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP4 U1: perf page static render (no Chrome): element ids, penalty columns, derived TTFT/TPOT labels, live panel, lane class.

Fixture task (perf_fixtures) -> `server.State.collect_once` snapshot -> `render_static` -> node stub-DOM runs the page script.
Bounds: two node runs (each `subprocess.run(..., timeout=60)`); nothing loops over spawns.
"""
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import llm_backend  # noqa: E402
import perf_fixtures  # noqa: E402
import server  # noqa: E402

RENDER = HERE.parent / 'scripts' / 'render_static.py'
PERF_IDS = ['perf-penalty', 'perf-phase-prefill', 'perf-phase-decode', 'perf-live', 'perf-loop']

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
const ids={};['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg','s-perf','leg-perf','t-perf','s-epic','leg-epic','t-epic'].forEach(i=>ids[i]=new N('div'));
ids.snapshot={textContent:snap};
const ctx={document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
 createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:{},
 fetch:()=>new Promise(()=>{}),setInterval:()=>0,Date,JSON,Math,Number,String,isNaN,Object};
vm.runInNewContext(js.replace('window.__monitor={','window.__monitor={renderPerf:renderPerf,'),ctx);
function walk(n,f){f(n);n.children.forEach(c=>walk(c,f));}
// trust: [data-trust] nodes as [key, phase, place, className]; trleg: .pf-trleg texts; legend: leg-perf item texts; banner_cls: class of #perf-trust
function collect(){const o={ids:{},trust:[],trleg:[],temp:[],cap:[],legend:ids['leg-perf'].children.map(c=>c.textContent),banner_cls:null};
 walk(ids['t-perf'],n=>{if(n.attrs.id)o.ids[n.attrs.id]=n.textContent;
  const cl=(n.className||'').split(' ');if(cl.includes('pf-temp'))o.temp.push(n.textContent);if(cl.includes('pf-temp-cap'))o.cap.push(n.textContent);
  if(n.attrs.id==='perf-trust')o.banner_cls=n.className;
  if(n.attrs['data-trust']!==undefined)o.trust.push([n.attrs['data-trust'],n.attrs['data-trust-phase'],n.attrs['data-trust-place'],n.className]);
  if((n.className||'').split(' ').includes('pf-trleg'))o.trleg.push(n.textContent);});
 return o;}
const out=Object.assign({lane:[],frames:[],all_text:ids['t-perf'].textContent},collect());
walk(ids.flowwrap,n=>{if(n.tag==='g'&&(n.attrs['data-id']||'').startsWith('perf_'))out.lane.push([n.attrs['data-id'],n.attrs['class'],n.textContent]);
 if(n.tag==='rect'&&/g-perf/.test(n.attrs['class']||''))out.frames.push(n.attrs['class']);});
out.sec=ids['s-perf'].style.display;
if(process.argv[2]){const h2=fs.readFileSync(process.argv[2],'utf8');
 const s2=h2.match(/<script id="snapshot" type="application\/json">([\s\S]*?)<\/script>/)[1];
 ctx.window.__monitor.renderPerf(JSON.parse(s2));out.again=collect();}
console.log(JSON.stringify(out));
"""


def _mkdir(p):
    p.mkdir(parents=True, exist_ok=True)
    return p


def _swap_basis(o):
    """Invert every `bound_basis` in a snapshot (prefill -> bandwidth_gbps, decode -> xmx_tflops): the swap control."""
    if isinstance(o, dict):
        for k, v in list(o.items()):
            if k == 'bound_basis' and v in ('xmx_tflops', 'bandwidth_gbps'):
                o[k] = 'bandwidth_gbps' if v == 'xmx_tflops' else 'xmx_tflops'
            else:
                _swap_basis(v)
    elif isinstance(o, list):
        for v in o:
            _swap_basis(v)


def _snapshot(root, name, drop_profile=False, kind=None, swap=False, confirm=False, temp_mc=None, sidecar=None,
              probe=False, age=1):
    """`kind` = a perf_fixtures.trust_tree kind (the only way a trust tree is built); None = the default build().
    `confirm` rewrites the tree's profile as `confirmed` (noderived-untrusted: profile confirmed, no platform-derived.json).
    Sensor knobs: `temp_mc` constant temp column ('' = empty column), `sidecar` text of prefill_freq.csv.temp.json,
    `probe` writes a bw-probe.json, `age` seconds since the last CSV row."""
    base = root / name
    child = perf_fixtures.build(base / 'tree') if kind is None else perf_fixtures.trust_tree(base / 'tree', kind)
    if confirm:
        perf_fixtures.profile(base / 'tree', 'arc-b390-igpu', 'confirmed')
    if kind != 'noderived-untrusted':
        perf_fixtures.build_runs(child)
        d = child / 'runs' / 'box'
        d.mkdir(parents=True, exist_ok=True)
        t_end = time.time() - age
        rows = ['t,act,cur,status,reason_pl1,reason_thermal,temp_mC']
        for i in range(60):
            tm = 61000 + i * 20 if temp_mc is None else temp_mc
            rows.append(f'{t_end - (59 - i) * 0.5:.4f},{1800 + (i % 7) * 40},2400,0,0,0,{tm}')
        (d / 'prefill_freq.csv').write_text('\n'.join(rows) + '\n', encoding='utf-8')
        if sidecar is not None:
            (d / 'prefill_freq.csv.temp.json').write_text(sidecar, encoding='utf-8')
        if probe:
            (d / 'bw-probe.json').write_text(json.dumps(dict(
                box='sas-box', probed_at=time.time() - 30, perf_event_paranoid=4, pmus=['xe_0000_00_02.0', 'cpu'],
                xe_events=['engine-active-ticks', 'gt-c6-residency'], bw_events=[],
                tools_absent=['xpu-smi', 'vtune-lite'], tools_found=[])), encoding='utf-8')
    if drop_profile:
        (child / 'platform-derived.json').unlink()
    out = base / 'out'
    out.mkdir(parents=True, exist_ok=True)
    llm_backend._PREV.clear()
    state = server.State(server.parse_args(['--out', str(out), '--port', '0', '--host', '127.0.0.1',
                                            '--task-dir', str(child), '--home', str(base / 'home'),
                                            '--laiath', str(base / 'laiath'),
                                            # --task-dir binds only in local mode (collect._live_layout): an empty projects dir selects it
                                            '--projects-dir', str(_mkdir(base / 'projects'))]))
    state.collect_once()
    page = base / 'final.html'
    snap_path = out / 'snapshot.json'
    if swap:
        s = json.loads(snap_path.read_text(encoding='utf-8'))
        _swap_basis(s)
        snap_path.write_text(json.dumps(s), encoding='utf-8')
    subprocess.run([sys.executable, str(RENDER), '--snapshot', str(snap_path), '--out', str(page)],
                   check=True, timeout=60)
    return page


def _run(page, page2=None):
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    cmd = [node, '-e', _STUB, str(page)] + ([str(page2)] if page2 else [])
    r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_perf_page_fixture(tmp_path):
    d = _run(_snapshot(tmp_path, 'fx'))
    for i in PERF_IDS:
        assert i in d['ids'], i
    pen = d['ids']['perf-penalty']
    for col in ('raw roofline (no penalty)', 'raw roofline %', 'roofline (with penalty)', 'penalty (roofline / raw roofline)', 'tier / eta inputs', 'target rule', 'clock scaling'):
        assert col in pen, col
    assert 'no platform profile' not in pen
    terms = d['ids']['perf-terms']
    for w in ('raw roofline = roofline without penalty', 'roofline = roofline with penalty',
              'roofline % = measured / roofline', 'raw roofline % = measured / raw roofline'):
        assert w in terms, w
    assert 'TTFT ~ server prefill time (derived)' in d['ids']['perf-phase-prefill']
    assert 'TPOT' in d['ids']['perf-phase-decode'] and 'derived' in d['ids']['perf-phase-decode']
    live = d['ids']['perf-live']
    assert 'as of ' in live
    assert 'not captured (' in live  # no machine-liveness file, and the hardware bandwidth counter is never captured
    assert 'GPU frequency' in live and 'throttle' in live
    assert 'round 2 of 5' in d['ids']['perf-phase-prefill'] or 'of 5' in d['ids']['perf-loop']
    assert len(d['lane']) == 6
    assert all('g-perf' in c for _, c, _ in d['lane'])
    assert d['frames'], 'group frame carries g-perf'
    assert d['trust'] == [] and 'perf-trust' not in d['ids'], 'a confirmed default profile draws no trust mark (RT-60)'


def _perf_nodes(o, acc):
    if isinstance(o, dict):
        if 'metrics' in o and 'live' in o:
            acc.append(o)
        for v in o.values():
            _perf_nodes(v, acc)
    elif isinstance(o, list):
        for v in o:
            _perf_nodes(v, acc)
    return acc


def _edit_page(page, name, edit):
    """Rewrite the embedded snapshot of a built page: `edit(perf_dict)` per perf node."""
    html = page.read_text(encoding='utf-8')
    m = re.search(r'(<script id="snapshot" type="application/json">)([\s\S]*?)(</script>)', html)
    snap = json.loads(m.group(2))
    nodes = _perf_nodes(snap, [])
    assert nodes, 'no perf node with live + metrics in the snapshot'
    for pf in nodes:
        edit(pf)
    out = page.with_name(name)
    out.write_text(html[:m.start(2)] + json.dumps(snap).replace('</', '<\\/') + html[m.end(2):], encoding='utf-8')
    return out


def test_perf_live_busy_rounded_and_empty_table_note(tmp_path):
    page = _snapshot(tmp_path, 'rd')

    def raw(pf):
        pf['live']['machine'] = {'state': 'live', 'gpu_busy_pct': 0.2228327635587779, 'cpu_busy_pct': 1.8850987435,
                                 'gpu_name': 'gpu0', 'gpu_mem': []}
        pf['metrics'] = []
    live = _run(_edit_page(page, 'raw.html', raw))['ids']['perf-live']
    assert '0.2 %' in live and '1.9 %' in live, live
    assert not re.search(r'\d+\.\d{8,}', live), live

    def absent(pf):
        pf['live']['machine'] = {'state': 'live', 'gpu_busy_pct': None, 'gpu_name': 'gpu0', 'gpu_mem': []}
    live2 = _run(_edit_page(page, 'absent.html', absent))['ids']['perf-live']
    assert 'busy' in live2 and 'cpu busy - ' in live2 and not re.search(r'\d+\.\d{8,}', live2), live2

    # the empty-table note: present with metrics == [], absent with a metric (the control)
    def empty(pf):
        pf['metrics'] = []
    page_text = lambda p: _run(p)  # noqa: E731
    d_empty = page_text(_edit_page(page, 'empty.html', empty))
    assert d_empty['all_text'].count('no roofline point yet') == 1
    d_full = page_text(page)
    assert 'no roofline point yet' not in d_full['all_text']


SIDE = json.dumps({'kind': 'soc-proxy', 'label': 'thermal:TCPU', 'path': 'p', 'note': 'SoC CPU zone; the iGPU has no own sensor'})
_BARE_GPU = re.compile(r'(?<!not )GPU')


@pytest.mark.parametrize('case', ['live', 'stale', 'nosidecar', 'nulltemp'])
def test_perf_page_temp(tmp_path, case):
    kw = dict(live=dict(temp_mc=43050, sidecar=SIDE, probe=True),
              stale=dict(temp_mc=43050, sidecar=SIDE, probe=True, age=120),
              nosidecar=dict(temp_mc=43050),
              nulltemp=dict(temp_mc='')).get(case)
    d = _run(_snapshot(tmp_path, case, **kw))
    live, temp, cap = d['ids']['perf-live'], d['temp'], ' | '.join(d['cap'])
    bare = int(any(_BARE_GPU.search(c) for c in d['cap']))
    res = dict(case=case, bare=bare)
    assert bare == 0, cap
    if case in ('live', 'stale'):
        assert len(temp) == 1 and re.fullmatch(r'43\.[01] C', temp[0]), temp
        assert 'proxy, not GPU die' in cap and 'temp: thermal:TCPU' in live, (cap, live)
        assert 'sas-box' in live and 'perf_event_paranoid=4' in live and 'bw-probe.json' in live, live
        res.update(text=temp[0], proxy=int('proxy, not GPU die' in cap), box=int('sas-box' in live),
                   src=int('bw-probe.json' in live))
        if case == 'stale':
            assert re.search(r'last sample \d+ s ago', live), live
            res['stale'] = 1
    elif case == 'nosidecar':
        assert len(temp) == 1 and re.fullmatch(r'43\.[01] C', temp[0]), temp
        assert 'source unknown (no .temp.json; may be CPU)' in cap, cap
        res['nosidecar_caption'] = 1
    else:
        assert temp == [] and 'not captured (temperature: ' in live and '.temp.json' in live, live
        res['nullreason'] = 1
    assert 'not captured (' in live or case != 'nulltemp'
    _SENSE_RES[case] = res
    if len(_SENSE_RES) == 4:
        r = _SENSE_RES
        print('SENSORS page temp_text=%s caption_proxy=%d caption_bare_gpu=%d nullreason_sidecar=%d hw_reason_box=%d '
              'hw_src=%d stale_temp=%d nosidecar_caption=%d' % (
                  r['live']['text'], r['live']['proxy'], max(v['bare'] for v in r.values()), r['nulltemp']['nullreason'],
                  r['live']['box'], r['live']['src'], r['stale'].get('stale', 0), r['nosidecar']['nosidecar_caption']))


_SENSE_RES = {}


def test_perf_page_no_profile(tmp_path):
    d = _run(_snapshot(tmp_path, 'np', drop_profile=True))
    assert 'no platform profile: rooflines pending' in d['ids']['perf-penalty']


PLACES = ['banner', 'basis', 'penalty_pre', 'penalty_dec', 'phase_pre', 'phase_dec', 'roof_pre', 'roof_dec', 'live', 'absent']
LEG_BAD, LEG_WARN = 'untrusted profile value', 'unconfirmed or changed profile value'
EXP_UNTRUSTED = dict(banner=(1, 1), basis=(1, 1), penalty_pre=(4, 0), penalty_dec=(0, 4), phase_pre=(2, 0), phase_dec=(0, 2),
                     roof_pre=(2, 0), roof_dec=(0, 2), live=(0, 1))
EXP_CONFIRMED = dict(banner=(0, 2), basis=(0, 2), penalty_pre=(0, 4), penalty_dec=(0, 4), phase_pre=(0, 2), phase_dec=(0, 2),
                     roof_pre=(0, 2), roof_dec=(0, 2), live=(0, 1))
EXP_NODERIVED = dict(banner=(1, 1), absent=(1, 1))


def _counts(d):
    """Per place x data-trust-phase x level counts with the Chrome probe's selectors: [data-trust].pf-tr-bad / .pf-tr-warn."""
    c = {p: [0, 0] for p in PLACES}
    for key, ph, place, cls in d['trust']:
        k = f'{place}_{"pre" if ph == "prefill" else "dec"}' if place in ('penalty', 'phase', 'roof') else place
        cl = cls.split()
        if 'pf-tr-bad' in cl:
            c[k][0] += 1
        if 'pf-tr-warn' in cl:
            c[k][1] += 1
    return c


def _tot(d):
    c = _counts(d)
    return sum(v[0] for v in c.values()), sum(v[1] for v in c.values())


def _match(d, exp):
    c = _counts(d)
    return all(tuple(c[p]) == exp.get(p, (0, 0)) for p in PLACES)


def _pl(d):
    c = _counts(d)
    return ' '.join(f'{p}={c[p][0]}/{c[p][1]}' for p in PLACES if p in ('banner', 'basis', 'penalty_pre', 'penalty_dec',
                    'phase_pre', 'phase_dec', 'roof_pre', 'roof_dec', 'live'))


def _legend(d):
    return sum(1 for x in d['legend'] if x in (LEG_BAD, LEG_WARN))


def test_perf_page_trust(tmp_path):
    print('')
    # remeasured-untrusted: the exact C-TRUST fixture counts, key-to-level (DA-12), banner is not a mark
    d = _run(_snapshot(tmp_path, 'ru', kind='remeasured-untrusted'))
    assert _match(d, EXP_UNTRUSTED), _counts(d)
    assert _tot(d) == (10, 11)
    for key, _, _, cls in d['trust']:
        want = 'pf-tr-bad' if key == 'xmx_tflops' else 'pf-tr-warn'
        assert key in ('xmx_tflops', 'bandwidth_gbps') and want in cls.split(), (key, cls)
    assert LEG_BAD in d['legend'] and LEG_WARN in d['legend'] and _legend(d) == 2
    assert len(d['trleg']) == 1 and 'solid red' in d['trleg'][0] and 'dashed purple' in d['trleg'][0]
    assert 'pf-tr-bad' not in d['banner_cls'] and 'pf-tr-warn' not in d['banner_cls'] and 'perf-trust' in d['ids']
    print(f'TRUST-PAGE remeasured-untrusted {_pl(d)} bad=10 warn=11 legend=2 legtext=1')
    # swap control: bound_basis inverted must fail the per-place assertion
    ds = _run(_snapshot(tmp_path, 'sw', kind='remeasured-untrusted', swap=True))
    assert not _match(ds, EXP_UNTRUSTED), 'swap not detected'
    print('TRUST-PAGE swap detected=1')
    # remeasured-confirmed: all warn, only the unconfirmed-or-changed legend item
    d = _run(_snapshot(tmp_path, 'rc', kind='remeasured-confirmed'))
    assert _match(d, EXP_CONFIRMED), _counts(d)
    assert _tot(d) == (0, 21) and LEG_WARN in d['legend'] and LEG_BAD not in d['legend'] and _legend(d) == 1
    print(f'TRUST-PAGE remeasured-confirmed {_pl(d)} bad=0 warn=21 legend=1')
    # noderived-untrusted (V05 shape): marks only on the banner chips and the absent-basis row
    d = _run(_snapshot(tmp_path, 'nd', kind='noderived-untrusted'))
    assert _match(d, EXP_NODERIVED), _counts(d)
    assert _tot(d) == (2, 2) and _legend(d) == 2 and 'rooflines pending: platform profile arc-b390-igpu is untrusted' in d['ids']['perf-penalty']
    print('TRUST-PAGE noderived-untrusted banner=1/1 absent=1/1 bad=2 warn=2 legend=2')
    # noderived-confirmed (DA-11): profile exists, no platform-derived.json: the profile-values row, no marks, no legend
    d = _run(_snapshot(tmp_path, 'ndc', kind='noderived-untrusted', confirm=True))
    pen = d['ids']['perf-penalty']
    assert d['trust'] == [] and 'perf-trust' not in d['ids'] and _legend(d) == 0, d['trust']
    assert 'rooflines pending: platform profile arc-b390-igpu is confirmed' in pen and 'no platform profile' not in pen, pen
    print('TRUST-PAGE noderived-confirmed bad=0 warn=0 legend=0 banner=0 row=1')
    # confirmed (DA-11): nothing drawn
    d = _run(_snapshot(tmp_path, 'cf', kind='confirmed'))
    assert d['trust'] == [] and _legend(d) == 0 and 'perf-trust' not in d['ids'] and d['trleg'] == []
    print('TRUST-PAGE confirmed bad=0 warn=0 legend=0 banner=0')
    # missing / unreadable: warn banner naming id and state, no value mark, selector counts 0
    nb = 0
    for k in ('missing', 'unreadable'):
        d = _run(_snapshot(tmp_path, k, kind=k))
        b = d['ids'].get('perf-trust', '')
        assert 'bmg-g31-b60' in b and k in b, b
        assert d['trust'] == [] and _tot(d) == (0, 0) and _legend(d) == 0
        assert 'pf-tr-bad' not in d['banner_cls'] and 'pf-tr-warn' not in d['banner_cls']
        nb += 1
    print(f'TRUST-PAGE missing-unreadable banner={nb} marks=0 bad=0 warn=0')
    # re-render untrusted -> confirmed in one DOM leaves nothing behind
    d = _run(_snapshot(tmp_path, 'r1', kind='remeasured-untrusted'), _snapshot(tmp_path, 'r2', kind='confirmed'))
    a = d['again']
    assert d['trust'] and a['trust'] == [] and 'perf-trust' not in a['ids'] and _legend(a) == 0
    print(f'TRUST-PAGE rerender-confirmed data_trust={len(a["trust"])} banner={int("perf-trust" in a["ids"])} legend={_legend(a)}')
