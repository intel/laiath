# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""GPU memory donut on the Machines panel (prd (k), plan.md section 24: C-MEMPASS, C-MEMPAGE, C-ENGLISH).

Collector pass-through of gpu_mem / gpu_mem_reason, the page's memory donut (percent inside, `<u> / <t> GiB` under it,
named title, `?` with the reason when unreadable, never 0%), no busy donut for a software adapter, the reference text,
and the English-only scan of the monitor sources. The page tests render index.html under node through the helpers of
test_harness_monitor_gauges.py (imported, not copied); they skip when node is missing (gate RA-5)."""
import importlib.util
import re
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HM = ROOT / 'scripts'
INDEX = HM / 'static' / 'index.html'

_spec = importlib.util.spec_from_file_location('hm_gauges_helpers', HERE / 'test_harness_monitor_gauges.py')
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)
mf = G.mf

GIB = 1073741824

# Code-point ranges that count as Chinese / Japanese / Korean text (one definition: C-ENGLISH source scan here and the
# rendered-page `english` check of machine_mem_live.py, which imports it; DA-66).
CJK_RANGES = (
    (0x3000, 0x303F), (0x3040, 0x30FF), (0x3400, 0x4DBF), (0x4E00, 0x9FFF),
    (0xAC00, 0xD7AF), (0xF900, 0xFAFF), (0xFF00, 0xFFEF),
)


def _is_cjk(cp):
    return any(lo <= cp <= hi for lo, hi in CJK_RANGES)


@pytest.fixture(scope='module')
def base(tmp_path_factory):
    """snapshot of the 'debugging' fixture with no machine-liveness file anywhere."""
    root = tmp_path_factory.mktemp('gmbase') / 'fx'
    mf.build(root, 'debugging', G.NOW)
    return G._serve(root, root.parent / 'out')


def _ent(i=0, name='Intel Arc B70', pool='dedicated', used=12 * GIB, total=16 * GIB, reason='ok', **kw):
    d = dict(id=f'card{i}', name=name, pool=pool, pci=f'0000:8{i}:00.0', used=used, total=total, reason=reason)
    d.update(kw)  # e.g. class=, note=
    return d


def _mem_gauges(t):
    return [g for g in G._gauges(t) if 'g-memg' in G._tok(g)]


def _busy_gauges(t):
    return [g for g in G._gauges(t) if 'g-memg' not in G._tok(g)]


def test_gpu_mem_from_collector(tmp_path):
    root = tmp_path / 'fx'
    mf.build(root, 'debugging', G.NOW)
    now = time.time()
    ents = [_ent(0), _ent(1, name='Intel Arc B60', used=0, total=8 * GIB)]
    ent = dict(reachable=True, target='local', uptime_s=1000.0, load1=0.1, gpus=[], gpu_reason='', os='linux',
               last_sample=mf._iso(now - 1), cpu_busy_pct=5.0, cpu_state='idle')
    mf._wjson(root / 'artifacts' / 'machine-liveness.json', {
        'schema': 'laiath.machine-liveness/v1', 'updated': mf._iso(now), 'writer_pid': 1, 'interval_s': 30.0,
        'machines': {'gpu': dict(ent, gpu_mem=ents, gpu_mem_reason='ok'),
                     'local': dict(ent),  # a sampler older than the field: no gpu_mem_reason key at all
                     'other': dict(ent, gpu_mem=None, gpu_mem_reason='counter not readable: x')}})
    snap = G._serve(root, tmp_path / 'out')
    by = {m['machine']: m for m in snap['header']['machines']}
    assert by['gpu']['gpu_mem_reason'] == 'ok'
    assert len(by['gpu']['gpu_mem']) == 2
    for got, want in zip(by['gpu']['gpu_mem'], ents):
        for k in ('id', 'name', 'pool', 'pci', 'used', 'total', 'reason'):
            assert got[k] == want[k], (k, got, want)
    assert 'gpu_mem' not in by['local'] and 'gpu_mem_reason' not in by['local']
    assert by['other']['gpu_mem'] is None and by['other']['gpu_mem_reason'] == 'counter not readable: x'


def test_gpu_mem_donut_pct_and_gib(tmp_path, base):
    gp = [G._gpu(0, 40.0, 'busy', id='gt0', card='card0', name='Intel Arc B70'),
          G._gpu(1, 10.0, 'busy', id='gt1', card='card1', name='Intel Arc B60')]
    m = G._mc('gpu', gpus=gp, gpu_mem=[_ent(1, name='Intel Arc B60', used=GIB, total=4 * GIB), _ent(0)],
              gpu_mem_reason='ok')
    t = G._render(tmp_path, G._with(base, [m]))
    order = [(('mem' if 'g-memg' in G._tok(g) else 'busy'), G._pct(g)) for g in G._gauges(t)]
    # CPU, busy card0, mem card0, busy card1, mem card1: each memory donut right after its own busy donut
    assert order == [('busy', '3%'), ('busy', '40%'), ('mem', '75%'), ('busy', '10%'), ('mem', '25%')], order
    mems = _mem_gauges(t)
    assert G._sub(mems[0]) == '12.0 / 16.0 GiB' and G._sub(mems[1]) == '1.0 / 4.0 GiB'
    assert G._title(mems[0]) == 'gpu · Intel Arc B70 · dedicated memory'
    assert G._part(mems[0], 'g-title')['attrs']['title'] == 'gpu · Intel Arc B70 · dedicated memory'
    assert 'luid_' not in G._text(t)
    assert all('g-memg' not in G._tok(g) for g in _busy_gauges(t))
    # g-memg rows (DA-68): the full title wraps, it is never cut by an ellipsis; CPU and busy titles wrap the same way
    html = INDEX.read_text(encoding='utf-8')
    w = re.search(r'\.gauge\.g-memg\{([^}]*)\}', html)
    assert w and 'width:176px' in w.group(1).replace(' ', '')
    r = re.search(r'\.g-memg \.g-title\{([^}]*)\}', html).group(1).replace(' ', '')
    for want in ('white-space:normal', 'overflow:visible', 'text-overflow:clip', 'overflow-wrap:anywhere'):
        assert want in r, r
    busy_rule = re.search(r'\.g-title\{([^}]*)\}', html).group(1).replace(' ', '')
    assert 'white-space:normal' in busy_rule and 'overflow-wrap:anywhere' in busy_rule
    assert not any(t in busy_rule for t in ('nowrap', 'overflow:hidden', 'text-overflow:ellipsis'))
    # the used arc of a memory donut is the run colour, like a busy gauge (DA-7)
    assert re.search(r'\.g-mem \.g-arc\{[^}]*fill:var\(--run\)', html)
    # an entry that matches no busy donut is appended after the busy donuts; a Windows-style id match also places it
    m2 = G._mc('win', gpus=[G._gpu(0, 5.0, 'idle', id='luid_0x0_0x1_phys_0', name='Arc A380')],
               gpu_mem=[_ent(9, name='Arc A380', pool='dedicated')], gpu_mem_reason='ok')
    m2['gpu_mem'][0]['id'] = 'luid_0x0_0x1_phys_0'
    m3 = G._mc('lone', gpu_mem=[_ent(7, name=None, pool='shared')], gpu_mem_reason='ok')
    (tmp_path / 'b').mkdir()
    t2 = G._render(tmp_path / 'b', G._with(base, [m2, m3]))
    seq = [('mem' if 'g-memg' in G._tok(g) else 'busy') for g in G._gauges(t2)]
    assert seq == ['busy', 'busy', 'mem', 'busy', 'mem']
    assert G._title(_mem_gauges(t2)[0]) == 'win · Arc A380 · dedicated memory'
    assert G._title(_mem_gauges(t2)[1]) == 'lone · GPU name unknown · shared memory'
    assert 'luid_' not in ' '.join(G._title(g) for g in _mem_gauges(t2))
    # over the limit (a soft limit, DA-79): the true percent, the full arc, the unchanged sub, a tooltip; never `?`
    over = _ent(0, name='Intel Arc B70', pool='shared', used=int(1.05 * 16 * GIB), total=16 * GIB)
    (tmp_path / 'o').mkdir()
    t3 = G._render(tmp_path / 'o', G._with(base, [G._mc('gpu', gpus=[], gpu_mem=[over], gpu_mem_reason='ok')]))
    og = _mem_gauges(t3)[0]
    assert G._pct(og) == '105%' and '?' not in G._pct(og)
    arc = G._arc(og)
    assert arc['tag'] == 'circle' and arc['attrs']['r'] == '40'
    assert G._sub(og) == f'{over["used"] / GIB:.1f} / 16.0 GiB'
    tip = G._part(og, 'g-title')['attrs']['title']
    assert 'above the limit (soft limit)' in tip and tip.startswith('gpu · Intel Arc B70 · shared memory'), tip
    assert G._title(og) == 'gpu · Intel Arc B70 · shared memory'
    # an entry note goes to the tooltip only (DA-80): the visible title and the sub stay
    nt = _ent(0, name='Intel Arc B70', pool='shared', note='total is the TTM pages_limit, 12 GiB stolen')
    (tmp_path / 'n').mkdir()
    t4 = G._render(tmp_path / 'n', G._with(base, [G._mc('gpu', gpus=[], gpu_mem=[nt], gpu_mem_reason='ok')]))
    ng = _mem_gauges(t4)[0]
    assert 'total is the TTM pages_limit, 12 GiB stolen' in G._part(ng, 'g-title')['attrs']['title']
    assert G._title(ng) == 'gpu · Intel Arc B70 · shared memory' and G._sub(ng) == '12.0 / 16.0 GiB'
    assert G._pct(ng) == '75%' and 'above the limit' not in G._part(ng, 'g-title')['attrs']['title']


def test_gauge_row_donuts_aligned(tmp_path, base):
    # D128: a wrapped (long) memory title must not move the svgs: the row aligns to flex-start and every donut
    # starts with its svg.g-pie
    html = INDEX.read_text(encoding='utf-8')
    rule = re.search(r'\.g-row\{([^}]*)\}', html).group(1).replace(' ', '')
    assert 'align-items:flex-start' in rule, rule
    long_name = 'Intel Arc Pro Graphics with a very long marketing name for wrapping xx'
    assert len(long_name) >= 70
    gp = [G._gpu(0, 40.0, 'busy', id='gt0', card='card0', name='Intel Arc B70')]
    m = G._mc('gpu', gpus=gp, gpu_mem=[_ent(0, name=long_name)], gpu_mem_reason='ok')
    t = G._render(tmp_path, G._with(base, [m]))
    rows = [n for n in G._walk(t) if 'g-row' in G._tok(n)]
    assert len(rows) == 1
    gs = [k for k in G._walk(rows[0]) if 'gauge' in G._tok(k)]
    assert len(gs) == 3 and sum('g-memg' in G._tok(g) for g in gs) == 1
    for g in gs:
        assert g['kids'][0]['tag'] == 'svg' and 'g-pie' in G._tok(g['kids'][0]), g['kids'][0]
        assert 'g-title' in G._tok(g['kids'][1]) and 'g-sub' in G._tok(g['kids'][2])
    assert long_name in G._title(_mem_gauges(t)[0])


def test_gpu_mem_title_pool_by_class(tmp_path, base):
    # D129/D130/D134 page side: the pool word comes from the entry (class integrated -> shared, discrete -> dedicated);
    # a pool unknown entry draws no donut; the old device / system words never reach a title
    ents = [_ent(0, name='Arc iGPU', pool='shared', used=2 * GIB, total=8 * GIB, **{'class': 'integrated'}),
            _ent(1, name='Arc dGPU', pool='dedicated', **{'class': 'discrete'}),
            _ent(2, name='Arc Mystery', pool='unknown', used=None, total=None,
                 reason='counter not readable: class unknown', **{'class': 'unknown'})]
    m = G._mc('gpu', gpus=[], gpu_mem=ents, gpu_mem_reason='mixed')
    t = G._render(tmp_path, G._with(base, [m]))
    titles = [G._title(g) for g in _mem_gauges(t)]
    assert [x.rsplit(' · ', 1)[1] for x in titles] == ['shared memory', 'dedicated memory'], titles
    for x in titles:
        assert 'device memory' not in x and 'system memory' not in x and 'luid_' not in x, x
    assert 'unknown memory' not in G._text(t) and 'class unknown' not in G._text(t)


def test_gpu_mem_unknown_reasons(tmp_path, base):
    perm = _ent(0, used=None, reason='no permission: Sysman reports no device memory use')
    tot = _ent(1, name='Arc B', pool='dedicated', used=3 * GIB, total=None, reason='total unknown: GETSEGMENTSIZE failed')
    cnt = _ent(2, name='Arc C', pool='unknown', used=None, total=None,
               reason='counter not readable: adapter PCI bus not readable')
    m = G._mc('gpu', gpus=[], gpu_mem=[perm, tot, cnt], gpu_mem_reason='mixed')
    t = G._render(tmp_path, G._with(base, [m]))
    mems = _mem_gauges(t)
    assert [G._pct(g) for g in mems] == ['?', '?']  # the pool unknown entry draws no donut
    assert G._sub(mems[0]) == 'unknown (no permission: Sysman reports no device memory use) · 16.0 GiB total'
    assert G._sub(mems[1]) == 'used 3.0 GiB / total unknown (total unknown: GETSEGMENTSIZE failed)'
    assert 'adapter PCI bus not readable' not in G._text(t)
    for g in mems:
        assert 'g-unknown' in G._tok(g) and G._arc(g) is None and G._pct(g) != '0%'
    assert '0%' not in ' '.join(G._pct(g) for g in mems)
    # an empty gpu_mem with a reason: one line, no donut, never 0%
    (tmp_path / 'e').mkdir()
    t = G._render(tmp_path / 'e', G._with(base, [G._mc('gpu', gpu_mem=[], gpu_mem_reason='no Intel GPU card')]))
    assert 'GPU memory unknown (no Intel GPU card)' in G._text(t) and _mem_gauges(t) == []
    (tmp_path / 'n').mkdir()
    t = G._render(tmp_path / 'n', G._with(base, [G._mc('gpu', gpu_mem=None, gpu_mem_reason='adapter list not readable')]))
    assert 'GPU memory unknown (adapter list not readable)' in G._text(t) and _mem_gauges(t) == []
    # version skew: a machine entry without the gpu_mem_reason key at all
    (tmp_path / 'k').mkdir()
    t = G._render(tmp_path / 'k', G._with(base, [G._mc('local')]))
    assert 'GPU memory unknown (sampler does not report GPU memory)' in G._text(t) and _mem_gauges(t) == []


def test_gpu_mem_no_software_donut(tmp_path, base):
    sw = G._gpu(0, 0.0, 'idle', id='luid_0x0_0xF83F_phys_0', kind='software', name=None)
    t = G._render(tmp_path, G._with(base, [G._mc('local', gpus=[sw])]))
    assert len(G._gauges(t)) == 1  # the CPU donut only
    assert 'GPU n/a (software adapter only)' in G._text(t)
    assert 'software' not in ' '.join(G._title(g) for g in G._gauges(t))
    (tmp_path / 'b').mkdir()
    real = G._gpu(1, 20.0, 'busy', id='gt1', name='Arc A380')
    t = G._render(tmp_path / 'b', G._with(base, [G._mc('local', gpus=[sw, real])]))
    ga = G._gauges(t)
    assert len(ga) == 2 and [G._title(g) for g in ga][1] == 'local · GPU Arc A380'
    assert 'software adapter only' not in G._text(t)


def test_gpu_mem_stale_wins(tmp_path, base):
    ents = [_ent(0)]
    st = G._mc('local', gpus=[], gpu_mem=ents, gpu_mem_reason='ok', stale=True, age=300.0)
    down = G._mc('gpu', gpus=[], gpu_mem=ents, gpu_mem_reason='ok', reachable=False)
    t = G._render(tmp_path, G._with(base, [down, st]))
    mems = _mem_gauges(t)
    assert len(mems) == 2
    assert 'g-unknown' in G._tok(mems[0]) and G._pct(mems[0]) == '?' and G._sub(mems[0]) == 'unknown (unreachable)'
    assert 'g-stale' in G._tok(mems[1]) and G._pct(mems[1]) == 'stale'
    assert G._sub(mems[1]) == 'stale · last 5m 0s ago'
    for g in mems:
        assert 'GiB' not in G._text(g) and '%' not in G._text(g) and G._arc(g) is None


def test_gpu_mem_reference_doc():
    mods = sorted((ROOT / 'modules').glob('*.md'))
    t = '\n\n'.join(p.read_text(encoding='utf-8') for p in [ROOT / 'reference.md', *mods])
    for want in ('GPU memory', 'GPU n/a (software adapter only)', 'GPU memory unknown (', 'no permission:',
                 'counter not readable:', 'total unknown:', 'dedicated', 'shared', 'unknown', 'IsIntegrated',
                 'ZE_DEVICE_PROPERTY_FLAG_INTEGRATED', 'pages_limit', 'soft limit', 'stolen'):
        assert want in t, want
    for gone in ('PCI bus', 'system memory modules'):
        assert gone not in t, gone


_ESC = (re.compile(r'\\u([0-9a-fA-F]{4})'), re.compile(r'\\u\{([0-9a-fA-F]+)\}'), re.compile(r'\\U([0-9a-fA-F]{8})'),
        re.compile(r'&#[xX]([0-9a-fA-F]+);'))
_DEC = re.compile(r'&#([0-9]+);')


def _scan_files():
    out = []
    for p in sorted(HM.rglob('*')):
        rel = p.relative_to(HM).as_posix()
        if (not p.is_file() or '__pycache__' in p.parts or rel.startswith('static/vendor/')
                or p.suffix not in ('.py', '.html', '.js', '.css', '.json')):
            continue
        out.append(p)
    out += [ROOT / 'reference.md', *sorted((ROOT / 'modules').glob('*.md')), ROOT / 'SKILL.md', ROOT / 'launch.py']
    return out


def test_monitor_text_no_cjk():
    files = _scan_files()
    rels = [f.relative_to(ROOT).as_posix() for f in files]
    assert files and 'scripts/static/index.html' in rels and 'scripts/collect.py' in rels, rels
    assert not any('static/vendor/' in r for r in rels), [r for r in rels if 'static/vendor/' in r]
    hits = []
    for f, rel in zip(files, rels):
        for n, line in enumerate(f.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
            for ch in line:
                if _is_cjk(ord(ch)):
                    hits.append(f'{rel}:{n}: literal U+{ord(ch):04X}')
            for rx in _ESC:
                for mt in rx.finditer(line):
                    if _is_cjk(int(mt.group(1), 16)):
                        hits.append(f'{rel}:{n}: escape {mt.group(0)}')
            for mt in _DEC.finditer(line):
                if _is_cjk(int(mt.group(1))):
                    hits.append(f'{rel}:{n}: entity {mt.group(0)}')
    assert not hits, 'CJK text in the monitor sources:\n' + '\n'.join(hits[:20])


# ---- page-code version (plan.md section 24.14.8 C-PAGEVER, R130, DA-78) ----
_PAGE_META = '<meta name="monitor-page-sha" content="">'

_PAGEVER_STUB = r"""
const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync(process.argv[1],'utf8');
const cfg=JSON.parse(process.argv[2]);
const snapObj=JSON.parse(fs.readFileSync(cfg.snap,'utf8'));
const js=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].pop()[1];
const mm=html.match(/<meta name="monitor-page-sha" content="([^"]*)">/);
class N{constructor(t){this.tag=t;this.children=[];this.attrs={};this.style={};this._t='';this.className='';}
 appendChild(c){this.children.push(c);return c;} removeChild(c){this.children=this.children.filter(x=>x!==c);}
 querySelectorAll(){return [];} addEventListener(){}
 get firstChild(){return this.children[0]||null;} get lastChild(){return this.children[this.children.length-1]||null;}
 setAttribute(k,v){this.attrs[k]=String(v);} set textContent(v){this._t=String(v);this.children=[];}
 get textContent(){return this._t+this.children.map(c=>c.textContent).join('');}}
const ids={};['hdr','drift','flowwrap','gauges','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg'].forEach(i=>ids[i]=new N('div'));
ids.snapshot={textContent:cfg.static?JSON.stringify(snapObj):''};
let reloads=0,fetches=0;const store={};
const storage=cfg.storage==='throw'?new Proxy({},{get(){throw new Error('denied');},set(){throw new Error('denied');}}):store;
if(cfg.stored)store['monitor-reload-sha']=cfg.stored;
(async()=>{
vm.runInNewContext(js,{document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
 createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i],
 querySelector:s=>s==='meta[name="monitor-page-sha"]'&&mm?{content:mm[1]}:null},window:{},
 fetch:()=>{fetches++;return Promise.resolve({headers:{get:k=>k==='X-Page-Sha'?cfg.hdr:null},json:()=>snapObj});},
 location:{reload(){reloads++;}},sessionStorage:storage,
 setInterval:()=>0,setTimeout:()=>0,Date,JSON,Math,Number,String,isNaN,Object,isFinite});
for(let i=0;i<20;i++)await new Promise(r=>setImmediate(r));
const pv=ids.hdr.children.filter(c=>c.id==='pagever').map(c=>({cls:c.className,text:c.textContent}));
const warn=ids.hdr.children.filter(c=>/(^| )warn( |$)/.test(c.className)&&c.id!=='pagever').map(c=>c.textContent);
console.log(JSON.stringify({reloads,fetches,store:cfg.storage==='throw'?null:store,pagever:pv,warn}));
})();
"""


def _pagever(tmp_path, snap, meta, hdr, storage='ok', stored=None, static=False):
    """index.html (meta stamped `meta`) under node: one poll answered with X-Page-Sha `hdr` -> what the page did."""
    import json
    import shutil
    import subprocess
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    tmp_path.mkdir(parents=True, exist_ok=True)
    sp = tmp_path / 'snap.json'
    sp.write_text(json.dumps(snap), encoding='utf-8')
    page = tmp_path / 'page.html'
    page.write_text(INDEX.read_text(encoding='utf-8').replace(
        _PAGE_META, f'<meta name="monitor-page-sha" content="{meta}">'), encoding='utf-8')
    cfg = dict(snap=str(sp), hdr=hdr, storage=storage, stored=stored, static=static)
    r = subprocess.run([node, '-e', _PAGEVER_STUB, str(page), json.dumps(cfg)],
                       capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out['warn'] == [], out['warn']
    return out


@pytest.mark.heavy
def test_page_sha_served(tmp_path, monkeypatch):
    import contextlib
    import hashlib
    import sys
    import threading
    import urllib.error
    import urllib.request
    if str(HM) not in sys.path:
        sys.path.insert(0, str(HM))
    import server
    raw_a = INDEX.read_bytes()
    assert raw_a.count(_PAGE_META.encode()) == 1, 'index.html holds the empty page-sha meta tag exactly once'
    tmp = tmp_path / 'index.html'
    tmp.write_bytes(raw_a)
    monkeypatch.setattr(server, 'INDEX', tmp)
    out = tmp_path / 'out'
    out.mkdir()
    state = server.State(server.parse_args(['--out', str(out)]))

    @contextlib.contextmanager
    def serving():
        httpd = server.ThreadingHTTPServer(('127.0.0.1', 0), server.make_handler(state))
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        try:
            yield f'http://127.0.0.1:{httpd.server_address[1]}'
        finally:
            httpd.shutdown()
            httpd.server_close()

    def get(base, path):
        try:
            with urllib.request.urlopen(base + path, timeout=15) as r:
                return r.status, r.read(), r.headers
        except urllib.error.HTTPError as e:
            return e.code, e.read(), e.headers

    def meta(sha):
        return f'<meta name="monitor-page-sha" content="{sha}">'.encode()

    with serving() as base:
        sha_a = hashlib.sha256(raw_a).hexdigest()[:12]
        for path in ('/', '/index.html'):
            st, body, _ = get(base, path)
            assert st == 200 and meta(sha_a) in body, (path, st)
            assert body.replace(meta(sha_a), _PAGE_META.encode()) == raw_a  # only the stamp differs
        st, _, h = get(base, '/api/state')
        assert st == 200 and h['X-Page-Sha'] == sha_a, h
        raw_b = raw_a + b'<!-- changed -->\r\n'  # size differs, so the mtime/size cache key changes
        tmp.write_bytes(raw_b)
        sha_b = hashlib.sha256(raw_b).hexdigest()[:12]
        assert sha_b != sha_a
        st, body, _ = get(base, '/')
        assert meta(sha_b) in body and meta(sha_a) not in body
        st, _, h = get(base, '/api/state')
        assert st == 200 and h['X-Page-Sha'] == sha_b, h
        tmp.unlink()  # missing INDEX: 404 page, /api/state without the header, no crash
        assert get(base, '/')[0] == 404
        st, _, h = get(base, '/api/state')
        assert st == 200 and h['X-Page-Sha'] is None
        assert get(base, '/api/health')[0] == 200
    print('test_page_sha_served OK')


@pytest.mark.heavy
def test_page_reload_on_sha_change(tmp_path, base):
    m = 'page code out of date - reload this tab (loaded A, server B)'
    o = _pagever(tmp_path / 'r1', base, 'A', 'B')  # stale tab: one reload, remembered
    assert o['reloads'] == 1 and o['store'] == {'monitor-reload-sha': 'B'} and o['pagever'] == [], o
    o = _pagever(tmp_path / 'r2', base, 'A', 'B', stored='B')  # already reloaded once for B: banner, no loop
    assert o['reloads'] == 0 and len(o['pagever']) == 1 and o['pagever'][0]['text'] == m, o
    assert 'warn' in o['pagever'][0]['cls'].split(), o
    o = _pagever(tmp_path / 'r3', base, 'A', 'B', storage='throw')  # no usable storage: banner, no reload
    assert o['reloads'] == 0 and [p['text'] for p in o['pagever']] == [m], o
    o = _pagever(tmp_path / 'r4', base, 'A', 'A')  # equal sha: nothing
    assert o['reloads'] == 0 and o['pagever'] == [] and o['store'] == {}, o
    o = _pagever(tmp_path / 'r5', base, 'A', None)  # server without the header: nothing
    assert o['reloads'] == 0 and o['pagever'] == [] and o['store'] == {}, o
    o = _pagever(tmp_path / 'r6', base, '', 'B')  # page opened from disk (empty stamp): nothing
    assert o['reloads'] == 0 and o['pagever'] == [] and o['store'] == {}, o
    o = _pagever(tmp_path / 'r7', base, 'A', 'B', static=True)  # embedded snapshot: never polls, never checks
    assert o['reloads'] == 0 and o['pagever'] == [] and o['fetches'] == 0 and o['store'] == {}, o
    print('test_page_reload_on_sha_change OK')
