# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Page half of the Artifacts & iterations section (task 10-28-harness-monitor-artifacts, WP3; plan.md A3 / A6).

The page tests run index.html in a node stub DOM on a fixture snapshot with a hand-made `artifacts` block overlaid.
Node is required (no skips). The two vendor checks are light (no node).
"""
import copy
import hashlib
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
HM = HERE.parent
SCRIPTS = HM / 'scripts'
INDEX = SCRIPTS / 'static' / 'index.html'
VENDOR = SCRIPTS / 'static' / 'vendor'
sys.path.insert(0, str(SCRIPTS))
import render_static  # noqa: E402

heavy = pytest.mark.heavy  # node / server.py subprocesses; the smoke guard only lets marked tests spawn

_STUB = r"""
const fs=require('fs'),vm=require('vm'),path=require('path');
const cfg=JSON.parse(fs.readFileSync(process.argv[1],'utf8'));
const html=fs.readFileSync(cfg.page,'utf8');
const snap=html.match(/<script id="snapshot" type="application\/json">([\s\S]*?)<\/script>/)[1];
let js=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].pop()[1];
class N{constructor(t){this.tag=t;this.children=[];this.attrs={};this.style={};this._t='';this.htmls=[];this.className='';}
 appendChild(c){this.children.push(c);return c;} removeChild(c){this.children=this.children.filter(x=>x!==c);}
 querySelectorAll(){return [];} addEventListener(){}
 insertAdjacentHTML(pos,h){this.htmls.push(h);}
 get firstChild(){return this.children[0]||null;} get lastChild(){return this.children[this.children.length-1]||null;}
 setAttribute(k,v){this.attrs[k]=String(v);} getAttribute(k){return this.attrs[k];}
 set textContent(v){this._t=String(v);this.children=[];this.htmls=[];}
 get textContent(){return this._t+this.children.map(c=>c.textContent).join('');}}
const ids={};['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg','scope','art','art-fold','art-modal'].forEach(i=>ids[i]=new N('div'));
ids['art-fold'].open=false;  // <details> without the open attribute: .open is false, as in a real DOM
ids.snapshot={textContent:cfg.live?'':snap};
const fetched=[],loaded=[],patches=[],calls=[],jfcalls=[],timers=[];  // timers: setTimeout callbacks, recorded, never run
const ctx={fetch:(u)=>{fetched.push(u);
   if(u==='api/state')return Promise.resolve({ok:true,json:()=>Promise.resolve(JSON.parse(snap))});
   const has=Object.prototype.hasOwnProperty.call(cfg.files,u);
   return Promise.resolve({ok:has,text:()=>Promise.resolve(cfg.files[u])});},
 setInterval:()=>0,setTimeout:(f,d)=>{timers.push({f:f,d:d});return 0;},clearTimeout:()=>0,Date,JSON,Math,Number,String,isNaN,Object,Array};
if(cfg.location)ctx.location=cfg.location;
ctx.window=ctx;
const head=new N('head');
head.appendChild=function(c){this.children.push(c);
  if(c.tag==='script'&&c.src){loaded.push(c.src);setImmediate(()=>{
    if(c.src.startsWith('vendor/')){
      if(cfg.vendorFail){c.onerror&&c.onerror();return;}
      const bn=path.basename(c.src);  // artview flags: DOMPurify / JSONFormatter fakes (the stub DOM has no real DOM); marked stays real
      if(bn==='purify.min.js'&&(cfg.fakePurify||cfg.purifyUnsupported)){
        ctx.DOMPurify={isSupported:!cfg.purifyUnsupported,sanitize:(h,cf)=>{calls.push({h:h,c:cf});return 'SANITIZED:'+h;}};
        c.onload&&c.onload();return;}
      if(bn==='json-formatter.umd.js'&&cfg.fakeJson){
        ctx.JSONFormatter=class{constructor(o,open,cf){this.o=o;jfcalls.push({obj:o,open:open,cfg:cf});}
          render(){const d=new N('div');d.className='jf-fake';return d;}};
        c.onload&&c.onload();return;}
      vm.runInContext(fs.readFileSync(path.join(cfg.vendor,path.basename(c.src)),'utf8'),ctx);
      if(path.basename(c.src)==='diff.min.js'){const D=ctx.Diff,orig=D.createTwoFilesPatch;  // record every patch the page asks for
        const w=function(){const r=orig.apply(D,arguments);patches.push({old:arguments[2],new:arguments[3],patch:r});return r;};
        ctx.Diff=Object.assign({},D,{createTwoFilesPatch:w});}
      c.onload&&c.onload();
    }else if(c.src.endsWith('.js')){
      const key=c.src.slice(0,-3);
      if(Object.prototype.hasOwnProperty.call(cfg.files,key)){ctx.__monFile(key,cfg.files[key]);c.onload&&c.onload();}
      else if(cfg.noCallback&&cfg.noCallback===key){c.onload&&c.onload();}
      else{c.onerror&&c.onerror();}
    }});}
  else if(c.tag==='link'&&c.href)loaded.push(c.href);
  return c;};
const artById=(n,i)=>{if(n.id===i)return n;for(const c of n.children){const r=artById(c,i);if(r)return r;}return null;};
ctx.document={createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),createTextNode:t=>{const n=new N('#');n._t=t;return n;},
 getElementById:i=>ids[i]||artById(ids.art,i),head:head};  // ids inside #art (art-stage-<node>) resolve too
vm.createContext(ctx);
vm.runInContext(js,ctx);
const walk=(n,f)=>{f(n);n.children.forEach(c=>walk(c,f));};
const find=(root,p)=>{const r=[];walk(root,n=>{if(p(n))r.push(n);});return r;};
const hasCls=(n,c)=>(' '+n.className+' ').includes(' '+c+' ');
const byCls=(root,c)=>find(root,n=>hasCls(n,c));
const rows=(root)=>find(root,n=>n.tag==='tr');
const rowOf=(root,txt)=>rows(root).find(r=>r.textContent.includes(txt));
const settle=async()=>{for(let i=0;i<30;i++)await new Promise(r=>setImmediate(r));};
const click=(n)=>{if(!n||!n.onclick)throw new Error('no onclick on '+(n&&n.tag));n.onclick({target:n});};
const tab=(label)=>click(byCls(ids.art,'art-tab').find(b=>b.textContent===label));
(async()=>{
 await settle();
 const out=await (async()=>{ %DRIVER% })();
 console.log(JSON.stringify(out));
})().catch(e=>{console.error(e&&e.stack||e);process.exit(1);});
"""


def _need_node():
    node = shutil.which('node')
    assert node, 'node not on PATH'
    return node


def _run(tmp_path, snapshot, driver, live=False, files=None, name='p', **cfg):
    snap = tmp_path / (name + '.json')
    snap.write_text(json.dumps(snapshot, ensure_ascii=False), encoding='utf-8')
    page = tmp_path / (name + '.html')
    # live: the stub empties the embedded snapshot for the page (so staticMode stays false) and serves it as api/state
    page.write_text(render_static.render_snapshot(snap), encoding='utf-8')
    conf = dict(page=str(page), live=live, files=files or {}, vendor=str(VENDOR), **cfg)
    cf = tmp_path / (name + '.cfg.json')
    cf.write_text(json.dumps(conf), encoding='utf-8')
    stub = _STUB.replace('%DRIVER%', driver)
    r = subprocess.run([_need_node(), '-e', stub, str(cf)], capture_output=True, text=True, encoding='utf-8', timeout=90)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _fixture_snapshot(tmp_path):
    spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    root = tmp_path / 'fx'
    mf.build(root, 'debugging', time.time())
    out = root / 'out'
    subprocess.run([sys.executable, str(SCRIPTS / 'server.py'), '--home', str(root / 'home'), '--laiath',
                    str(root / 'laiath'), '--artifacts', str(root / 'artifacts'), '--out', str(out), '--once',
                    '--path-map', f'/work/laiath={root / "laiath"},/work/home={root / "home"}'],
                   check=True, timeout=120)
    return json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def base(tmp_path_factory):
    return _fixture_snapshot(tmp_path_factory.mktemp('artbase'))


T0 = 1_700_000_000


def _v(rev, text_len=100, href=True, binary=False, size=None, agent='plan', subtask='t5', edits=1, path='x'):
    return {'rev': rev, 'sha256': 'a' * 64, 'size': text_len if size is None else size, 'binary': binary,
            'captured_at': T0 + rev * 60, 'href': f'files/task/{path}/r{rev}' if href else None,
            'writer': {'kind': 'agent', 'agent_id': 'a1', 'agent_type': agent, 'subtask': subtask, 'node': 'plan',
                       'edits': edits, 'tool': None}}


def _file(path, revs, stage, **kw):
    vs = [_v(r, path=path, **kw) for r in revs]
    return {'path': path, 'stage': stage, 'owner': stage, 'versioned': True, 'versions': vs,
            'href_latest': vs[-1]['href'] or f'files/current/{path}', 'href_ext': None}


def _nodes(base):
    ids = [n['id'] for n in base['flow']['nodes'] if n.get('group') != 'external']
    return ids[0], ids[1]


def _overlay(base, n0, n1, history='on', files=None, **kw):
    s = copy.deepcopy(base)
    fs = files if files is not None else [
        _file('plan.md', [1, 2, 3], n0),
        _file('validation-testset.yaml', [1, 2], n0),
        _file('scope/scope.json', [1, 2], n0, agent='scope'),
    ]
    fs[0]['href_ext'] = 'http://ci.example/job/1/artifact/t/plan.md'
    art = {'present': True, 'history': history, 'base_sha': 'b' * 40, 'head': 'c' * 40, 'bytes': 1000, 'cap_mb': 200,
           'git_available': True, 'final_url': 'http://ci.example/job/1/final/', 'files': fs,
           'commits': [{'sha': '4ac457a7' + 'd' * 32, 'subject': 'WP1-4 artifacts', 'time': T0 + 900, 'node': n1,
                        'agent_type': 'implement', 'added': 1412, 'deleted': 88, 'href_patch': 'files/commits/4ac457a7.patch'}],
           'worktree': {'added': 3, 'deleted': 1, 'href': 'files/worktree.diff'},
           'pin': {'sha': 'e' * 40, 'href': 'files/pin/e.patch'},
           'build_diff': {'added': 1500, 'deleted': 90, 'href': 'files/build.diff',
                          'href_ext': 'http://ci.example/job/1/artifact/resolve.diff'},
           'stages': [
               {'node': n0, 'label': 'Plan (design)', 'rounds': 4, 'rework': 3,
                'causes': [{'label': 'L2-RT', 'count': 1}, {'label': 'TESTSET-WRONG', 'count': 1}], 'duration_s': 2640,
                'files': [f['path'] for f in fs], 'kind': 'files'},
               {'node': n1, 'label': 'Implement', 'rounds': 1, 'rework': 0, 'causes': [], 'duration_s': 60,
                'files': [], 'kind': 'files'}]}
    art.update(kw)
    s['artifacts'] = art
    for n in s['flow']['nodes']:
        n['artifacts'] = 0
        n['rework'] = 0
    for n in s['flow']['nodes']:
        if n['id'] == n0:
            n['artifacts'], n['rework'] = 5, 3
        if n['id'] == n1:
            n['artifacts'] = 1
    return s


# ---- light checks ----

def test_page_no_cdn():
    t = INDEX.read_text(encoding='utf-8')
    assert not re.search(r'(?:src|href)\s*=\s*["\']?\s*(?:https?:)?//', t)
    for tag in re.findall(r'<(?:script|link)\b[^>]*>', t):
        assert not re.search(r'(?:src|href)\s*=\s*["\']?\s*(?:https?:|//)', tag), tag
    for ref in ('vendor/diff2html.min.js', 'vendor/diff.min.js', 'vendor/diff2html.min.css', 'vendor/purify.min.js',
                'vendor/marked.umd.js', 'vendor/json-formatter.umd.js'):
        assert ref in t, ref
    # the vendor paths are strings of the page script only (lazy loaded), never a <script src> / <link href> in the markup
    for tag in re.findall(r'<(?:script|link)\b[^>]*>', t):
        assert 'vendor/' not in tag, tag


def test_vendor_manifest():
    for n in ('VENDOR.md', 'diff2html.min.js', 'diff2html.min.css', 'diff.min.js', 'LICENSE.diff2html.md',
              'LICENSE.jsdiff', 'marked.umd.js', 'purify.min.js', 'json-formatter.umd.js', 'LICENSE.marked',
              'LICENSE.dompurify', 'LICENSE.json-formatter-js'):
        assert (VENDOR / n).is_file(), n
    md = (VENDOR / 'VENDOR.md').read_text(encoding='utf-8')
    lines = re.findall(r'^sha256\s+([0-9a-f]{64})\s+(\S+)\s*$', md, re.M)
    names = {n for _, n in lines}
    assert {'diff2html.min.js', 'diff2html.min.css', 'diff.min.js', 'LICENSE.diff2html.md', 'LICENSE.jsdiff'} <= names
    assert {'marked.umd.js', 'purify.min.js', 'json-formatter.umd.js', 'LICENSE.marked', 'LICENSE.dompurify',
            'LICENSE.json-formatter-js'} <= names
    for digest, n in lines:
        assert hashlib.sha256((VENDOR / n).read_bytes()).hexdigest() == digest, n
    assert re.search(r'\|\s*diff2html\s*\|\s*3\.4\.56\s*\|', md)
    assert re.search(r'\|\s*diff\s*\|\s*8\.0\.4\s*\|', md)
    # npm dist.integrity of the two tarballs, as pinned in plan.md section A8
    assert 'sha512-u9gfn+BlbHcyO7vItCIC4z49LJDUt31tODzOfAuJ5R1E7IdlRL6KjugcB9zOpejD+XiR+dDZbsnHSQ3g6A/u8A==' in md
    assert 'sha512-DPi0FmjiSU5EvQV0++GFDOJ9ASQUVFh5kD+OzOnYdi7n3Wpm9hWWGfB/O2blfHcMVTL5WkQXSnRiK9makhrcnw==' in md
    # markdown / JSON view libraries (plan.md D-B): pinned versions, npm integrity, elected licence
    assert re.search(r'\|\s*marked\s*\|\s*18\.1\.2\s*\|', md)
    assert re.search(r'\|\s*dompurify\s*\|\s*3\.4\.17\s*\|.*Apache-2\.0', md)
    assert re.search(r'\|\s*json-formatter-js\s*\|\s*2\.5\.23\s*\|', md)
    assert 'sha512-DfOnvLAQ6WYeWxWO1u4RyFOeqyHup6dks5PPqnoFiooU7ipRvidO/2j8plhAHIiZg574E9ZlzSjUiPMLAzFkgg==' in md
    assert 'sha512-B/pSlYVHQ58kqISD/yDjuJ1yfzI34m1gF4lAod2bwSRhiN4K5Cl3H8Af7hqB2PmTL911tdEudnnXn5FnhRoz0w==' in md
    assert 'sha512-Cbm8wHXjo/C56aCePP1VuKvjxoMEmL7g7Ckss1oWFFlCsvOEEbye1kTeaNNaqba1Cl6YpIOYAnK65pUQ8mDIUQ==' in md
    assert '18.1.2' in (VENDOR / 'marked.umd.js').read_text(encoding='utf-8')
    assert '3.4.17' in (VENDOR / 'purify.min.js').read_text(encoding='utf-8')
    assert 'JSONFormatter' in (VENDOR / 'json-formatter.umd.js').read_text(encoding='utf-8')
    for n, word in (('LICENSE.marked', 'MIT'), ('LICENSE.json-formatter-js', 'MIT'), ('LICENSE.dompurify', 'Apache License')):
        lic = (VENDOR / n).read_text(encoding='utf-8')
        assert lic.strip() and word in lic, n
    # the page passes colorScheme 'dark' only because the vendored css carries this class
    assert 'd2h-dark-color-scheme' in (VENDOR / 'diff2html.min.css').read_text(encoding='utf-8')


def test_art_section_folded_markup():
    t = INDEX.read_text(encoding='utf-8')
    sec = re.search(r'<section id="s-art">(.*?)</section>', t, re.S).group(1).strip()
    assert re.fullmatch(r'<details id="art-fold">\s*<summary><h2>Artifacts &amp; iterations</h2></summary>\s*'
                        r'<div id="art"></div>\s*</details>', sec), sec
    assert not re.search(r'<details[^>]*\bopen\b', sec)  # collapsed by default
    assert '#s-art>details>summary' in t  # same summary styling as scope-fold / mf-fold
    # the fold state is not stored (plan.md D-A): no localStorage; the only sessionStorage use is the page-reload guard (C-PAGEVER)
    assert 'localStorage' not in t
    assert t.count('sessionStorage') == t.count("sessionStorage['monitor-reload-sha']") >= 1


# ---- node page tests ----

@heavy
def test_real_vendor_libs_in_node(tmp_path):
    script = r"""
const fs=require('fs'),vm=require('vm'),path=require('path');
const c={};c.window=c;vm.createContext(c);
for(const f of ['diff.min.js','diff2html.min.js','marked.umd.js'])vm.runInContext(fs.readFileSync(path.join(process.argv[1],f),'utf8'),c);
const p=c.window.Diff.createTwoFilesPatch('f.txt','f.txt','one\ntwo\n','one\nthree\n','','',{context:3});
const h=c.window.Diff2Html.html(p,{outputFormat:'line-by-line',colorScheme:'dark'});
const esc=s=>String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;').replace(/'/g,'&#39;');
const md='# Title\n\n<script>alert(1)</script>\n\ntext <img src=x onerror=alert(1)> inline\n\n| a | b |\n|---|---|\n| 1 | 2 |\n';
// the same html override the page passes (index.html artShow): every raw-HTML token, block and inline, becomes escaped text
const m=new c.window.marked.Marked({gfm:true,async:false,renderer:{html:function(t){return esc(t.text);}}}).parse(md);
console.log(JSON.stringify({createTwoFilesPatch:typeof c.window.Diff.createTwoFilesPatch,html:typeof c.window.Diff2Html.html,
 ins:h.includes('d2h-ins'),del:h.includes('d2h-del'),dark:h.includes('d2h-dark-color-scheme'),
 marked:typeof c.window.marked.Marked,h1:m.includes('<h1'),table:m.includes('<table'),
 scriptEsc:m.includes('&lt;script&gt;'),imgEsc:m.includes('&lt;img'),rawTag:/<(script|img)/i.test(m)}));
"""
    r = subprocess.run([_need_node(), '-e', script, str(VENDOR)], capture_output=True, text=True, encoding='utf-8',
                       timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d == {'createTwoFilesPatch': 'function', 'html': 'function', 'ins': True, 'del': True, 'dark': True,
                 'marked': 'function', 'h1': True, 'table': True, 'scriptEsc': True, 'imgEsc': True, 'rawTag': False}


@heavy
def test_section_tabs_rendered(tmp_path, base):
    n0, n1 = _nodes(base)
    snap = _overlay(base, n0, n1)
    driver = r"""
const labels=byCls(ids.art,'art-tab').map(b=>b.textContent);
const legend=byCls(ids.art,'legend')[0].textContent;
const grab=()=>rows(ids.art).map(r=>r.textContent);
tab('By stage');const stage=grab();
tab('Commits');const commits=grab();
tab('All files');const byName=grab().filter(t=>/\.(md|yaml|json)/.test(t)).map(t=>t.split(' ')[0].replace(/(\.md|\.yaml|\.json).*/,'$1'));
click(find(ids.art,n=>n.tag==='th'&&n.textContent.startsWith('Versions'))[0]);
const byVer=grab().filter(t=>/\.(md|yaml|json)/.test(t)).map(t=>t.replace(/(\.md|\.yaml|\.json).*/,'$1'));
click(find(ids.art,n=>n.tag==='th'&&n.textContent.startsWith('Versions'))[0]);
const byVerDesc=grab().filter(t=>/\.(md|yaml|json)/.test(t)).map(t=>t.replace(/(\.md|\.yaml|\.json).*/,'$1'));
return {labels,legend,stage,commits,byName,byVer,byVerDesc};
"""
    d = _run(tmp_path, snap, driver, live=True, location={'origin': 'http://127.0.0.1:8088'})
    assert d['labels'] == ['By stage', 'Commits', 'All files']
    assert 'artifacts 3' in d['legend'] and 'commits 1 +1 uncommitted' in d['legend'] and 'rework 3' in d['legend']
    assert 'LIVE · http://127.0.0.1:8088' in d['legend'] and 'FINAL' in d['legend']
    grp = next(t for t in d['stage'] if t.startswith('Plan (design)'))
    assert '4 rounds' in grp and '1 initial + 3 rework' in grp and 'L2-RT ×1' in grp and 'TESTSET-WRONG ×1' in grp
    i = d['stage'].index(grp)
    assert d['stage'][i + 1].startswith('plan.md') and 'plan t5 ×3' in d['stage'][i + 1]
    assert any(t.startswith('Implement') for t in d['stage'])
    assert any(t.startswith('commit 4ac457a7 WP1-4 artifacts') and '+1412 −88' in t for t in d['commits'])
    assert any('uncommitted working-tree changes' in t and '+3 −1' in t for t in d['commits'])
    assert any('pin (code gate) eeeeeeee' in t for t in d['commits'])
    assert any('whole build (base..HEAD)' in t and '+1500 −90' in t and 'uncommitted)' not in t for t in d['commits'])
    assert d['byName'] == sorted(d['byName']) and len(d['byName']) == 3
    assert d['byVer'][-1] == 'plan.md' and d['byVerDesc'][0] == 'plan.md'  # plan.md has the most versions


@heavy
def test_badges_click_target(tmp_path, base):
    n0, n1 = _nodes(base)
    snap = _overlay(base, n0, n1)
    driver = r"""
const tx=(id)=>{const g=find(ids.flowwrap,n=>n.attrs&&n.attrs['data-id']===id)[0];
  return find(g,n=>n.tag==='text'&&/^[▤↻]/.test(n.textContent)).map(n=>n.textContent);};
const isAb=n=>n.attrs&&n.attrs['class']==='abadge';
const badges=find(ids.flowwrap,isAb);
const n0=%N0%, n1=%N1%;
const before={n0:tx(n0),n1:tx(n1),count:badges.length};
const g0=find(ids.flowwrap,n=>n.attrs&&n.attrs['data-id']===n0)[0];
const b0=find(g0,isAb);
tab('All files');
click(b0[0]);
const target=find(ids.art,n=>n.id==='art-stage-'+n0).length;
const tabOn=byCls(ids.art,'art-tab').filter(b=>hasCls(b,'on')).map(b=>b.textContent);
return {before,target,tabOn};
""".replace('%N0%', json.dumps(n0)).replace('%N1%', json.dumps(n1))
    d = _run(tmp_path, snap, driver)
    assert sorted(d['before']['n0']) == sorted(['▤5', '↻3'])
    assert d['before']['n1'] == ['▤1']  # rework 0: no pill
    assert d['before']['count'] == 3
    assert d['target'] == 1
    assert d['tabOn'] == ['By stage']


@heavy
def test_art_fold_kept_on_rerender(tmp_path, base):
    n0, n1 = _nodes(base)
    snap = _overlay(base, n0, n1)
    driver = r"""
const fold=ids['art-fold'];
const before={open:fold.open,rows:rows(ids.art).length};   // closed at load: the page never opens it by itself
const poll=timers.filter(t=>t.f&&t.f.name==='poll').pop().f;   // the page's next poll (render is private to the page IIFE)
const twice=async()=>{const first=ids.art.children[0];poll();await settle();poll();await settle();return ids.art.children[0]!==first;};
fold.open=true;
const rebuilt=await twice();
const open=fold.open,rowsOpen=rows(ids.art).length;
fold.open=false;
const rebuiltClosed=await twice();
return {before,open,same:ids['art-fold']===fold,rebuilt,rows:rowsOpen,closed:fold.open,rebuiltClosed};
"""
    d = _run(tmp_path, snap, driver, live=True, location={'origin': 'http://h:1'})
    assert not d['before']['open'] and d['before']['rows'] > 0
    assert d['open'] is True and d['same'] and d['rebuilt'] and d['rows'] == d['before']['rows']
    assert d['closed'] is False and d['rebuiltClosed']


@heavy
def test_badge_opens_fold(tmp_path, base):
    n0, n1 = _nodes(base)
    snap = _overlay(base, n0, n1)
    driver = r"""
const isAb=n=>n.attrs&&n.attrs['class']==='abadge';
const g0=find(ids.flowwrap,n=>n.attrs&&n.attrs['data-id']===%N0%)[0];
const b0=find(g0,isAb);
const fold=ids['art-fold'];
const before=fold.open;
click(b0[0]);
const afterFirst=fold.open;
fold.open=false;click(b0[0]);   // closed again by the user: the next badge click opens it again
const tgt=find(ids.art,n=>n.id==='art-stage-'+%N0%);
const tabOn=byCls(ids.art,'art-tab').filter(b=>hasCls(b,'on')).map(b=>b.textContent);
return {before,afterFirst,afterSecond:fold.open,target:tgt.length,hl:tgt.length===1&&hasCls(tgt[0],'hl'),tabOn};
""".replace('%N0%', json.dumps(n0))
    d = _run(tmp_path, snap, driver)
    assert d['before'] is False and d['afterFirst'] is True and d['afterSecond'] is True and d['target'] == 1
    assert d['hl'] and d['tabOn'] == ['By stage']


@heavy
def test_diff_modal_versions_json_sorted(tmp_path, base):
    n0, n1 = _nodes(base)
    snap = _overlay(base, n0, n1)
    f = {f['path']: f for f in snap['artifacts']['files']}
    plan, sj = f['plan.md'], f['scope/scope.json']
    files = {plan['versions'][0]['href']: 'a\nb\n', plan['versions'][1]['href']: 'a\nB\nc\n',
             plan['versions'][2]['href']: 'a\nB\nC\nd\n',
             sj['versions'][0]['href']: '{"b": 1, "a": 2, "z": {"y": 1, "x": 2}}',
             sj['versions'][1]['href']: '{"z": {"x": 2, "y": 1}, "a": 2, "b": 3}'}
    driver = r"""
const pre=loaded.slice();
const diffBtn=(path)=>find(rowOf(ids.art,path),n=>hasCls(n,'art-diff'))[0];
const modal=()=>ids['art-modal'];
const holder=()=>byCls(modal(),'art-dview')[0];
click(diffBtn('plan.md'));await settle();
const title1=byCls(modal(),'am-t')[0].textContent;
const fetched1=fetched.filter(u=>u.startsWith('files/'));
const html1=holder().htmls.join('');
const chipTitles=byCls(modal(),'art-chip').map(c=>c.title);
const chips=byCls(modal(),'art-chip');
click(chips[0]);await settle();   // r1 joins the selection, r2 drops: r1 -> r3
const title2=byCls(modal(),'am-t')[0].textContent;
click(byCls(modal(),'art-tab').find(b=>b.textContent==='split'));await settle();
const split=holder().htmls.join('').includes('d2h-file-side-diff');
click(byCls(modal(),'art-tab').find(b=>b.textContent==='close'));
const closed=modal().style.display;
click(diffBtn('scope/scope.json'));await settle();
const jhtml=holder().htmls.join('');
return {pre,title1,fetched1,html1ok:html1.includes('d2h-ins')&&html1.includes('d2h-del'),chipTitles,title2,split,closed,
  jok:jhtml.includes('d2h-ins')&&jhtml.includes('d2h-del'),patches,vendorLoads:loaded.filter(u=>u==='vendor/diff.min.js').length,
  vendor:loaded.filter(u=>u.startsWith('vendor/'))};
"""
    d = _run(tmp_path, snap, driver, live=True, files=files)
    assert d['pre'] == []  # nothing loads before the first modal open
    assert d['title1'] == 'plan.md r2 → r3'
    assert d['fetched1'] == [plan['versions'][1]['href'], plan['versions'][2]['href']]
    assert d['html1ok']
    assert len(d['chipTitles']) == 3 and 'plan t5' in d['chipTitles'][0] and '1 edit(s)' in d['chipTitles'][0]
    assert d['title2'] == 'plan.md r1 → r3'
    assert d['split'] and d['closed'] == 'none'
    assert d['vendorLoads'] == 1 and d['vendor'] == ['vendor/diff2html.min.css', 'vendor/diff.min.js',
                                                     'vendor/diff2html.min.js']
    # JSON is normalised with sorted keys before the diff: only the "b" value differs, no key moved
    # r2->r3, r1->r3, r1->r3 again (the split button re-renders the modal), scope.json r1->r2
    assert d['jok'] and len(d['patches']) == 4
    sj_old, sj_new, sj_patch = (d['patches'][3][k] for k in ('old', 'new', 'patch'))
    assert sj_old == json.dumps({'a': 2, 'b': 1, 'z': {'x': 2, 'y': 1}}, indent=2) + '\n'
    assert sj_new == json.dumps({'a': 2, 'b': 3, 'z': {'x': 2, 'y': 1}}, indent=2) + '\n'
    body = sj_patch.split('\n')
    assert [x for x in body if x.startswith('-') and not x.startswith('---')] == ['-  "b": 1,']
    assert [x for x in body if x.startswith('+') and not x.startswith('+++')] == ['+  "b": 3,']


@heavy
def test_off_mode_hides_diff(tmp_path, base):
    n0, n1 = _nodes(base)
    for with_href in (False, True):
        fs = []
        for p in ('plan.md', 'validation-testset.yaml'):
            f = _file(p, [1, 2], n0, href=with_href)
            f['href_latest'] = f'files/current/{p}'
            fs.append(f)
        snap = _overlay(base, n0, n1, history='off', files=fs)
        for c in snap['artifacts']['commits']:
            c['href_patch'] = 'files/commits/x.patch' if with_href else None
        driver = r"""
const names=['art-diff','art-chip','art-show'];
const found={};names.forEach(c=>{found[c]=byCls(ids.art,c).length;});
tab('Commits');names.forEach(c=>{found[c]+=byCls(ids.art,c).length;});
tab('All files');
const links=find(rowOf(ids.art,'plan.md'),n=>n.tag==='a'&&n.textContent!=='ext').map(a=>a.href);
return {found,links,legend:byCls(ids.art,'legend')[0].textContent};
"""
        d = _run(tmp_path, snap, driver, live=True, location={'origin': 'http://h:1'}, name=f'off{with_href}')
        assert d['found'] == {'art-diff': 0, 'art-chip': 0, 'art-show': 0}
        assert d['links'] == ['files/current/plan.md', 'files/current/plan.md']  # href_latest only (open + download)
        assert 'history off' in d['legend']


@heavy
def test_static_mode_no_download_links(tmp_path, base):
    n0, n1 = _nodes(base)
    snap = _overlay(base, n0, n1)
    for f in snap['artifacts']['files']:
        f['href_latest'] = 'files/current/' + f['path']
    plan = snap['artifacts']['files'][0]
    top = plan['versions'][-1]['href']
    files = {top: 'embedded plan text\n'}
    driver = r"""
const all=()=>find(ids.art,n=>true);
const scan=()=>({dl:all().filter(n=>n.attrs&&n.attrs.download!==undefined).length,
  cur:all().filter(n=>n.href&&String(n.href).includes('files/current/')).length,
  ext:all().filter(n=>n.tag==='a'&&n.textContent==='ext').length,
  origin:byCls(ids.art,'legend')[0].textContent.includes('LIVE'),
  patch:all().filter(n=>n.tag==='a'&&n.textContent==='.patch').length});
const res={};
tab('By stage');res.stage=scan();tab('Commits');res.commits=scan();tab('All files');res.files=scan();
const open1=find(rowOf(ids.art,'plan.md'),n=>n.tag==='button'&&n.textContent==='open')[0];
click(open1);await settle();
res.views=byCls(ids['art-modal'],'art-view').map(b=>b.textContent);   // plan.md opens in the rendered view (stub DOM: the fallback note), raw is one click away
click(byCls(ids['art-modal'],'art-view').find(b=>b.textContent==='raw'));await settle();
res.shown=byCls(ids['art-modal'],'am-b')[0].textContent;
const open2=find(rowOf(ids.art,'validation-testset.yaml'),n=>n.tag==='button'&&n.textContent==='open')[0];
click(open2);await settle();
res.missing=byCls(ids['art-modal'],'am-b')[0].textContent;
const open3=find(rowOf(ids.art,'scope/scope.json'),n=>n.tag==='button'&&n.textContent==='open')[0];
click(open3);await settle();
res.nocb=byCls(ids['art-modal'],'am-b')[0].textContent;
res.scripts=loaded.filter(u=>u.endsWith('.js')&&!u.startsWith('vendor/'));
return res;
"""
    sj_top = plan_href(snap, 'scope/scope.json')  # its wrapper script loads but never calls window.__monFile
    d = _run(tmp_path, snap, driver, files=files, noCallback=sj_top, location={'origin': 'http://h:1'})
    for k in ('stage', 'commits', 'files'):
        assert d[k]['dl'] == 0 and d[k]['cur'] == 0 and d[k]['patch'] == 0 and not d[k]['origin'], (k, d[k])
    assert d['stage']['ext'] == 1 and d['commits']['ext'] == 1  # href_ext of plan.md / the build diff
    assert d['views'] == ['rendered', 'raw']
    assert 'embedded plan text' in d['shown']
    assert 'not embedded' in d['missing'] and 'not embedded' in d['nocb']
    assert d['scripts'] == [top + '.js', plan_href(snap, 'validation-testset.yaml') + '.js', sj_top + '.js']


def plan_href(snap, path):
    return next(f for f in snap['artifacts']['files'] if f['path'] == path)['versions'][-1]['href']


@heavy
def test_large_binary_download_only(tmp_path, base):
    n0, n1 = _nodes(base)
    big = _file('big.log', [1, 2], n0, size=3 * 1024 * 1024)
    blob = _file('blob.bin', [1, 2], n0, binary=True)
    snap = _overlay(base, n0, n1, files=[big, blob])
    driver = r"""
const out={};
for(const p of ['big.log','blob.bin']){const r=rowOf(ids.art,p);
  out[p]={diff:find(r,n=>hasCls(n,'art-diff')).length,chips:find(r,n=>hasCls(n,'art-chip')).length,
   links:find(r,n=>n.tag==='a').map(a=>({t:a.textContent,h:a.href,dl:a.attrs.download!==undefined})),
   buttons:find(r,n=>n.tag==='button').length};}
return out;
"""
    for live in (True, False):
        d = _run(tmp_path, snap, driver, live=live, location={'origin': 'http://h:1'}, name=f'lb{live}')
        for p, n in (('big.log', big), ('blob.bin', blob)):
            r = d[p]
            assert r['diff'] == 0 and r['chips'] == 0 and r['buttons'] == 0, (live, p, r)
            plain = [x for x in r['links'] if not x['dl']]
            assert plain and plain[0]['t'] == 'open' and plain[0]['h'] == n['versions'][-1]['href'], (live, p, r)
            if not live:
                assert not any(x['dl'] for x in r['links'])
