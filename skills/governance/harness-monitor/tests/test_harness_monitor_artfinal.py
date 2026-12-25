# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V07: the final page under a strict CSP (task 10-28-harness-monitor-artifacts, WP4; plan.md A6, DA-17, RT-3, RT-20).

render_static copies static/vendor next to --out and, with --files-dir, writes `<file>.js` text wrappers (a strict CSP
has no connect-src, so the final page cannot fetch). The light tests call render_static in process; the node and Chrome
tests carry `@pytest.mark.heavy`. Node is required (no skips); the Chrome test skips when Chrome or the profile seed is
missing, and V07's evidence (PASSED) then fails.
"""
import functools
import http.server
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / 'scripts'
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(HERE))
import artifacts  # noqa: E402
import harness_sim as hs  # noqa: E402
import render_static  # noqa: E402
import server  # noqa: E402

heavy = pytest.mark.heavy
NOW = 1_700_000_000
EXT_LINKS = lambda kind, task, rel: 'https://ci.example/x/61/' + kind
CSP = ("sandbox allow-scripts; default-src 'none'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
       "script-src 'self' 'unsafe-inline'")
MARKER = 'CSP-MARKER-7f3a'
R2_TEXT = f'plan v2 {MARKER}\nunicode: \u00e9 \u65e5\u672c \u2028 "q" </script> \\n\n'


def _vendor_names():
    """VENDOR.md plus every file named on a `sha256 <hex> <file>` line of it (the vendor dir's own manifest)."""
    text = (render_static.VENDOR / 'VENDOR.md').read_text(encoding='utf-8')
    return {'VENDOR.md'} | set(re.findall(r'^sha256 [0-9a-f]{64} (\S+)$', text, re.M))


VENDOR_NAMES = _vendor_names()
NEW_VENDOR = ('marked.umd.js', 'purify.min.js', 'json-formatter.umd.js')
# the md payload (wp/WP1.md): heading, list, GFM table, fenced code, then three hostile lines that must render inert
MD_TEXT = '\n'.join([
    '# WP1 heading', '', '- item one', '- item two', '',
    '| a | b |', '|---|---|', '| 1 | 2 |', '',
    '```', 'code_block = 1', '```', '',
    "<script>window.__pwn='ms'</script>",
    "<img src=x onerror=window.__pwn='mi'>",
    "[x](javascript:window.__pwn='ml')", ''])
# the json payload (scope/scope.json): the top-level key and two string values are hostile text, all within open depth 2
JK = "<img src=x onerror=window.__pwn='jk'>"
JV = "<img src=x onerror=window.__pwn='jv'>"
JU = "javascript:window.__pwn='ju'"
JSON_TEXT = json.dumps({JK: 1, 'name': 'scope', 'count': 3, 'html': JV, 'link': JU,
                        'nested': {'a': [1, 2], 'ratio': 2.5, 'deep': {'k': 'v'}}, 'list': ['x', 'y']}, indent=2) + '\n'


def _put(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data.encode('utf-8') if isinstance(data, str) else data)


def _src(task, rel_owner, **kw):
    files = [dict(rel=r, abs=task / r, versioned=v, owner=o) for r, v, o in rel_owner if (task / r).is_file()]
    src = dict(task_dir=task, task=task.name, files=files, repo=None, gitdir=None, head=None, base_sha=None, pin=None,
               tool_t=0.0, main_tx=None)
    src.update(kw)
    return src


def _git(repo, *a):
    r = subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', '-c', 'commit.gpgsign=false',
                        '-c', 'core.autocrlf=false', *a], cwd=str(repo), capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def _commit(repo, msg):
    _git(repo, 'add', '-A')
    _git(repo, 'commit', '-m', msg)
    return _git(repo, 'rev-parse', 'HEAD')


def _build_store(tmp, extras=False, with_git=False):
    """A real files/ store from server.write_artifact_history on a tmp task dir: plan.md r1 -> r2, wp/WP1.md (md payload),
    scope/scope.json (json payload), a non-versioned validation-status.json; `extras` adds a 3 MB text file and a binary file (stored, but never wrapped);
    `with_git` adds a real repo (2 commits, a pin, an uncommitted change) so commit / worktree / pin / build rows exist.
    Returns (out dir, src, index)."""
    task = tmp / 'task'
    layout = [('plan.md', True, 'plan'), ('wp/WP1.md', True, 'plan'), ('scope/scope.json', True, 'plan'),
              ('validation-status.json', False, 'smoke')]
    _put(task / 'plan.md', 'plan v1\n')
    _put(task / 'wp' / 'WP1.md', MD_TEXT)
    _put(task / 'scope' / 'scope.json', JSON_TEXT)
    _put(task / 'validation-status.json', '{"head_commit": "abc"}\n')
    if extras:
        _put(task / 'big.txt', 'x' * (3 * 1024 * 1024))
        _put(task / 'blob.bin', b'\x00\x01binary\x02' * 64)
        layout += [('big.txt', True, 'plan'), ('blob.bin', True, 'plan')]
    kw = {}
    if with_git:
        repo = tmp / 'repo'
        repo.mkdir()
        _git(repo, 'init')
        _put(repo / 'a.txt', 'base\n')
        base = _commit(repo, 'base')
        _put(repo / 'a.txt', 'c1\n')
        _commit(repo, 'c1')
        _put(repo / 'a.txt', 'c2\n')
        head = _commit(repo, 'c2')
        _put(repo / 'a.txt', 'dirty\n')  # uncommitted: the worktree row
        kw = dict(repo=repo, gitdir=repo / '.git', head=head, base_sha=base, pin=head)
    src = _src(task, layout, **kw)
    out, memo = tmp / 'out', {}
    server.write_artifact_history(out, src, memo, now=NOW, git=with_git)
    _put(task / 'plan.md', R2_TEXT)  # a changed size: new version r2
    idx = server.write_artifact_history(out, src, memo, now=NOW + 60, git=with_git)
    return out, src, idx


def _snapshot_file(tmp, snap):
    sp = tmp / 'snap.json'
    sp.write_text(json.dumps(snap, ensure_ascii=False), encoding='utf-8')
    return sp


def _render(tmp, snap, out, *extra):
    """Copy out/files to final/files and render the final page next to it (the external stop step)."""
    final = tmp / 'final'
    if (out / 'files').is_dir():
        shutil.copytree(out / 'files', final / 'files')
    rc = render_static.main(['--snapshot', str(_snapshot_file(tmp, snap)), '--out', str(final / 'index.html'), *extra])
    assert rc == 0
    return final


def _unwrap(path):
    """(key, text) of a `window.__monFile&&window.__monFile(<json key>,<json text>);` wrapper."""
    s = path.read_text(encoding='utf-8')
    assert s.isascii(), 'wrapper must be ASCII (json ensure_ascii)'
    pre = 'window.__monFile&&window.__monFile('
    assert s.startswith(pre) and s.endswith(');'), s[:80]
    dec = json.JSONDecoder()
    key, i = dec.raw_decode(s, len(pre))
    assert s[i] == ','
    text, j = dec.raw_decode(s, i + 1)
    assert j == len(s) - 2
    return key, text


# ---- light ----

def test_vendor_copied_next_to_out(tmp_path):
    final = _render(tmp_path, {'problems': []}, tmp_path / 'noout')
    src = render_static.VENDOR
    assert {p.name for p in src.iterdir() if p.is_file()} == VENDOR_NAMES
    got = {p.name for p in (final / 'vendor').iterdir()}
    assert got == VENDOR_NAMES
    assert set(NEW_VENDOR) <= VENDOR_NAMES
    for name in VENDOR_NAMES:
        assert (final / 'vendor' / name).read_bytes() == (src / name).read_bytes(), name


def test_files_dir_wrappers_only_small_text(tmp_path):
    out, _src_, idx = _build_store(tmp_path, extras=True)
    final = _render(tmp_path, {'problems': []}, out, '--files-dir', str(tmp_path / 'final' / 'files'))
    fdir = final / 'files'
    wrapped = 0
    for f in sorted(p for p in fdir.rglob('*') if p.is_file() and p.suffix != '.js' or p.name == 'index.json'):
        rel = f.relative_to(fdir).as_posix()
        w = f.with_name(f.name + '.js')
        big = f.stat().st_size > render_static.WRAP_MAX
        binary = b'\x00' in f.read_bytes()[:8192]
        if rel == 'index.json' or big or binary:
            assert not w.exists(), rel
            continue
        assert w.is_file(), rel
        key, text = _unwrap(w)
        assert key == 'files/' + rel  # DA-17: unquoted posix path, byte-equal to the snapshot href
        assert text == f.read_bytes().decode('utf-8'), rel
        wrapped += 1
    # the store really holds each kind the rule distinguishes
    assert (fdir / 'task' / 'big.txt' / 'r1').stat().st_size == 3 * 1024 * 1024
    assert not (fdir / 'task' / 'big.txt' / 'r1.js').exists()
    assert (fdir / 'task' / 'blob.bin' / 'r1').is_file() and not (fdir / 'task' / 'blob.bin' / 'r1.js').exists()
    assert not (fdir / 'index.json.js').exists()
    assert _unwrap(fdir / 'task' / 'plan.md' / 'r2.js') == ('files/task/plan.md/r2', R2_TEXT)
    assert wrapped == len([v for e in idx['files'].values() for v in e['versions']
                           if v.get('stored') and v['size'] <= render_static.WRAP_MAX and 'blob.bin' not in v['stored']])
    # a second run neither wraps the wrappers nor changes them
    before = sorted(p.name for p in fdir.rglob('*.js'))
    render_static.main(['--snapshot', str(tmp_path / 'snap.json'), '--out', str(final / 'index.html'),
                        '--files-dir', str(fdir)])
    assert sorted(p.name for p in fdir.rglob('*.js')) == before


def test_files_dir_optional_and_missing_is_silent(tmp_path):
    sp = _snapshot_file(tmp_path, {'problems': []})
    base = ['--snapshot', str(sp), '--out']
    assert render_static.main([*base, str(tmp_path / 'a' / 'index.html')]) == 0
    assert not (tmp_path / 'a' / 'files').exists()
    assert render_static.main([*base, str(tmp_path / 'b' / 'index.html'), '--files-dir', str(tmp_path / 'nope')]) == 0
    assert not (tmp_path / 'nope').exists()
    assert (tmp_path / 'b' / 'vendor' / 'diff.min.js').is_file()
    page = (tmp_path / 'b' / 'index.html').read_text(encoding='utf-8')
    assert page == render_static.render_snapshot(sp)  # D21: the page is the same code, no href rewrite


def test_reference_documents_artifacts():
    mods = sorted((HERE.parent / 'modules').glob('*.md'))
    text = '\n\n'.join(p.read_text(encoding='utf-8') for p in [HERE.parent / 'reference.md', *mods])
    for name in ('--artifact-history', '--artifact-history-max-mb', 'files/index.json', 'monitor-out/files/**',
                 'href_ext', 'stages', 'rework', '--files-dir', 'art-fold', *NEW_VENDOR):
        assert name in text, name


def test_design_doc_documents_views():
    doc = HERE.parent.parent.parent.parent / 'docs' / 'harness' / 'harness-monitor-artifacts.md'
    text = doc.read_text(encoding='utf-8')
    for name in ('art-fold', 'marked 18.1.2', 'dompurify 3.4.17', 'json-formatter-js 2.5.23', 'DOMPurify.isSupported',
                 'securitypolicyviolation'):
        assert name in text, name


# ---- heavy: node page model, rendered final dir, headless Chrome ----

_STUB = r"""
const fs=require('fs'),vm=require('vm'),path=require('path');
const cfg=JSON.parse(fs.readFileSync(process.argv[1],'utf8'));
const html=fs.readFileSync(path.join(cfg.final,'index.html'),'utf8');
const snap=html.match(/<script id="snapshot" type="application\/json">([\s\S]*?)<\/script>/)[1];
const js=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].pop()[1];
class N{constructor(t){this.tag=t;this.children=[];this.attrs={};this.style={};this._t='';this.htmls=[];this.className='';}
 appendChild(c){this.children.push(c);return c;} removeChild(c){this.children=this.children.filter(x=>x!==c);}
 querySelectorAll(){return [];} addEventListener(){}
 insertAdjacentHTML(pos,h){this.htmls.push(h);}
 get firstChild(){return this.children[0]||null;} get lastChild(){return this.children[this.children.length-1]||null;}
 setAttribute(k,v){this.attrs[k]=String(v);} getAttribute(k){return this.attrs[k];}
 set textContent(v){this._t=String(v);this.children=[];this.htmls=[];}
 get textContent(){return this._t+this.children.map(c=>c.textContent).join('');}}
const ids={};['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg','scope','art','art-modal'].forEach(i=>ids[i]=new N('div'));
ids.snapshot={textContent:snap};
const fetched=[],loaded=[];
let mode='ok';
const ctx={fetch:(u)=>{fetched.push(String(u));return new Promise(()=>{});},   // a strict CSP has no connect-src: a fetch would never work
 setInterval:()=>0,setTimeout:()=>0,clearTimeout:()=>0,Date,JSON,Math,Number,String,isNaN,Object,Array};
ctx.window=ctx;
const head=new N('head');
head.appendChild=function(c){this.children.push(c);
  if(c.tag==='script'&&c.src){loaded.push(c.src);setImmediate(()=>{
    const f=path.join(cfg.final,c.src);
    if(!c.src.startsWith('vendor/')){
      if(mode==='error'){c.onerror&&c.onerror();return;}
      if(mode==='nocb'){c.onload&&c.onload();return;}     // the script ran but never called window.__monFile
    }
    if(!fs.existsSync(f)){c.onerror&&c.onerror();return;}
    vm.runInContext(fs.readFileSync(f,'utf8'),ctx);        // the REAL wrapper / vendor file, evaluated in the page context
    c.onload&&c.onload();
  });}
  return c;};
ctx.document={createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),createTextNode:t=>{const n=new N('#');n._t=t;return n;},
 getElementById:i=>ids[i],head:head};
vm.createContext(ctx);
vm.runInContext(js,ctx);
const walk=(n,f)=>{f(n);n.children.forEach(c=>walk(c,f));};
const find=(root,p)=>{const r=[];walk(root,n=>{if(p(n))r.push(n);});return r;};
const settle=async()=>{for(let i=0;i<40;i++)await new Promise(r=>setImmediate(r));};
const click=(n)=>{if(!n||!n.onclick)throw new Error('no onclick on '+(n&&n.tag));n.onclick({target:n});};
(async()=>{
 await settle();
 click(find(ids.art,n=>n.className.includes('art-tab')&&n.textContent==='All files')[0]);
 const open=async(m,file,rev)=>{
   mode=m;
   const row=find(ids.art,n=>n.tag==='tr'&&n.textContent.includes(file))[0];
   if(!row)throw new Error('no row '+file);
   click(find(row,n=>n.className.includes('art-chip')&&n.textContent==='r'+rev)[0]);
   await settle();
   let views=null,modal0=null;
   if(m==='ok'){   // the md file's head view buttons and the modal as first drawn, then the raw toggle
     const vb=find(ids['art-modal'],n=>n.className.includes('art-view'));
     views=vb.map(n=>n.textContent);modal0=ids['art-modal'].textContent;
     click(vb.filter(n=>n.textContent==='raw')[0]);
     await settle();
   }
   const pre=find(ids['art-modal'],n=>n.tag==='pre')[0];
   return {mode:m,file,rev,views,modal0,pre:pre?pre.textContent:null,modal:ids['art-modal'].textContent};
 };
 const results=[await open('ok','plan.md',2),await open('error','plan.md',1),await open('nocb','WP1.md',1)];
 console.log(JSON.stringify({results,fetched,loaded}));
})().catch(e=>{console.error(e&&e.stack||e);process.exit(1);});
"""


def _base_snapshot(tmp):
    root = tmp / 'fx'
    hs.mf.build(root, 'debugging', time.time())
    out = root / 'out'
    subprocess.run([sys.executable, str(SCRIPTS / 'server.py'), '--home', str(root / 'home'), '--laiath',
                    str(root / 'laiath'), '--artifacts', str(root / 'artifacts'), '--out', str(out), '--once',
                    '--path-map', f'/work/laiath={root / "laiath"},/work/home={root / "home"}'],
                   check=True, timeout=120)
    return json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def final_dir(tmp_path_factory):
    """(final dir, rendered snapshot): the real store (git rows when git exists) copied to final/files, rendered."""
    tmp = tmp_path_factory.mktemp('artfinal')
    snap = _base_snapshot(tmp)
    out, src, idx = _build_store(tmp, with_git=bool(shutil.which('git')))
    snap['artifacts'] = artifacts.section(src, idx, [], [], [], {}, {}, {}, {}, EXT_LINKS)
    final = _render(tmp, snap, out, '--files-dir', str(tmp / 'final' / 'files'))
    return final, snap


def _embedded(final):
    html = (final / 'index.html').read_text(encoding='utf-8')
    raw = re.search(r'<script id="snapshot" type="application/json">([\s\S]*?)</script>', html).group(1)
    return json.loads(raw.replace('<\\/', '</'))


def _art_hrefs(art):
    out = []
    for f in art['files']:
        out += [v['href'] for v in f['versions'] if v.get('href')]
        out.append(f['href_latest'])
    out += [c['href_patch'] for c in art['commits'] if c.get('href_patch')]
    for k in ('worktree', 'pin'):
        if art.get(k) and art[k].get('href'):
            out.append(art[k]['href'])
    if art.get('build_diff') and art['build_diff'].get('href'):
        out.append(art['build_diff']['href'])
    return out


@heavy
def test_final_links_relative_resolve(final_dir):
    final, _snap = final_dir
    art = _embedded(final)['artifacts']
    assert art['present'] is True
    hrefs = _art_hrefs(art)
    kinds = {h for h in hrefs if h.startswith('files/task/')}
    assert kinds, 'no stored file hrefs in the rendered page'
    if shutil.which('git'):
        assert art['commits'] and art['worktree'] and art['pin'] and art.get('build_diff')
        assert any(h.startswith('files/commits/') for h in hrefs) and 'files/worktree.diff' in hrefs
        assert any(h.startswith('files/pin/') for h in hrefs) and 'files/build.diff' in hrefs
    for h in hrefs:
        if h.startswith('files/current/'):
            continue
        assert h.startswith('files/') and '://' not in h and not h.startswith('/'), h
        assert (final / h).is_file(), h
        assert (final / (h + '.js')).is_file(), h


@heavy
def test_final_static_loader_uses_wrappers(final_dir, tmp_path):
    final, _snap = final_dir
    art = _embedded(final)['artifacts']
    plan = next(f for f in art['files'] if f['path'] == 'plan.md')
    r2 = next(v for v in plan['versions'] if v['rev'] == 2)['href']
    plan1 = next(v for v in plan['versions'] if v['rev'] == 1)['href']
    wp = next(f for f in art['files'] if f['path'] == 'wp/WP1.md')['versions'][0]['href']
    assert r2 == 'files/task/plan.md/r2'  # DA-17: the page key is byte-equal to the wrapper key
    cfg = tmp_path / 'cfg.json'
    cfg.write_text(json.dumps({'final': str(final)}), encoding='utf-8')
    node = shutil.which('node')
    assert node, 'node not on PATH'
    r = subprocess.run([node, '-e', _STUB, str(cfg)], capture_output=True, text=True, encoding='utf-8', timeout=90)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d['fetched'] == []  # no fetch in staticMode
    assert [u for u in d['loaded'] if not u.startswith('vendor/')] == [r2 + '.js', plan1 + '.js', wp + '.js']
    ok, err, nocb = d['results']
    # plan.md is markdown: head buttons rendered/raw; the real purify.min.js in this DOM-less vm is unsupported, so the
    # first draw is the fallback note (RT-A4), not the rendered view
    assert ok['views'] == ['rendered', 'raw'], ok['views']
    assert 'markdown view not available' in ok['modal0'], ok['modal0']
    # after the raw toggle: the text of the real final/files/...r2.js (evaluated in the page's vm context)
    assert ok['pre'] == R2_TEXT == (final / r2).read_text(encoding='utf-8') and 'could not load' not in ok['modal']
    # RT-3: a script onerror, and an onload without the __monFile callback, each reject (the modal says "not embedded")
    for bad in (err, nocb):
        assert bad['pre'] is None and 'could not load' in bad['modal'] and 'not embedded' in bad['modal'], bad


def _csp_server(final):
    class H(http.server.SimpleHTTPRequestHandler):
        def end_headers(self):
            self.send_header('Content-Security-Policy', CSP)
            super().end_headers()

        def guess_type(self, path):
            p = str(path)
            for ext, ct in (('.js', 'application/javascript'), ('.css', 'text/css'), ('.html', 'text/html; charset=utf-8')):
                if p.endswith(ext):
                    return ct
            return 'text/plain; charset=utf-8'

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(H, directory=str(final)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def _seed_ok():
    try:
        pm = json.loads(hs.CHROME_SEED.read_text(encoding='utf-8')).get('password_manager')
        return isinstance(pm, dict) and 'os_password_blank' in pm
    except (OSError, ValueError, AttributeError):
        return False


# The probe runs inside the final page served under the exact CSP (tokens @..@ are json literals filled in by
# the test). It drives the page's own chips: plan.md r2 rendered then raw, the md payload, the json payload, and marks
# every observation as a `div.mk` that --dump-dom prints. EVAL ran/blocked is the positive control for the CSP header.
_PROBE = r"""
(function(){
var MK=@MK@,JT=@JT@,JK=@JK@,JV=@JV@,JU=@JU@;
var o=document.createElement('div');o.id='mk';document.body.appendChild(o);
function mark(s){var d=document.createElement('div');d.className='mk';d.textContent=s;o.appendChild(d);}
function q(s,r){return (r||document).querySelector(s);}
function qa(s,r){return [].slice.call((r||document).querySelectorAll(s));}
function modal(){return document.getElementById('art-modal');}
function wait(ok,cb){var n=0;(function w(){if(ok()||++n>200)cb();else setTimeout(w,50);})();}
function byText(l,t){return l.filter(function(b){return b.textContent===t;})[0];}
function chip(file,rev){var row=qa('#art tr').filter(function(r){return r.textContent.indexOf(file)>=0;})[0];
  return row&&byText(qa('button.art-chip',row),'r'+rev);}
function want(l){var b=byText(qa('.art-view',modal()),l);if(b&&(' '+b.className+' ').indexOf(' on ')<0)b.click();}
function bad(){return /could not load|not available|invalid JSON/.test(modal().textContent);}
function rows(j){return qa('.json-formatter-row',j).filter(function(r){return r.getClientRects().length>0;}).length;}
function stable(j,cb){var last=-1,same=0,n=0;(function w(){var c=rows(j);same=(c===last)?same+1:0;last=c;
  if(same>=3||++n>100)cb(c);else setTimeout(w,100);})();}
function fin(){wait(function(){return typeof Diff2Html!=='undefined'&&typeof Diff!=='undefined';},function(){
  mark('VENDOR '+typeof Diff2Html+' '+typeof Diff);
  setTimeout(function(){setTimeout(function(){
    mark('PWN '+(window.__pwn||'none'));mark('CSPCTRL '+window.__cc);mark('CSPV '+window.__cv);},0);},0);});}
function jsonsafe(j){
  var imgs=qa('img',j).length,jsa=qa('a[href]',j).filter(function(a){return a.protocol==='javascript:';}).length;
  qa('a[href]',j).forEach(function(a){a.click();});
  var t=j.textContent;
  mark('JSONSAFE '+(imgs===0&&jsa===0&&t.indexOf(JK)>=0&&t.indexOf(JV)>=0&&t.indexOf(JU)>=0));
  var raw=byText(qa('.art-view',modal()),'raw');if(raw)raw.click();
  wait(function(){return q('#art-modal pre');},function(){
    var p=q('#art-modal pre');mark('JSONRAW '+(!!p&&p.textContent===JT)+' '+(p?p.textContent.length:0));fin();});}
function step3(){
  var c=chip('scope.json',1);if(!c){mark('NOCHIP json');return fin();}
  c.click();
  wait(function(){want('tree');return q('#art-modal .art-json')||bad();},function(){
    var j=q('#art-modal .art-json')||document.createElement('div'),tg=q('.json-formatter-toggler',j);
    mark('JSON rows '+qa('.json-formatter-row',j).length+' key '+qa('.json-formatter-key',j).length+' string '+
      qa('.json-formatter-string',j).length+' number '+qa('.json-formatter-number',j).length+' toggle '+
      !!(tg&&typeof tg.click==='function'));
    var a=qa('.json-formatter-toggler-link',j)[0],r0=rows(j);
    if(!a){mark('JTOG '+r0+' 0 0');return jsonsafe(j);}
    a.click();stable(j,function(r1){a.click();stable(j,function(r2){mark('JTOG '+r0+' '+r1+' '+r2);jsonsafe(j);});});
  });}
function step2(){
  var c=chip('WP1.md',1);if(!c){mark('NOCHIP md');return step3();}
  c.click();
  wait(function(){want('rendered');return q('#art-modal .art-md')||bad();},function(){
    var m=q('#art-modal .art-md')||document.createElement('div');
    mark('MDEL h1 '+qa('h1',m).length+' li '+qa('li',m).length+' table '+qa('table',m).length+' code '+qa('code',m).length);
    mark('IMG '+qa('#art-modal img').filter(function(i){return i.hasAttribute('onerror');}).length);
    mark('JSHREF '+qa('#art-modal a[href]').filter(function(a){return /^\s*javascript:/i.test(a.getAttribute('href'));}).length);
    mark('SCRIPT '+qa('#art-modal script').length);
    qa('#art-modal a[href]').forEach(function(a){a.click();});
    step3();});}
try{eval('1');mark('EVAL ran');}catch(e){mark('EVAL blocked');}
mark('FOLD '+document.getElementById('art-fold').open);
var all=byText(qa('.art-tab'),'All files');if(all)all.click();
var c=chip('plan.md',2);if(!c){mark('NOCHIP');return fin();}
c.click();
wait(function(){return q('#art-modal .art-md')||bad();},function(){
  var md=q('#art-modal .art-md');
  mark('MD '+!!(md&&md.textContent.indexOf(MK)>=0));
  var raw=byText(qa('.art-view',modal()),'raw');if(raw)raw.click();
  wait(function(){return q('#art-modal pre');},function(){
    var pre=q('#art-modal pre');
    mark('TEXT '+(pre?(pre.textContent.indexOf(MK)>=0)+' '+pre.textContent.length:'false 0'));
    step2();});});
})();
"""
# first script of <head>: counts securitypolicyviolation events (eval = the control, everything else = a violation)
_CSP_LISTENER = ("<script>window.__cc=0;window.__cv=0;document.addEventListener('securitypolicyviolation',"
                 "function(e){if(e.blockedURI==='eval')window.__cc++;else window.__cv++;});</script>")


def _mk(dom, name):
    m = re.search(r'<div class="mk">' + name + r' ([^<]*)</div>', dom)
    assert m, f'no {name} marker in the dumped DOM: ' + dom[-900:]
    return m.group(1)


@heavy
def test_final_page_under_csp_chrome(final_dir):
    if not hs.CHROME.exists():
        pytest.skip(f'Chrome not found at {hs.CHROME}')
    if not _seed_ok():
        pytest.skip(f'no Chrome profile seed at {hs.CHROME_SEED}: never launch Chrome on an empty profile')
    final, _snap = final_dir
    page = (final / 'index.html').read_text(encoding='utf-8')
    probe = _PROBE
    for tok, val in (('@MK@', MARKER), ('@JT@', JSON_TEXT), ('@JK@', JK), ('@JV@', JV), ('@JU@', JU)):
        probe = probe.replace(tok, json.dumps(val).replace('</', '<\\/'))
    assert '<head>' in page and '</body>' in page
    page = page.replace('<head>', '<head>' + _CSP_LISTENER, 1).replace('</body>', '<script>' + probe + '</script></body>', 1)
    (final / 'csp_probe.html').write_text(page, encoding='utf-8')
    srv = _csp_server(final)
    dom = ''
    try:
        url = f'http://127.0.0.1:{srv.server_address[1]}/csp_probe.html'
        for attempt in range(2):  # bounded: one retry with a fresh seeded profile
            prof = str(final.parent / f'prof_{attempt}')
            hs._seed_chrome_profile(prof)
            # --do-not-de-elevate: from an elevated shell Chrome relaunches itself de-elevated and detached, so this
            # process exits at once with an empty stdout and --dump-dom is lost.
            proc = subprocess.Popen([str(hs.CHROME), '--headless=new', '--disable-gpu', '--no-sandbox', '--do-not-de-elevate',
                                     f'--user-data-dir={prof}', '--virtual-time-budget=8000', '--dump-dom', url],
                                    stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            try:
                so, _ = proc.communicate(timeout=90)
                dom = so.decode('utf-8', 'replace')
            except subprocess.TimeoutExpired:  # kill only this headless Chrome tree
                subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)], capture_output=True)
                proc.communicate()
            finally:
                hs._save_chrome_seed(prof)
                shutil.rmtree(prof, ignore_errors=True)
            if 'class="mk"' in dom:
                break
    finally:
        srv.shutdown()
    assert _mk(dom, 'EVAL') == 'blocked'  # positive control: the CSP header is really applied (no 'unsafe-eval')
    assert _mk(dom, 'FOLD') == 'false'  # the Artifacts section starts collapsed
    assert _mk(dom, 'MD') == 'true'  # plan.md r2 rendered in .art-md, marker inside
    assert _mk(dom, 'TEXT') == f'true {len(R2_TEXT)}'  # after the raw button: the stored text, unchanged
    el = dict(zip(*[iter(_mk(dom, 'MDEL').split())] * 2))
    assert {k: int(v) >= 1 for k, v in el.items()} == dict(h1=True, li=True, table=True, code=True), el
    js = _mk(dom, 'JSON').split()
    jv = dict(zip(js[0::2], js[1::2]))
    assert int(jv['rows']) >= 4 and all(int(jv[k]) >= 1 for k in ('key', 'string', 'number')) and jv['toggle'] == 'true', jv
    r0, r1, r2 = (int(x) for x in _mk(dom, 'JTOG').split())
    assert r1 < r0 and r2 == r0, (r0, r1, r2)  # the root toggler closes and reopens the tree
    assert _mk(dom, 'JSONSAFE') == 'true'  # hostile key / values stay literal text
    assert _mk(dom, 'JSONRAW') == f'true {len(JSON_TEXT)}'  # raw button: the payload text itself
    assert _mk(dom, 'PWN') == 'none'  # nothing from either payload ran
    assert (_mk(dom, 'IMG'), _mk(dom, 'JSHREF'), _mk(dom, 'SCRIPT')) == ('0', '0', '0')
    # DA-11: both counters were written two timeout turns after the last view; eval was blocked exactly once (the
    # control), no other violation, so no lib used eval and the CSP header was not relaxed
    assert _mk(dom, 'CSPCTRL') == '1' and _mk(dom, 'CSPV') == '0'
    v = re.search(r'<div class="mk">VENDOR (\w+) (\w+)</div>', dom)
    assert v, 'no VENDOR marker in the dumped DOM: ' + dom[-600:]
    assert v.group(1) != 'undefined' and v.group(2) != 'undefined', v.group(0)
