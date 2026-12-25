# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V08 page half: static final page header/legend, live mode via stub fetch, cached in-run page reaches the final page.

Node is required (no skips): V08's cmd fails when node is absent.
"""
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import render_static  # noqa: E402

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
const ids={};['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg','scope'].forEach(i=>ids[i]=new N('div'));
ids.snapshot={textContent:snap};
const feed=process.argv[2]==='live'?fs.readFileSync(process.argv[3],'utf8'):null;
const stubFetch=()=>Promise.resolve({json:()=>Promise.resolve(JSON.parse(feed))});
vm.runInNewContext(js,{document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
 createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:{},
 fetch:feed?stubFetch:()=>new Promise(()=>{}),setInterval:()=>0,setTimeout:()=>0,clearTimeout:()=>0,
 Date,JSON,Math,Number,String,isNaN,Object,Array});
setImmediate(()=>{
 const legend=[];const w=n=>{if(n.className==='legend')legend.push(n.textContent);n.children.forEach(w);};w(ids.dg);
 console.log(JSON.stringify({hdr:ids.hdr.textContent,legend:legend[0]||''}));});
"""


def _snapshot(tmp_path):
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
    snap = json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))
    snap['mode'] = 'live'
    snap['refresh_s'] = 60
    snap['debug_graph'] = dict(snap.get('debug_graph') or {}, present=True, graphs=[
        {'path': 'g/debug-graph.json', 'bug': 'b', 'nodes': [], 'live': True, 'live_by': 'debug',
         'problem': None, 'now': None}])
    return snap


def _node(page, *args):
    node = shutil.which('node')
    assert node, 'node not on PATH'
    r = subprocess.run([node, '-e', _STUB, str(page), *args], capture_output=True, text=True,
                       encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_final_page_header_static(tmp_path):
    snap = _snapshot(tmp_path)
    sp = tmp_path / 's.json'
    sp.write_text(json.dumps(snap), encoding='utf-8')
    static = tmp_path / 'static.html'
    static.write_text(render_static.render_snapshot(sp), encoding='utf-8')
    d = _node(static)
    assert 'final snapshot' in d['hdr']
    for bad in ('mode live', 'refresh ', 'live', 'STALE'):
        assert bad not in d['hdr'], bad
    assert 'running when the snapshot was taken' in d['legend']
    assert 'live' not in d['legend']
    # live mode: the same page with an empty snapshot element, stub fetch resolving api/state
    live = tmp_path / 'live.html'
    live.write_text(render_static.INDEX.read_text(encoding='utf-8'), encoding='utf-8')
    d = _node(live, 'live', str(sp))
    assert 'mode live' in d['hdr'] and 'refresh 60 s' in d['hdr']
    assert 'final snapshot' not in d['hdr']
    assert 'live (debug)' in d['legend']
