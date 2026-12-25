# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""CURRENT / SNAPSHOT debug-graph panes of the monitor page (node DOM stub; no Chrome, no server)."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

INDEX = Path(__file__).resolve().parent.parent / 'scripts' / 'static' / 'index.html'

_STUB = r"""
const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync(process.argv[1],'utf8');
const js=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].pop()[1]
  .replace('window.__monitor={','window.__monitor={renderProblems,renderDebug,renderSnapshot,setSnap:(s,st)=>{snap=s;staticMode=!!st;},');
class N{constructor(t){this.tag=t;this.children=[];this.attrs={};this.style={};this._t='';this.className='';this.h={};}
 appendChild(c){this.children.push(c);return c;} removeChild(c){this.children=this.children.filter(x=>x!==c);}
 querySelectorAll(){return [];} addEventListener(e,f){this.h[e]=f;}
 click(){if(this.h.click)this.h.click({stopPropagation(){}});}
 get firstChild(){return this.children[0]||null;} get lastChild(){return this.children[this.children.length-1]||null;}
 setAttribute(k,v){this.attrs[k]=String(v);} set textContent(v){this._t=String(v);this.children=[];}
 get textContent(){return this._t+this.children.map(c=>c.textContent).join('');}}
const ids={};['hdr','t-prob','dg','dg-snap'].forEach(i=>ids[i]=new N('div'));
ids.snapshot={textContent:''};
const fetched=[];const files=JSON.parse(process.argv[2]);
const fetchStub=(u)=>{fetched.push(u);if(u==='api/state')return new Promise(()=>{});
  return Promise.resolve(u in files?{ok:true,json:()=>Promise.resolve(files[u])}:{ok:false,status:404,json:()=>Promise.reject(new Error('x'))});};
const win={};
vm.runInNewContext(js,{document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
 createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:win,
 fetch:fetchStub,setInterval:()=>0,setTimeout:()=>0,clearTimeout:()=>0,Date,JSON,Math,Number,String,isNaN,Object});
const M=win.__monitor;
function walk(n,f){f(n);n.children.forEach(c=>walk(c,f));}
function rows(){const r=[];walk(ids['t-prob'],n=>{if(n.tag==='tr'&&n.children[0]&&n.children[0].tag==='td')r.push(n);});return r;}
function anchors(){const a=[];walk(ids['t-prob'],n=>{if(n.tag==='a')a.push(n);});return a;}
const tick=async()=>{for(let i=0;i<20;i++)await new Promise(r=>setImmediate(r));};
function show(s,st){M.setSnap(s,st);M.renderProblems(s);M.renderDebug(s);M.renderSnapshot(s);}
(async()=>{
const out={};
""" + "%BODY%" + r"""
console.log(JSON.stringify(out));
})().catch(e=>{console.error(e);process.exit(1);});
"""

_FIXTURE = r"""
function G(bug,live,problem){return {path:'p-'+bug,bug:bug,live:live,problem:problem,now:null,
  nodes:[{id:'bug',kind:'bug',label:bug,sub:'',status:'done',parent:null}]};}
function P(id,state,graph){return {id:id,agent_id:id,state:state,graph:graph,graph_file:graph===null?null:'graph-history/'+id+'.json',
  cases:[],title:'t-'+id,impact:'',root_cause:'',solution:''};}
function S(gs,ps,sel,hist){return {debug_graph:{present:true,live:gs.some(g=>g.live),path:'x',bug:'x',nodes:[],graphs:gs,selected:sel,hint:null},
  problems:ps,graph_history:hist,header:{current_agents:[]}};}
const gA=G('BUG-A',false,'P1'),gB=G('BUG-B',true,'P2'),gC=G('BUG-C',true,'P3');
"""


def _run(body, files=None):
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    script = _STUB.replace('%BODY%', _FIXTURE + body)
    r = subprocess.run([node, '-e', script, str(INDEX), json.dumps(files or {})],
                       capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_sticky_selgraph_repro():
    # D26: after a click on an old problem, a NEW live graph must still show in CURRENT
    out = _run("""
const s1=S([gA,gB],[P('P1','fixed',0),P('P2','fixing',1)],1,{});
show(s1,false);rows()[0].click();
const s2=S([gA,gB,gC],[P('P1','fixed',0),P('P2','fixed',1),P('P3','fixing',2)],2,{});
show(s2,false);out.dg=ids.dg.textContent;
""")
    assert 'BUG-C' in out['dg'] and 'BUG-A' not in out['dg']


def test_current_pane_ignores_click():
    out = _run("""
const hist={P1:Object.assign({problem_id:'P1'},gA),P2:Object.assign({problem_id:'P2'},gB)};
const s=S([gA,gB],[P('P1','fixed',0),P('P2','fixing',1)],1,hist);
show(s,true);const before=ids.dg.textContent;rows()[0].click();
out.same=before===ids.dg.textContent;out.dg=ids.dg.textContent;
""")
    assert out['same'] and 'BUG-B' in out['dg']


def test_snapshot_follows_click():
    files = {'graph-history/P1.json': dict(path='h1', bug='HIST-1', live=False, problem='P1', now=None,
                                           nodes=[dict(id='bug', kind='bug', label='HIST-1', sub='', status='done', parent=None)]),
             'graph-history/P2.json': dict(path='h2', bug='HIST-2', live=True, problem='P2', now=None,
                                           nodes=[dict(id='bug', kind='bug', label='HIST-2', sub='', status='done', parent=None)])}
    out = _run("""
const s=S([gA,gB],[P('P1','fixed',0),P('P2','fixing',1),P('P4','info',null)],1,{});
show(s,false);out.empty=ids['dg-snap'].textContent;
rows()[0].click();await tick();out.s1=ids['dg-snap'].textContent;
rows()[1].click();await tick();out.s2=ids['dg-snap'].textContent;
out.cur=ids.dg.textContent;
rows()[2].click();await tick();out.s3=ids['dg-snap'].textContent;
out.fetched=fetched.filter(u=>u!=='api/state');
// static mode reads the embedded history, no fetch
const hist={P1:Object.assign({problem_id:'P1'},gA)};
show(S([gA,gB],[P('P1','fixed',0),P('P2','fixing',1)],1,hist),true);rows()[0].click();out.st=ids['dg-snap'].textContent;
""", files)
    assert 'click a problem' in out['empty']
    assert 'HIST-1' in out['s1'] and 'HIST-2' in out['s2'] and 'HIST-1' not in out['s2']
    assert 'BUG-B' in out['cur']
    assert 'no debug-graph file' in out['s3']
    assert out['fetched'] == ['graph-history/P1.json', 'graph-history/P2.json']
    assert 'BUG-A' in out['st']


def test_snapshot_fetch_failure_message():
    out = _run("""
show(S([gA,gB],[P('P1','fixed',0),P('P2','fixing',1)],1,{}),false);
rows()[0].click();await tick();out.msg=ids['dg-snap'].textContent;
""")
    assert 'not available' in out['msg'] and 'HTTP 404' in out['msg']


def test_graph_link_href():
    out = _run("""
show(S([gA,gB],[P('P1','fixed',0),P('P4','info',null)],0,{}),false);
out.hrefs=anchors().map(a=>a.attrs.href);out.cell=rows()[1].textContent;
""")
    assert out['hrefs'] == ['#s-dg-snap']  # the link draws the graph in the snapshot pane
    assert 'none (no debug-graph file)' in out['cell']


def test_snapshot_not_grey():
    out = _run("""
const hist={P1:Object.assign({problem_id:'P1'},gA)};
show(S([gA,gB],[P('P1','fixed',0),P('P2','fixing',1)],1,hist),true);rows()[0].click();
out.snap=ids['dg-snap'].className;out.txt=ids['dg-snap'].textContent;
""")
    assert 'grey' not in out['snap'] and 'BUG-A' in out['txt']


def test_exec_frame():
    out = _run("""
const hist={P1:Object.assign({problem_id:'P1'},gA),P2:Object.assign({problem_id:'P2'},gB)};
show(S([gA,gB],[P('P1','fixed',0),P('P2','fixing',1)],1,hist),true);
out.rows=rows().map(r=>r.className);rows()[0].click();out.snap1=ids['dg-snap'].className;
rows()[1].click();out.snap2=ids['dg-snap'].className;
""")
    assert 'dg-exec' not in out['rows'][0] and 'dg-exec' in out['rows'][1]
    assert 'dg-exec' not in out['snap1'] and 'dg-exec' in out['snap2']


def test_snapshot_live_from_row():
    """RT-11: the SNAPSHOT live state is the row's current state, not the history file's."""
    out = _run("""
const hist={P1:Object.assign({problem_id:'P1'},gB)};
show(S([gA,gB],[P('P1','fixed',0),P('P2','fixing',1)],1,hist),true);rows()[0].click();
out.snap=ids['dg-snap'].className;out.txt=ids['dg-snap'].textContent;
""")
    assert 'archived' in out['txt'] and 'running when the snapshot' not in out['txt']
    assert 'dg-exec' not in out['snap']


def test_static_graph_cell_selects_row():
    """RT-17: static mode has no link in the graph cell; the click selects the row and SNAPSHOT draws the embedded graph."""
    out = _run("""
const hist={P1:Object.assign({problem_id:'P1'},gA)};
show(S([gA,gB],[P('P1','fixed',0),P('P2','fixing',1)],1,hist),true);
out.anchors=anchors().length;
rows()[0].click();  // the stub does not bubble: the cell has no handler of its own, so the row's runs
out.sel=rows()[0].className;out.txt=ids['dg-snap'].textContent;
out.fetched=fetched.filter(u=>u!=='api/state');
""")
    assert out['anchors'] == 0 and 'sel' in out['sel'] and 'BUG-A' in out['txt'] and out['fetched'] == []
