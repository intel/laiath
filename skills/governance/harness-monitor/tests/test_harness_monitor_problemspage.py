# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Problems / Skills used page boxes (task 10-29-harness-monitor-problems-skills, WP3): ordinal label, fixed-height
scroll box that keeps its scrollTop across re-renders, "Skills used" table, pickGraph order independence.

Node DOM stub over a real fixture snapshot (server.py --once -> render_static.py); the node body mutates a copy of the
embedded snapshot and drives the page's own render functions.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from test_harness_monitor_newest import HM, NOW, mf  # noqa: E402

INDEX = HM / 'static' / 'index.html'

_STUB = r"""
const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync(process.argv[1],'utf8');
const snapTxt=html.match(/<script id="snapshot" type="application\/json">([\s\S]*?)<\/script>/)[1];
const js=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].pop()[1]
  .replace('window.__monitor={','window.__monitor={render,renderProblems,renderSkills,renderSnapshot,pickGraph,');
class N{constructor(t){this.tag=t;this.children=[];this.attrs={};this.style={};this._t='';this.className='';this.h={};this.scrollTop=0;}
 appendChild(c){this.children.push(c);return c;} removeChild(c){this.children=this.children.filter(x=>x!==c);}
 querySelectorAll(){return [];} addEventListener(e,f){this.h[e]=f;}
 querySelector(sel){const cls=sel.replace(/^\./,'');let f=null;(function w(n){n.children.forEach(c=>{if(!f&&(c.className||'').split(' ').includes(cls))f=c;if(!f)w(c);});})(this);return f;}
 get firstChild(){return this.children[0]||null;} get lastChild(){return this.children[this.children.length-1]||null;}
 setAttribute(k,v){this.attrs[k]=String(v);} set textContent(v){this._t=String(v);this.children=[];}
 get textContent(){return this._t+this.children.map(c=>c.textContent).join('');}}
const ids={};['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-skills','t-ag','dg','dg-snap',
  'scope','scopechg','mf'].forEach(i=>ids[i]=new N('div'));
ids.snapshot={textContent:snapTxt};
const win={};
vm.runInNewContext(js,{document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
 createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:win,
 fetch:()=>new Promise(()=>{}),setInterval:()=>0,setTimeout:()=>0,clearTimeout:()=>0,Date,JSON,Math,Number,String,isNaN,Object,Array});
const M=win.__monitor;
function walk(n,f){f(n);n.children.forEach(c=>walk(c,f));}
function trs(id){const r=[];walk(ids[id],n=>{if(n.tag==='tr'&&n.children[0]&&n.children[0].tag==='td')r.push(n);});return r;}
function base(){return JSON.parse(snapTxt);}
function G(bug,live,problem){return {path:'p-'+bug,bug:bug,live:live,problem:problem,now:null,
  nodes:[{id:'bug',kind:'bug',label:bug,sub:'',status:'done',parent:null}]};}
function P(i,state,graph,ord,seen){return {id:'p'+i,agent_id:'ag'+i,state:state,graph:graph,graph_file:null,cases:[],title:'t'+i,
  impact:'',root_cause:'',solution:'',ordinal:ord,last_seen:seen};}
function withProblems(n){const s=base();s.problems=[];for(let i=0;i<n;i++)s.problems.push(P(i,'fixed',null,n-i,1000-i));
  s.debug_graph={present:false,live:false,path:null,bug:null,nodes:[],graphs:[],selected:null,hint:null};return s;}
const out={};
""" + "%BODY%" + r"""
console.log(JSON.stringify(out));
"""


@pytest.fixture(scope='module')
def page(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp('pp')
    root = tmp_path / 'fx'
    mf.build(root, 'debugging', NOW)
    out = tmp_path / 'out'
    subprocess.run([sys.executable, str(HM / 'server.py'), '--home', str(root / 'home'), '--laiath',
                    str(root / 'laiath'), '--artifacts', str(root / 'artifacts'), '--out', str(out), '--once',
                    '--path-map', f'/work/laiath={root / "laiath"},/work/home={root / "home"}'],
                   check=True, timeout=120)
    p = tmp_path / 'final.html'
    subprocess.run([sys.executable, str(HM / 'render_static.py'), '--snapshot', str(out / 'snapshot.json'), '--out', str(p)],
                   check=True, timeout=60)
    return p


def _run(page, body):
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    r = subprocess.run([node, '-e', _STUB.replace('%BODY%', body), str(page)], capture_output=True, text=True, encoding='utf-8',
                       timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_problem_label_is_ordinal(page):
    out = _run(page, """
const s=withProblems(3);
s.problems[0].ordinal=3;s.problems[1].ordinal=1;s.problems[2].ordinal=2;
M.render(s);
out.labels=trs('t-prob').map(r=>r.children[0].textContent.split(' ')[0]);
// graph label: the fixing problem with ordinal 3 owns the current graph
const s2=withProblems(3);s2.problems.forEach((p,i)=>{p.ordinal=[3,1,2][i];});
s2.problems[0].state='fixing';s2.problems[0].graph=0;
s2.debug_graph={present:true,live:true,path:'x',bug:'x',nodes:[],graphs:[G('B',true,'ag0')],selected:0,hint:null};
M.render(s2);
out.legend=ids.dg.textContent;
""")
    assert out['labels'] == ['#3', '#1', '#2']
    assert 'problem #3 |' in out['legend']


def test_problems_box_fixed_height_and_scroll_kept(page):
    assert '.tw.fixh{max-height:560px}' in INDEX.read_text(encoding='utf-8')
    out = _run(page, """
for(const n of [3,30]){M.render(withProblems(n));const w=ids['t-prob'].children[0];out['cls'+n]=w.className;out['mh'+n]=w.style.maxHeight||'';}
const s=withProblems(30);M.render(s);
ids['t-prob'].children[0].scrollTop=120;M.render(s);out.poll=ids['t-prob'].children[0].scrollTop;
ids['t-prob'].children[0].scrollTop=120;trs('t-prob')[2].h.click();out.click=ids['t-prob'].children[0].scrollTop;
""")
    for n in (3, 30):
        assert 'fixh' in out['cls%d' % n].split() and out['mh%d' % n] == ''
    assert out['poll'] == 120 and out['click'] == 120


def test_skills_table_rows_and_scroll(page):
    html = INDEX.read_text(encoding='utf-8')
    assert html.index('id="s-prob"') < html.index('id="s-skills"') < html.index('id="s-ag"')
    out = _run(page, """
const rows=[{skill:'laiath:plan',calls:3,invoked:3,consulted:2,developed:1,agents:[{type:'debug',invoked:2,consulted:2,developed:0},
  {type:'main',invoked:1,consulted:0,developed:1}],refs:{invoked:[],consulted:[],developed:[]}},
 {skill:'harness-monitor',calls:1,invoked:1,consulted:0,developed:0,agents:[{type:'implement',invoked:1,consulted:0,developed:0}]}];
const s=withProblems(2);s.skills_used=rows;M.render(s);
out.text=ids['t-skills'].textContent;out.cls=ids['t-skills'].children[0].className;
out.rows=trs('t-skills').map(r=>r.children.map(c=>c.textContent));
ids['t-skills'].children[0].scrollTop=90;M.render(s);out.scroll=ids['t-skills'].children[0].scrollTop;
const s2=withProblems(2);delete s2.skills_used;M.render(s2);out.missing=ids['t-skills'].textContent;
""")
    assert 'fixh' in out['cls'].split()
    assert out['rows'][0][:4] == ['laiath:plan', '3', '2', '1']   # invoked is the default column; consulted, developed apart
    assert out['rows'][0][4] == 'debug: invoked 2 (consulted 2, developed 0)\nmain: invoked 1 (consulted 0, developed 1)'
    assert out['rows'][1] == ['harness-monitor', '1', '0', '0', 'implement: invoked 1 (consulted 0, developed 0)']
    assert out['scroll'] == 90
    assert 'none' in out['missing']


def test_pickgraph_order_independent(page):
    out = _run(page, """
const gs=[G('A',false,'ag0'),G('B',false,'ag1')];
const dg={present:true,live:false,path:'x',bug:'x',nodes:[],graphs:gs,selected:null,hint:null};
const old=P(0,'fixing',0,1,100),nw=P(1,'fixing',1,2,200);
out.a=M.pickGraph({debug_graph:dg,problems:[old,nw]});
out.b=M.pickGraph({debug_graph:dg,problems:[nw,old]});
const gl=[G('A',true,null),G('B',false,null)];
out.live=M.pickGraph({debug_graph:Object.assign({},dg,{graphs:gl}),problems:[P(2,'fixed',null,3,300)]});
""")
    assert out['a'] == 1 and out['b'] == 1 and out['live'] == 0
