# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Layout checker for the perf section and its flow lane at 1600 px (R5 D19 D20, R6 D22).

Importable: `check(snapshot, workdir, name, css='', js='') -> dict` renders the snapshot through `harness_sim.dom_probe`
(seeded Chrome profile, width 1600) with the shared `_LAYOUT_JS` of test_harness_monitor_epicshots (imported, not copied)
plus two probes of its own (`spill`, `svg_overlap`) and the section / flow lane extents.

CLI: `python perf_layout.py --snapshot <json>` or `--url http://127.0.0.1:<port>/ --name <n> --out <dir>` prints
`PERFLAYOUT <name> hover=.. hscroll=.. clip=.. overlap=.. spill=.. svg_overlap=.. sperf_top=.. sperf_bottom=..
flow_top=.. flow_bottom=..` and exits 0 only when the six facts are 0.

Bounds: one `dom_probe` per `check` (its own 90 s timeout, two attempts); the CLI makes one `check` and at most one
HTTP GET (timeout 30 s); nothing loops over spawns.
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import harness_sim as hs  # noqa: E402
from test_harness_monitor_epicshots import _LAYOUT_JS  # noqa: E402  (shared layout script, never copied)

W = 1600
FACTS = ('hover', 'hscroll', 'clip', 'overlap', 'spill', 'svg_overlap')
# Content of a closed <details> (a pending loop-step section) is not shown, but Chrome still lays it out
# (content-visibility: hidden) with non-zero rects: such panels take no part in the overlap groups.
_SHOWN = ':not(details:not([open]) *)'
PERF_CFG = {'root': '#s-perf',
            'groups': [[s + _SHOWN for s in g] for g in
                       [['#perf-penalty', '#perf-phase-prefill', '#perf-phase-decode', '#perf-live', '#perf-loop',
                         '#perf-now', '#perf-kernels'],  # #perf-workflow renders inside #perf-now (pfNow)
                        ['#perf-phase-prefill', '#perf-phase-decode'],
                        ['#perf-live .card']]]}

# Wraps window.fetch after the shared layout wrapper is installed, so it runs first: it adds `perfx` to the probe POST
# body and the shared wrapper then adds `layout` to the same body.
_PERF_JS = r"""<script>(function(){
function all(sel,r){return [].slice.call((r||document).querySelectorAll(sel));}
function R(e){return e.getBoundingClientRect();}
function inter(a,b){return Math.min(a.right,b.right)-Math.max(a.left,b.left)>1&&Math.min(a.bottom,b.bottom)-Math.max(a.top,b.top)>1;}
function spill(){
  var root=document.querySelector('#s-perf');if(!root)return 0;var n=0;
  var PANEL='.card,.tw,#perf-penalty,#perf-phase-prefill,#perf-phase-decode,#perf-live,#perf-loop,#perf-now,#perf-workflow,#perf-kernels';
  var w=document.createTreeWalker(root,NodeFilter.SHOW_TEXT,null);var t;
  while((t=w.nextNode())){
    if(!t.textContent.trim())continue;var p=t.parentElement;if(!p||p.closest('svg'))continue;
    var a=p.closest(PANEL);if(!a||R(a).width<=0)continue;
    var g=document.createRange();g.selectNodeContents(t);var rs=[].slice.call(g.getClientRects()).filter(function(r){return r.width>0&&r.height>0;});
    if(!rs.length)continue;var ar=R(a);
    var over=rs.some(function(r){return r.right>ar.right+1||r.left<ar.left-1;});
    if(over)n++;}
  return n?1:0;}
function svgfacts(){
  var gs=all('g[data-id^=perf_],g[data-id^=perfwf_]');
  var o={lane:all('g[data-id^=perf_]').length,wf_lane:all('g[data-id^=perfwf_]').length,svg_overlap:0,flow_top:-1,flow_bottom:-1,
    running:[],labels:{},titles:0};
  if(!gs.length)return o;
  var svg=gs[0].ownerSVGElement,top=1e9,bot=-1e9,bad=0;
  var nodes=all('g[data-id]',svg),sy=window.scrollY;
  gs.forEach(function(g){var gr=R(g);top=Math.min(top,gr.top);bot=Math.max(bot,gr.bottom);
    var id=g.getAttribute('data-id'),tx=g.querySelector('text'),tt=g.querySelector('title');
    if(g.classList.contains('n-running'))o.running.push(id);
    o.labels[id]=tx?(tx.textContent||'').trim():'';
    var tl=tt?(tt.textContent||'').split('\n'):[];if(tl.length>1&&tl.slice(1).join('').trim())o.titles++;});
  o.flow_top=Math.round(top+sy);o.flow_bottom=Math.round(bot+sy);
  gs.forEach(function(g){
    var rect=g.querySelector('rect');if(!rect)return;var nr0=R(rect);
    all('text',g).forEach(function(tx){
      if(!tx.textContent.trim())return;var tr=R(tx);if(tr.width<=0)return;
      // a pill (artifacts / rework / main badge) sits on the box edge by design: its text must stay in the pill's own rect
      var own=tx.parentNode,pr=own!==g&&own.querySelector?own.querySelector('rect'):null,nr=pr?R(pr):nr0;
      if(tr.left<nr.left-2||tr.right>nr.right+2||tr.top<nr.top-2||tr.bottom>nr.bottom+2)bad=1;
      nodes.forEach(function(g2){if(g2===g)return;
        var r2=g2.querySelector('rect');if(r2&&inter(tr,R(r2)))bad=1;
        all('text',g2).forEach(function(t2){if(t2.textContent.trim()&&inter(tr,R(t2)))bad=1;});});});});
  o.svg_overlap=bad;return o;}
function trust(){
  var bad=all('[data-trust].pf-tr-bad'),warn=all('[data-trust].pf-tr-warn'),pl={};
  var vw=window.innerWidth||document.documentElement.clientWidth;
  function key(n){var p=n.getAttribute('data-trust-place'),ph=n.getAttribute('data-trust-phase');
    return (p==='penalty'||p==='phase'||p==='roof')?p+'_'+(ph==='prefill'?'pre':'dec'):p;}
  function put(n,i){var k=key(n);pl[k]=pl[k]||[0,0];pl[k][i]++;}
  function kid(n,c){return [].slice.call(n.children).filter(function(x){return x.classList.contains(c);})[0];}
  bad.forEach(function(n){put(n,0);});warn.forEach(function(n){put(n,1);});
  var o={places:pl,bad:bad.length,warn:warn.length,outline_ok:0,badge_ok:0,reason_vis:0,legend:0};
  bad.concat(warn).forEach(function(n){
    var isb=n.classList.contains('pf-tr-bad'),cs=getComputedStyle(n);
    if(cs.outlineStyle===(isb?'solid':'dashed')&&cs.outlineColor===(isb?'rgb(192, 57, 43)':'rgb(142, 68, 173)'))o.outline_ok++;
    var b=kid(n,'pf-trb');if(b){var br=R(b);if(br.width>0&&br.height>0)o.badge_ok++;}
    var r=kid(n,'pf-trr');if(r){var rr=R(r);
      if(rr.width>0&&rr.height>0&&rr.left>=-1&&rr.right<=vw+1&&getComputedStyle(r).whiteSpace==='normal')o.reason_vis++;}});
  all('#leg-perf span').forEach(function(s){var x=(s.textContent||'').trim();
    if(x==='untrusted profile value'||x==='unconfirmed or changed profile value')o.legend++;});
  return o;}
function curve(){
  var cv={},ov=0;
  ['prefill','decode'].forEach(function(ph){
    var b='#perf-curve-'+ph+' ';function n(s){return all(b+s).length;}
    cv[ph]={lines:n('polyline.pf-cv-line'),carry:n('rect.pf-cv-carry'),pend:n('line.pf-cv-pend'),pts:n('circle.pf-cv-pt'),base:n('circle.pf-cv-base'),kept:n('circle.pf-cv-pt.kept'),
      drop:n('circle.pf-cv-pt.drop'),met:n('circle.pf-cv-pt.met'),tgt:n('line.pf-cv-tgt'),xt:n('text.pf-cv-xt'),yt:n('text.pf-cv-yt'),
      axis:n('text.pf-cv-axt'),legend:n('.pf-cv-key'),empty:n('.pf-cv-empty'),gap:n('.pf-cv-gap'),
      text:(function(){var w=document.querySelector('#perf-curve-'+ph);return w?(w.textContent||'').trim():null;})()};});
  all('.pf-curve svg').forEach(function(svg){
    var sr=R(svg),ts=all('text',svg).filter(function(t){return t.textContent.trim();});
    var rs=ts.map(R);
    rs.forEach(function(a,i){
      if(a.left<sr.left-1||a.right>sr.right+1||a.top<sr.top-1||a.bottom>sr.bottom+1)ov=1;
      for(var j=i+1;j<rs.length;j++)if(inter(a,rs[j]))ov=1;});});
  var cb=-1;all('#perf-curve-prefill,#perf-curve-decode').forEach(function(e){cb=Math.max(cb,Math.round(R(e).bottom+window.scrollY));});
  return {cv:cv,cv_overlap:ov,cv_bottom:cb};}
function facts(){
  var o=svgfacts(),root=document.querySelector('#s-perf');
  var cvf=curve();o.cv=cvf.cv;o.cv_overlap=cvf.cv_overlap;o.cv_bottom=cvf.cv_bottom;
  o.spill=spill();o.trust=trust();
  if(root){var r=R(root);o.sperf_top=Math.round(r.top+window.scrollY);o.sperf_bottom=Math.round(r.bottom+window.scrollY);}
  else{o.sperf_top=-1;o.sperf_bottom=-1;}
  o.krows=all('#perf-kernels tr.pf-katt').length;
  o.kwhy=all('#perf-kernels .pf-why').filter(function(e){var r=R(e);return r.width>0&&r.height>0;}).length;
  var kn=document.querySelector('#perf-kernels');o.ktext=kn?(kn.textContent||'').trim().slice(0,200):'';
  o.krunstext=all('#perf-kernels details.ko-run').map(function(e){return e.textContent||'';}).join('\n');
  var wf=document.querySelector('#perf-workflow');o.wftext=wf?(wf.textContent||'').trim():'';
  // every block that holds a run's full view (kernel panel + roofline card): the Now Panel run view and each per-run block
  o.koviews=all('#perf-workflow').filter(function(e){return !!e.querySelector('#perf-ko-kernel');})
    .concat(all('#perf-kernels details.ko-run')).map(function(e){return e.textContent||'';});
  var kruns=all('#perf-kernels details.ko-run');
  o.kosvg=all('#perf-workflow g.ko-sn').length;o.kosweep=all('#perf-workflow .ko-sw').length;
  o.koring=!!document.querySelector('.ko-ring');
  o.kosvgruns=kruns.map(function(e){return e.querySelectorAll('g.ko-sn').length;});
  o.kosweepruns=kruns.map(function(e){return e.querySelectorAll('.ko-sw').length;});
  o.kosweepbest=all('#perf-workflow .ko-sw.best').length;
  o.kosweepbestruns=kruns.map(function(e){return e.querySelectorAll('.ko-sw.best').length;});
  o.kosweepbestgroups=all('#perf-workflow .ko-swg').map(function(e){return e.querySelectorAll('.ko-sw.best').length;});
  o.kosvgroot=all('svg.ko-svgtree').map(function(s){
    var rc=s.querySelector('.ko-sr rect'),tx=s.querySelector('.ko-sr text');
    if(!rc||!tx)return {fill:'',text:'',inside:false};
    var vb=s.viewBox.baseVal,a=tx.getBBox(),b=rc.getBBox(),e=0.5;
    var inside=a.x>=vb.x-e&&a.y>=vb.y-e&&a.x+a.width<=vb.x+vb.width+e&&a.y+a.height<=vb.y+vb.height+e
      &&a.x>=b.x-e&&a.x+a.width<=b.x+b.width+e&&a.y>=b.y-e&&a.y+a.height<=b.y+b.height+e;
    return {fill:getComputedStyle(rc).fill,text:(tx.textContent||''),inside:inside};});
  o.korunsums=kruns.map(function(e){var m=e.querySelector('summary');return m?(m.textContent||''):'';});
  o.wffull=!!document.querySelector('#perf-workflow #perf-ko-kernel');
  var live=document.querySelector('#perf-live');
  o.notcap=live&&(live.textContent||'').indexOf('not captured (')>=0?1:0;
  var tp=document.querySelector('#perf-live .pf-temp');
  o.temp_shown=tp&&/^-?[0-9.]+ C/.test((tp.textContent||'').trim())?1:0;
  o.kodash=all('.ko-dash').map(function(d){
    var sl=d.querySelector('input.ko-scrub'),g=d.querySelector('.ko-grid'),old=sl.value;
    function setv(v){sl.value=String(v);sl.dispatchEvent(new Event('input',{bubbles:true}));}
    var cols=g?(getComputedStyle(g).gridTemplateColumns||'').split(/\s+/).filter(function(x){return x;}).length:0;
    var mx=parseInt(sl.max,10)||0;
    setv(mx);var nmax=d.querySelectorAll('g.ko-sn').length;
    var plat=[].slice.call(d.querySelectorAll('g.ko-plat text')).map(function(t){return t.textContent||'';});
    var arcs=d.querySelectorAll('path.ko-arc').length;
    setv(0);var n0=d.querySelectorAll('g.ko-sn').length;
    setv(old);
    var why=[].slice.call(d.querySelectorAll('.ko-gaps li')).map(function(li){var t=li.textContent||'',i=t.indexOf(': ');return i<0?'':t.slice(i+2);}).filter(function(x){return x.length>3;});
    var bad=[].slice.call(d.querySelectorAll('.ko-card')).filter(function(c){var t=c.innerText||'';
      return t.indexOf(' - (')>=0||why.some(function(w){return t.indexOf(w)>=0;});}).length;
    var sw=[].slice.call(d.querySelectorAll('.ko-swg')).map(function(e){var c=e.previousElementSibling;
      return {const:c&&c.classList.contains('ko-swconst')?(c.textContent||''):'',cells:[].slice.call(e.querySelectorAll('.ko-swk')).map(function(k){return k.textContent||'';})};});
    return {run:d.getAttribute('data-run')||'',cols:cols,max:mx,val:parseInt(old,10),nodes_max:nmax,nodes_0:n0,cardbad:bad,plat:plat,arcs:arcs,sweep:sw};});
  o.kostep=all('.ko-dash').map(function(d){
    var sl=d.querySelector('input.ko-scrub'),old=sl.value,mx=parseInt(sl.max,10)||0,steps=[];
    function setv(v){sl.value=String(v);sl.dispatchEvent(new Event('input',{bubbles:true}));}
    function nodes(sel){return [].slice.call(d.querySelectorAll(sel)).map(function(g){return g.getAttribute('data-node');});}
    function cardOf(title){var r=null;[].slice.call(d.querySelectorAll('.ko-card')).forEach(function(c){var ch=c.querySelector('.ko-ch');if(ch&&(ch.textContent||'')===title)r=c;});return r;}
    function txt(e){return e?(e.textContent||''):'';}
    var ks=[];for(var k=0;k<=Math.min(mx,12);k++)ks.push(k);if(mx>12)ks.push(mx);
    ks.forEach(function(k){
      setv(k);
      var h=d.querySelector('.ko-svgtree rect.ko-halo'),hg=h?h.parentNode:null,bud=null;
      [].slice.call(d.querySelectorAll('.ko-card')).forEach(function(c){var ch=c.querySelector('.ko-ch');if(ch&&(ch.textContent||'')==='Budget'){var b=c.querySelector('.ko-big');bud=b?(b.textContent||''):null;}});
      var occ=[].slice.call(d.querySelectorAll('.ko-cc')).filter(function(c){var t=c.querySelector('.ko-kvt');return t&&(t.textContent||'').indexOf('Output')===0;})[0];
      var lc=d.querySelector('.ko-left'),rc=d.querySelector('.ko-right'),lk=lc?lc.lastElementChild:null,rk=rc?rc.lastElementChild:null;
      var rcol=lk&&rk?Math.round(rk.getBoundingClientRect().bottom-lk.getBoundingClientRect().bottom):0;
      var it=d.innerText||'',stray=['guided by —','cap from','node roofline_pct','at last step','shown at the last step','node_type is sweep','is true)','trace/roofline.json','· status —'].filter(function(x){return it.indexOf(x)>=0;});
      [].slice.call(d.querySelectorAll('svg.ko-curve')).forEach(function(sv){var pl=sv.querySelector('polyline'),n=pl?(pl.getAttribute('points')||'').trim().split(/\s+/).filter(function(x){return x;}).length:0;if(n<3)stray.push('sparkline');});
      // free height: hero bottom, left and right column bottoms against their last child; tree card bottom against the tree svg
      function gap(box,child){return box&&child?Math.round(box.getBoundingClientRect().bottom-child.getBoundingClientRect().bottom):0;}
      var hero=d.querySelector('.ko-hero'),hfree=Math.max(gap(hero,hero?hero.lastElementChild:null),gap(lc,lk),gap(rc,rk));
      var tcard=d.querySelector('.ko-treebox'),tsvg=d.querySelector('.ko-treebox svg.ko-svgtree'),tfree=gap(tcard,tsvg),rhv=tsvg?parseFloat(tsvg.getAttribute('data-rh')):0;
      var plat=[].slice.call(d.querySelectorAll('g.ko-plat')).map(function(g){var p=g.querySelector('path');return {t:txt(g.querySelector('text')),s:p?getComputedStyle(p).stroke:''};});
      var pv=txt(d.querySelector('.ko-pill')),cvdE=d.querySelector('.ko-cap .ko-vd'),cvd=cvdE?txt(cvdE):'';
      var pclip=[].slice.call(d.querySelectorAll('.ko-pill,.ko-vd')).filter(function(e){return e.scrollWidth>e.clientWidth+1;}).length;
      var memE=d.querySelector('.ko-sub.ko-mem'),mem=txt(memE);
      var rvE=d.querySelectorAll('svg.ko-svgtree rect.ko-rvh'),rvh={n:rvE.length,node:rvE.length&&rvE[0].parentNode.getAttribute('data-node')};
      var hv=d.querySelector('.ko-hero svg.ko-lanes'),hsd=d.querySelector('.ko-hero .ko-hside'),kohero={lanes:null,roof:d.querySelectorAll('svg.ko-roof,.ko-fbs').length,tl:!!d.querySelector('.ko-hero svg.ko-tl'),exp:txt(d.querySelector('.ko-hero .ko-exp'))};
      if(hv){kohero.axis=hv.getAttribute('data-axis');kohero.pat=hv.querySelectorAll('pattern').length;
        kohero.lanes=[].slice.call(hv.querySelectorAll('g.ko-lane')).map(function(g){return {c:g.getAttribute('data-case'),nb:g.getAttribute('data-nb'),fa:g.getAttribute('data-fa'),glow:g.classList.contains('glow'),
          base:!!g.querySelector('rect.ko-lbase'),node:!!g.querySelector('rect.ko-lnode'),ghost:!!g.querySelector('rect.ko-lbst'),floor:!!g.querySelector('rect.ko-lfl'),edge:!!g.querySelector('line.ko-lfe'),
          val:txt(g.querySelector('text.ko-lv')),pof:g.querySelectorAll('tspan.ko-pof').length};});
        kohero.cfg=[].slice.call(d.querySelectorAll('.ko-hero .ko-hcr')).map(function(r){return {k:txt(r.querySelector('.ko-hk')),v:txt(r.querySelector('.ko-hv')),chg:r.classList.contains('ko-chg'),nw:!!r.querySelector('.ko-hnew')};});
        kohero.sw=[].slice.call(d.querySelectorAll('.ko-hero .ko-hsw')).map(function(e){return {t:txt(e),fail:e.classList.contains('fail'),best:e.classList.contains('best'),spill:e.classList.contains('spill')};});
        kohero.asm=txt(d.querySelector('.ko-hero .ko-hasm'));kohero.side=!!hsd;}
      // one-box kernel panel: facts inside the hero, chart width, gap to the tree, expert line on one row, kernel name in the title
      var kfh=d.querySelector('.ko-hero'),kfr=kfh?kfh.getBoundingClientRect():null,kfs=kfh?getComputedStyle(kfh):null,kftb=d.querySelector('.ko-treebox'),kfchart=kfh?kfh.querySelector('svg.ko-lanes,svg.ko-tl'):null,kfside=kfh?kfh.querySelector('.ko-hside'):null,kfhr=d.querySelector('.ko-hrow'),kfexp=kfh?kfh.querySelector('.ko-exp'):null,kftt=kfh?kfh.querySelector(':scope > .ko-kvt'):null,kfkn=kftt?kftt.querySelector('.ko-kn'):null;
      var kfin=kfh?kfh.querySelectorAll('.ko-facts').length:0,kfall=d.querySelectorAll('.ko-facts').length;
      var kfcr=kfr?kfr.right-parseFloat(kfs.paddingRight)-parseFloat(kfs.borderRightWidth):0,kfcw=kfr?kfcr-kfr.left-parseFloat(kfs.paddingLeft)-parseFloat(kfs.borderLeftWidth):0,kfmr=0,kfsw=0;
      if(kfchart){var kcr=kfchart.getBoundingClientRect();kfmr=kcr.right;kfsw=kfcw>0?kcr.width/kfcw:0;}
      if(kfside)kfmr=Math.max(kfmr,kfside.getBoundingClientRect().right);
      var kfe=null;
      if(kfexp){var kfn=kfexp.querySelector('.ko-fn'),kna=kfexp.querySelector('.ko-na'),kfrg=document.createRange();kfrg.selectNodeContents(kfn);
        var kft={};[].slice.call(kfrg.getClientRects()).forEach(function(r){kft[Math.round(r.top)]=1;});
        kfe={lines:Object.keys(kft).length,dx:kna?Math.round(kna.getBoundingClientRect().left-kfn.getBoundingClientRect().right):null};}
      var kfsb=null,kfst=null;
      if(kfside&&kfchart){var kcb=kfchart.getBoundingClientRect(),ksb=0;[].slice.call(kfside.children).forEach(function(c){ksb=Math.max(ksb,c.getBoundingClientRect().bottom);});kfsb=Math.round(kcb.bottom-ksb);kfst=Math.round(kfside.getBoundingClientRect().top-kcb.bottom);}
      var kflg=[].slice.call(d.querySelectorAll('svg.ko-lanes g.ko-lgd rect')).map(function(r){var cs=getComputedStyle(r),nx=r.nextElementSibling;return {t:nx?(nx.textContent||''):'',f:cs.fill,s:cs.stroke,w:parseFloat(cs.strokeWidth)||0,bw:r.getBoundingClientRect().width};});
      var kfgh=d.querySelector('svg.ko-lanes g.ko-lane rect.ko-lbst');
      var koframe={fout:kfall-kfin,fin:kfin,hrowc:kfhr?kfhr.children.length:0,kgap:kfr&&kftb?Math.round(kftb.getBoundingClientRect().left-kfr.right):0,wide:Math.round(kfcr-kfmr),side:!!kfside,sin:!!(kfside&&kfside.classList.contains('ko-hin')),sb:kfsb,stop:kfst,lgd:kflg,ghs:kfgh?getComputedStyle(kfgh).stroke:null,sw:Math.round(kfsw*100)/100,exp:kfe,
        kt:kftt?(kftt.textContent||''):'',kn:kfkn?(kfkn.textContent||''):null,kth:[].slice.call(d.querySelectorAll('.ko-facts th')).filter(function(th){return (th.textContent||'')==='kernel';}).length};
      steps.push({k:k,h:Math.round(d.getBoundingClientRect().height),
        agents:[].slice.call(d.querySelectorAll('.ko-ag')).map(function(g){return {role:g.getAttribute('data-role'),n:parseInt(g.getAttribute('data-n'),10),cls:g.classList.contains('done')?'done':g.classList.contains('not_run')?'not_run':(g.className||'')};}),
        occ:d.querySelectorAll('.ko-cc.ko-oc').length,rcol:rcol,stray:stray,halo:hg?hg.getAttribute('data-node'):null,best:nodes('g.ko-sn.best'),newest:nodes('g.ko-sn.new'),
        oc:d.querySelectorAll('.ko-ocrow').length,octr:txt(d.querySelector('.ko-octr')),octext:occ?(occ.textContent||''):'',ocna:occ?occ.querySelectorAll('span.ko-na').length:0,
        agon:[].slice.call(d.querySelectorAll('.ko-ag.on')).map(function(g){return g.getAttribute('data-role');}),
        cap:txt(d.querySelector('.ko-cap')),tu:txt((cardOf('Time per call')||d).querySelector('.ko-unit')),tb:txt((cardOf('Time per call')||d).querySelector('.ko-big')),
        sb:txt((cardOf('Speedup vs node 0')||d).querySelector('.ko-big')),rb:txt(d.querySelector('.ko-rbig')),
        pill:d.querySelectorAll('.ko-pill').length,ptext:txt(d.querySelector('.ko-pill')),
        koframe:koframe,hfree:hfree,tfree:tfree,rh:rhv,plat:plat,pv:pv,pclip:pclip,cvd:cvd,mem:mem,rvh:rvh,kohero:kohero,
        rejstroke:[].slice.call(d.querySelectorAll('g.ko-sn.drop rect.rej')).map(function(r){return getComputedStyle(r).stroke;}),bud:bud});});
    setv(old);
    return {run:d.getAttribute('data-run')||'',max:mx,int:sl.getAttribute('data-int')||'',steps:steps};});
  // layout facts of each dashboard at the last step (and the clip / tick facts also at step 0)
  o.kolay=all('.ko-dash').map(function(d){
    var sl=d.querySelector('input.ko-scrub'),old=sl.value,mx=parseInt(sl.max,10)||0;
    function setv(v){sl.value=String(v);sl.dispatchEvent(new Event('input',{bubbles:true}));}
    function clip(){var n=0;[].slice.call(d.querySelectorAll('svg')).forEach(function(sv){var sr=sv.getBoundingClientRect();
      [].slice.call(sv.querySelectorAll('text')).forEach(function(t){var r=t.getBoundingClientRect();if(!r.width)return;
        if(r.left<sr.left-1||r.right>sr.right+1||r.top<sr.top-1||r.bottom>sr.bottom+1)n++;});});return n;}
    function tmc(){var n=0;[].slice.call(d.querySelectorAll('.ko-svgtree g.ko-sn,.ko-svgtree g.ko-sr')).forEach(function(g){
      var t=g.querySelector('text.ko-tm'),rc=g.querySelector('rect:not(.ko-halo):not(.ko-newring)');if(!t||!rc)return;
      if(t.getBoundingClientRect().right>rc.getBoundingClientRect().right+1)n++;});return n;}
    function tick(){var ls=[].slice.call(d.querySelectorAll('.ko-ticks small,.ko-ticks .ko-tick.int')).map(function(e){return e.getBoundingClientRect();}).filter(function(r){return r.width>0;}),n=0;
      for(var i=0;i<ls.length;i++)for(var j=i+1;j<ls.length;j++){var a=ls[i],b=ls[j];
        if(a.left<b.right-0.5&&b.left<a.right-0.5&&a.top<b.bottom&&b.top<a.bottom)n++;}
      return n;}
    setv(0);var svgclip0=clip(),tmclip0=tmc(),tickov0=tick();
    setv(mx);
    var agp=d.querySelector('.ko-agp'),ws=[].slice.call(d.querySelectorAll('.ko-agg > .ko-ag')).map(function(e){return e.getBoundingClientRect().width;});
    var pl=agp&&agp.querySelector('.ko-pill');
    var agpo={framed:!!agp&&parseFloat(getComputedStyle(agp).borderTopWidth)>0,boxes:ws.length,
      eqw:ws.length>0&&Math.max.apply(null,ws)-Math.min.apply(null,ws)<=2,loop:!!agp&&!!agp.querySelector('svg.ko-loop path'),
      pill:!!pl&&(pl.textContent||'').trim().length>0};
    var kpi=[].slice.call(d.querySelectorAll('.ko-card.ko-kpi')).map(function(c){var b=c.querySelector('.ko-big'),cr=c.getBoundingClientRect(),br=b?b.getBoundingClientRect():null;
      return {ring:!!c.querySelector('.ko-rgw'),h:Math.round(cr.height),fs:b?parseFloat(getComputedStyle(b).fontSize):0,dx:br?Math.abs((br.left+br.right)/2-(cr.left+cr.right)/2):999};});
    var bot=d.querySelector('.ko-bot'),f0=bot?bot.firstElementChild:null;
    var af=[].slice.call(d.querySelectorAll('.ko-cards4 .ko-card')).filter(function(c){if(c.querySelector('.ko-mr'))return false;
      var vs=[].slice.call(c.querySelectorAll('.ko-v'));
      return vs.length>0&&vs.every(function(v){return !!v.querySelector('.ko-na')&&!(v.textContent||'').replace(/—/g,'').trim();});}).length;
    var ft=d.querySelector('.ko-facts');
    var fc=[].slice.call(d.querySelectorAll('.ko-facts td')).filter(function(c){return /…\s*$/.test(c.textContent||'');}).length;
    var icn=[].slice.call(d.querySelectorAll('.ko-svgtree g.ko-ic')).filter(function(g){return !!g.querySelector('title');}).length;
    var rb=d.querySelector('.ko-rgw .ko-rbig'),rsv=d.querySelector('.ko-rgw svg.ko-ring'),ringo={fit:true};
    if(rb&&rsv&&!rb.querySelector('.ko-na')){var rr=document.createRange();rr.selectNodeContents(rb);var tr=rr.getBoundingClientRect(),sr0=rsv.getBoundingClientRect(),hr=(40-4.5)*sr0.width/96;
      ringo.fit=tr.width<=0.9*2*hr&&tr.height<=hr&&Math.abs((tr.left+tr.right)/2-(sr0.left+sr0.right)/2)<=4&&Math.abs((tr.top+tr.bottom)/2-(sr0.top+sr0.bottom)/2)<=4;}
    var treeo=[].slice.call(d.querySelectorAll('.ko-svgtree g.ko-sr,.ko-svgtree g.ko-sn')).map(function(g){var rc=g.querySelector('rect:not(.ko-halo):not(.ko-newring)');
      return {n:g.getAttribute('data-node'),b:g.getAttribute('data-base'),x:rc?parseFloat(rc.getAttribute('x')):null};});
    var tl=[].slice.call(d.querySelectorAll('.ko-ch,.ko-th,.ko-agt,.ko-kvt')),dcol=getComputedStyle(d).color;
    var ttlo={n:tl.length,ok:tl.filter(function(e){var c=getComputedStyle(e);return e.hasAttribute('data-acc')&&c.textTransform==='uppercase'&&c.color!==dcol;}).length};
    var icoo=[].slice.call(d.querySelectorAll('.ko-svgtree g.ko-sn')).filter(function(g){var xs=[].slice.call(g.querySelectorAll('g.ko-ic text')).map(function(t){return parseFloat(t.getAttribute('x'));});
      for(var i=1;i<xs.length;i++)if(!(xs[i]>xs[i-1]))return true;return false;}).length;
    var ocd=d.querySelector('.ko-cc.ko-oc'),occo={border:!!ocd&&parseFloat(getComputedStyle(ocd).borderTopWidth)>0,rows:d.querySelectorAll('.ko-ocrow').length,
      empty:[].slice.call(d.querySelectorAll('.ko-ocv')).filter(function(v){return !(v.textContent||'').trim()&&!v.querySelector('.ko-na');}).length};
    var res={ring:ringo,tree:treeo,cn:d.querySelectorAll('.ko-svgtree path.ko-cn').length,ttl:ttlo,ico:icoo,occ:occo,run:d.getAttribute('data-run')||'',h:Math.round(d.getBoundingClientRect().height),agp:agpo,kpi:kpi,ic:!!f0&&f0.classList.contains('ko-ic'),absentfull:af,
      svgclip:clip(),tmclip:tmc(),svgclip0:svgclip0,tmclip0:tmclip0,factcut:fc,facth:ft?Math.round(ft.getBoundingClientRect().height):0,
      icons:icn,legend:!!d.querySelector('.ko-glg'),meas:d.querySelectorAll('.ko-mr').length,tickov:tick(),tickov0:tickov0,
      factrows:[].slice.call(d.querySelectorAll('.ko-facts th')).map(function(th){return th.textContent||'';}),
      factdash:((ft?(ft.textContent||''):'').match(/=—/g)||[]).length};
    var hsv=d.querySelector('.ko-hero svg.ko-tl');
    if(hsv)res.fused={ticks:hsv.querySelectorAll('text.ko-tk').length,names:hsv.querySelectorAll('text.ko-sn').length,legend:hsv.querySelectorAll('g.ko-lg g.ko-li').length};
    var cks=[];for(var k=1;k<=Math.min(mx,12);k++)cks.push(k);if(mx>12)cks.push(mx);
    res.cfg=cks.map(function(k){setv(k);var t=null;[].slice.call(d.querySelectorAll('.ko-facts tr')).forEach(function(tr){var th=tr.querySelector('th');
      if(th&&(th.textContent||'')==='config'){var td=tr.querySelector('td');t=td?(td.textContent||''):null;}});return {k:k,t:t};});
    setv(parseInt(old,10)||0);
    return res;});
  return o;}
var of=window.fetch;window.fetch=function(u,x){var b=null;try{b=JSON.parse(x.body);}catch(e){}
  if(b){try{b.perfx=facts();}catch(e){b.perfx={error:String(e)};}x=Object.assign({},x,{body:JSON.stringify(b)});}
  return of.call(window,u,x);};})();</script>"""


def _page_edit(css='', js=''):
    lay = _LAYOUT_JS.replace('%CFG%', json.dumps(PERF_CFG))
    style = f'<style>{css}</style>' if css else ''
    # a mutation script runs 100 ms after load, before the probe's 300 ms POST
    mut = f'<script>setTimeout(function(){{{js}}},100);</script>' if js else ''
    return lambda page: page.replace('</body>', style + lay + _PERF_JS + mut + '</body>', 1)


def check(snapshot, workdir, name, css='', js=''):
    """Render `snapshot` (a snapshot.json path or dict) at 1600 px and return the six facts plus extents.
    Raises RuntimeError when Chrome returned nothing, the page raised, or a probe script failed."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    if isinstance(snapshot, dict):
        path = workdir / f'{name}-snapshot.json'
        path.write_text(json.dumps(snapshot), encoding='utf-8')
    else:
        path = Path(snapshot)
    o = hs.dom_probe(path, workdir / name, width=W, page_edit=_page_edit(css, js))
    if o is None:
        raise RuntimeError(f'{name}: dom_probe returned nothing')
    if o.get('errors'):
        raise RuntimeError(f'{name}: page errors {o["errors"]}')
    lay, px = o.get('layout'), o.get('perfx')
    if not isinstance(lay, dict) or 'error' in lay:
        raise RuntimeError(f'{name}: layout script {lay}')
    if not isinstance(px, dict) or 'error' in px:
        raise RuntimeError(f'{name}: perf script {px}')
    res = {k: lay[k] for k in ('hover', 'hscroll', 'clip', 'overlap')}
    res['shown'] = lay['shown']
    res['spill'] = px['spill']
    res['svg_overlap'] = px['svg_overlap']
    for k in ('sperf_top', 'sperf_bottom', 'flow_top', 'flow_bottom', 'lane', 'wf_lane', 'running', 'labels', 'titles',
              'krows', 'kwhy', 'wftext', 'krunstext', 'koviews', 'ktext', 'notcap', 'temp_shown',
              'kosvg', 'kosweep', 'koring', 'kosvgruns', 'kosweepruns', 'kosweepbest', 'kosweepbestruns', 'kosweepbestgroups', 'kosvgroot', 'korunsums', 'wffull', 'kodash', 'kostep', 'kolay'):
        res[k] = px[k]
    res['trust'] = px['trust']
    res['cv'] = px['cv']
    res['cv_overlap'] = px['cv_overlap']
    res['cv_bottom'] = px['cv_bottom']
    res['probe'] = o
    return res


def trust_line(name, trust):
    """`PERFLAYOUT-TRUST <name> bad= warn= outline_ok= badge_ok= reason_vis= legend=`; `trust` None or empty prints zeros."""
    t = trust or {}
    f = ' '.join(f'{k}={t.get(k) or 0}' for k in ('bad', 'warn', 'outline_ok', 'badge_ok', 'reason_vis', 'legend'))
    return f'PERFLAYOUT-TRUST {name} {f}'


def places_str(trust, names):
    """`name=bad/warn` for each of `names` in order (a place with no mark is 0/0)."""
    p = (trust or {}).get('places') or {}
    return ' '.join(f'{n}={(p.get(n) or [0, 0])[0]}/{(p.get(n) or [0, 0])[1]}' for n in names)


def line(name, r):
    return (f'PERFLAYOUT {name} hover={r["hover"]} hscroll={r["hscroll"]} clip={r["clip"]} overlap={r["overlap"]} '
            f'spill={r["spill"]} svg_overlap={r["svg_overlap"]} sperf_top={r["sperf_top"]} '
            f'sperf_bottom={r["sperf_bottom"]} flow_top={r["flow_top"]} flow_bottom={r["flow_bottom"]}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--snapshot')
    src.add_argument('--url')
    ap.add_argument('--name', default='perf')
    ap.add_argument('--out', default='.laiath/tmp/perf_layout')
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.url:
        base = a.url if a.url.endswith('/') else a.url + '/'
        with urllib.request.urlopen(base + 'api/state', timeout=30) as resp:
            snap = resp.read().decode('utf-8')
        path = out / f'{a.name}-state.json'
        path.write_text(snap, encoding='utf-8')
    else:
        path = Path(a.snapshot)
    r = check(path, out, a.name)
    print(line(a.name, r))
    print(trust_line(a.name, r.get('trust')))
    print(f'PERFLAYOUT-SENSE {a.name} temp_shown={r["temp_shown"]}')
    return 0 if all(r[k] == 0 for k in FACTS) else 1


if __name__ == '__main__':
    sys.exit(main())
