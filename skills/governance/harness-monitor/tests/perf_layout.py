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
  var wf=document.querySelector('#perf-workflow');o.wftext=wf?(wf.textContent||'').trim():'';
  var live=document.querySelector('#perf-live');
  o.notcap=live&&(live.textContent||'').indexOf('not captured (')>=0?1:0;
  var tp=document.querySelector('#perf-live .pf-temp');
  o.temp_shown=tp&&/^-?[0-9.]+ C/.test((tp.textContent||'').trim())?1:0;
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
              'krows', 'kwhy', 'wftext', 'ktext', 'notcap', 'temp_shown'):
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
