# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Epic section, LLM decode card and local cost card in real Chrome, with layout checks (V06; R3, R4, R7, R8, R10-R13).

`test_epicshots_e2e` runs eight shots. Each shot is: harness_sim run -> `server.State.collect_once` snapshot ->
`render_static.py` page -> DOM and layout facts through `harness_sim.dom_probe` (seeded Chrome profile, width 1280, the
shared `_LAYOUT_JS` page_edit) -> asserts -> `EPICSHOT <name> ...` line -> PNG through the chrome-headless-shot skill
(`shot.py`; this file never starts Chrome itself) -> `SHOT <name> bytes=<n> path=<png>` line. PNGs land in env
`EPIC_SHOTS_OUT` (default: the pytest tmp dir). Every EPICSHOT line is printed only after its layout facts hover, hscroll,
clip and overlap are asserted 0. Two mutation controls (an overwide epic table, a narrowed LLM card) prove `_LAYOUT_JS`
reports hscroll and wrapped card text when they happen (`EPICSHOT-CONTROL` lines).

Bounds: eight shots, one `shot.py` and one `render_static.py` per shot (`subprocess.run(..., timeout=120)`), ten
`dom_probe` calls (each bounded by its own 90 s timeout and two attempts); no loop spawns anything else.
"""
import json
import math
import os
import socket
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import harness_sim as hs  # noqa: E402
import llm_backend  # noqa: E402
import mergeflow_fixtures as mfx  # noqa: E402
import server  # noqa: E402

RENDER = HERE.parent / 'scripts' / 'render_static.py'
SHOT_PY = (Path(os.environ['LAIATH_HEADLESS_SHOT']) / 'shot.py' if os.environ.get('LAIATH_HEADLESS_SHOT')
           else Path('LAIATH_HEADLESS_SHOT-unset') / 'shot.py')  # opt-in: unset -> missing -> tests skip
W = 1280

# Injected before PROBE_JS: the probe's own POST (300 ms) is wrapped so that, right before it is sent, the layout facts
# of CFG.root ride along as `layout` (pattern of test_harness_monitor_llmshots._ANCHOR_JS). Facts (plan C-SHOT):
# hover = horizontal overflow of the root or the document; hscroll = root + descendants with computed overflow-x
# auto/scroll that scroll sideways; clip = td/th/.cv/small/.cl with scrollWidth > clientWidth that clip or ellipsise;
# overlap = intersecting pairs inside one CFG.groups list; rowh = distinct offsetHeight of the epic data rows;
# cardinfo = per card label, value, small, title, offsetTop, offsetHeight and `lines` (line boxes of the card's .cv own
# text and of each <small>, each measured on its own, so a deliberate block-level second <small> is a second piece).
_LAYOUT_JS = r"""<script>(function(){var CFG=%CFG%;
function all(sel,r){return [].slice.call((r||document).querySelectorAll(sel));}
function txt(e){return e?(e.textContent||'').replace(/\s+/g,' ').trim():'';}
function vis(e){var r=e.getBoundingClientRect();return r.width>0&&r.height>0;}
function lineCount(rects){var rs=rects.filter(function(r){return r.width>0&&r.height>0;}).sort(function(a,b){return a.top-b.top;}),n=0,bot=-1e9;
  rs.forEach(function(r){if(r.top>=bot-2){n++;bot=r.bottom;}else if(r.bottom>bot){bot=r.bottom;}});return n;}
function textLines(node){var g=document.createRange();g.selectNodeContents(node);return lineCount([].slice.call(g.getClientRects()));}
function pieces(cv){return [].filter.call(cv.childNodes,function(n){return (n.nodeType===3&&n.textContent.trim())||(n.nodeType===1&&n.tagName==='SMALL');});}
function ownText(cv){return [].filter.call(cv.childNodes,function(n){return n.nodeType===3;}).map(function(n){return n.textContent;}).join('').trim();}
function bg(e){return e?getComputedStyle(e).backgroundColor.replace(/\s+/g,''):'';}
function layout(){
  var root=document.querySelector(CFG.root);if(!root)return {error:'no root '+CFG.root};
  var L={},de=document.documentElement;
  L.bottom=root.getBoundingClientRect().bottom+window.scrollY;
  L.shown=(getComputedStyle(root).display!=='none'&&root.offsetHeight>0)?1:0;
  L.hover=(root.scrollWidth>root.clientWidth+1||de.scrollWidth>window.innerWidth+1)?1:0;
  L.hscroll=[root].concat(all('*',root)).filter(function(e){var o=getComputedStyle(e).overflowX;return (o==='auto'||o==='scroll')&&e.scrollWidth>e.clientWidth+1;}).length;
  L.clip=all('td,th,.cv,small,.cl',root).filter(function(e){var s=getComputedStyle(e);return e.scrollWidth>e.clientWidth+1&&(s.overflowX!=='visible'||s.textOverflow==='ellipsis');}).length;
  var ov=0;(CFG.groups||[]).forEach(function(g){var els=[];g.forEach(function(sel){all(sel).forEach(function(e){if(vis(e)&&els.indexOf(e)<0)els.push(e);});});
    for(var i=0;i<els.length;i++)for(var j=i+1;j<els.length;j++){var a=els[i].getBoundingClientRect(),b=els[j].getBoundingClientRect();
      if(Math.min(a.right,b.right)-Math.max(a.left,b.left)>1&&Math.min(a.bottom,b.bottom)-Math.max(a.top,b.top)>1)ov++;}});
  L.overlap=ov;
  if(CFG.epic){
    var t=document.getElementById('t-epic');
    var rows=all('table tr',t).filter(function(r){return !r.querySelector('th')&&!/\b(detail|sub|total)\b/.test(r.className);});
    var hs={};rows.forEach(function(r){hs[r.offsetHeight]=1;});
    var st=txt(document.getElementById('epic-src'));
    L.src=st.indexOf('sessions from: scope roadmap')===0?'roadmap':(st.indexOf('sessions from: epic')===0?'epic':st);
    L.merged=txt(document.getElementById('epic-merged'));
    L.rows=rows.length;
    L.cur=rows.filter(function(r){return r.classList.contains('cur');}).length;
    L.nreq=rows.filter(function(r){return r.classList.contains('nreq');}).length;
    L.rowh=Object.keys(hs).length;
    var cr=rows.filter(function(r){return r.classList.contains('cur');})[0],pr=rows.filter(function(r){return !r.classList.contains('cur');})[0];
    L.curbg=bg(cr&&cr.querySelector('td'));L.plainbg=bg(pr&&pr.querySelector('td'));
    L.text=txt(t);
  }
  if(CFG.cards){
    L.cardinfo=all(CFG.cards).map(function(c){var lb=c.querySelector('.cl'),cv=c.querySelector('.cv'),sm=cv?cv.querySelector('small'):null,lines=1;
      if(cv)pieces(cv).forEach(function(p){lines=Math.max(lines,textLines(p));});
      return {label:txt(lb),value:cv?ownText(cv):'',small:txt(sm),title:c.getAttribute('title')||'',cls:c.className,top:c.offsetTop,h:c.offsetHeight,lines:lines};});
  }
  return L;}
var of=window.fetch;window.fetch=function(u,o){var b=null;try{b=JSON.parse(o.body);}catch(e){}
  if(b){try{b.layout=layout();}catch(e){b.layout={error:String(e)};}o=Object.assign({},o,{body:JSON.stringify(b)});}
  return of.call(window,u,o);};})();</script>"""

EPIC_GROUP = ['#s-epic > h2', '#leg-epic', '#epic-src', '#epic-merged', '#t-epic > .tw']
EPIC_CFG = {'root': '#s-epic', 'epic': True, 'groups': [EPIC_GROUP]}
LLM_CFG = {'root': '#llm', 'cards': '#llm .card.sm',
           'groups': [['#llm .llmid', '#llm .legend', '#llm .card.sm', '#llm table']]}
HDR_CFG = {'root': '#hdr .cards', 'cards': '#hdr .cards > .card', 'groups': [['#hdr .cards > .card']]}
LAYOUT_TAIL = 'hover=0 hscroll=0 clip=0 overlap=0'


def _check(cond, what):
    if not cond:
        print('FAIL ' + what, flush=True)
        pytest.fail(what)


def _page_edit(cfg, css=''):
    js = _LAYOUT_JS.replace('%CFG%', json.dumps(cfg))
    extra = f'<style>{css}</style>' if css else ''
    return lambda page: page.replace('</body>', extra + js + '</body>', 1)


def _collect(sim, out):
    """Flush the sim, collect once through server.State (as llmshots does) -> (snapshot path, snapshot dict)."""
    sim.flush()
    out.mkdir(parents=True, exist_ok=True)
    llm_backend._PREV.clear()
    state = server.State(server.parse_args(['--out', str(out), '--port', '0', '--host', '127.0.0.1', *sim.args()]))
    state.collect_once()
    path = out / 'snapshot.json'
    return path, json.loads(path.read_text(encoding='utf-8'))


def _render(snap_path, static):
    r = subprocess.run([sys.executable, str(RENDER), '--snapshot', str(snap_path), '--out', str(static)],
                       capture_output=True, text=True, timeout=120)
    _check(r.returncode == 0, f'render_static exit {r.returncode}: {r.stderr.strip()[-200:]}')


def _probe(name, snap_path, workdir, cfg, css=''):
    """dom_probe at 1280 px with the layout script -> (probe dict, layout dict); only the root being shown is asserted."""
    o = hs.dom_probe(snap_path, workdir, width=W, page_edit=_page_edit(cfg, css))
    _check(o is not None, f'{name}: dom_probe returned nothing')
    _check(not o.get('errors'), f'{name}: page errors {o.get("errors")}')
    lay = o.get('layout')
    _check(isinstance(lay, dict) and 'error' not in lay, f'{name}: layout script {lay}')
    _check(lay['shown'] == 1, f'{name}: {cfg["root"]} not shown')
    return o, lay


def _layout_clean(name, lay):
    for k in ('hover', 'hscroll', 'clip', 'overlap'):
        _check(lay[k] == 0, f'{name}: layout {k}={lay[k]} (hover={lay["hover"]} hscroll={lay["hscroll"]} '
                            f'clip={lay["clip"]} overlap={lay["overlap"]})')


def _shot(name, url, out_root, bottom, floor=0):
    """Shot at the page top (no hash), tall enough for the whole section root: H = min(4000, ceil(bottom) + 40), where
    `bottom` is the root's bottom edge in document coordinates; `floor` keeps the earlier height of the two page-top shots."""
    bottom = int(math.ceil(bottom))
    _check(bottom + 40 <= 4000, f'{name}: section bottom {bottom} + 40 exceeds the 4000 px frame cap')
    height = min(4000, max(floor, bottom + 40))
    if not SHOT_PY.is_file():
        pytest.skip('SKIP: LAIATH_HEADLESS_SHOT not set (headless screenshot helper missing)')
    png = out_root / f'{name}.png'
    r = subprocess.run([sys.executable, str(SHOT_PY), url, str(png), '--size', f'{W},{height}'],
                       capture_output=True, text=True, timeout=120)
    _check(r.returncode == 0, f'{name}: shot.py exit {r.returncode}: {r.stderr.strip()[-200:]}')
    size = png.stat().st_size if png.is_file() else 0
    _check(size > 10000, f'{name}: shot {png} only {size} bytes')
    print(f'SHOT {name} bytes={size} path={png.as_posix()} frame_h={height} bottom={bottom}', flush=True)


def _jsnum(v):
    f = float(v)
    return str(int(f)) if f == int(f) else repr(f)


def _epic_shot(name, sim, work, out_root, src, cur, nreq, extra=None, floor=0, flow=False):
    """One epic-section shot: collect, render, probe, assert the section facts and layout, print, screenshot.
    `extra(snapshot, probe, layout)` adds shot specific asserts. -> (snapshot, probe, layout)"""
    snap_path, snap = _collect(sim, work / name)
    e = snap['epic']
    _check(e['present'] and e['source'] == ('epic' if src == 'epic' else 'scope-roadmap'),
           f'{name}: snapshot epic source {e["source"]}')
    _check(len(e['rows']) == 8, f'{name}: snapshot rows {len(e["rows"])}')
    static = work / name / 'static' / 'index.html'
    _render(snap_path, static)
    o, lay = _probe(name, snap_path, work / name / 'probe', EPIC_CFG)
    _check(lay['src'] == src, f'{name}: source line {lay["src"]!r}')
    _check(lay['rows'] == 8, f'{name}: table rows {lay["rows"]}')
    _check(lay['cur'] == cur and lay['nreq'] == nreq, f'{name}: cur={lay["cur"]} nreq={lay["nreq"]}, want {cur}/{nreq}')
    _check(lay['rowh'] == 1, f'{name}: rowh={lay["rowh"]} (a status or stage cell wraps)')
    if cur:
        _check(lay['curbg'] != lay['plainbg'], f'{name}: current row background {lay["curbg"]} == plain {lay["plainbg"]}')
        _check(lay['curbg'].startswith('rgb') and lay['plainbg'].startswith('rgb'), f'{name}: bg {lay["curbg"]} {lay["plainbg"]}')
    if extra:
        extra(snap, o, lay)
    _layout_clean(name, lay)
    if flow:
        nodes = {n['id']: n.get('state') for n in snap['flow']['nodes']}
        dom = {k: str(o['flow'].get(k, '')).split() for k in ('gguf', 'scope')}
        _check(nodes.get('gguf') == 'done' and nodes.get('scope') == 'done' and 'done' in dom['gguf'] and 'done' in dom['scope'],
               f'{name}: flow gguf={nodes.get("gguf")}/{dom["gguf"]} scope={nodes.get("scope")}/{dom["scope"]}')
        miss = [p for p in snap['problems'] if p.get('kind') == 'scope-missing-at-plan']
        _check(not miss, f'{name}: scope-missing-at-plan rows {miss}')
        print(f'EPICSHOT {name} shown=1 gguf=done scope=done scope_missing=0 src={lay["src"]} cur={lay["cur"]} {LAYOUT_TAIL}',
              flush=True)
    else:
        bgs = f' cur_bg={lay["curbg"]} plain_bg={lay["plainbg"]}' if cur else ''
        print(f'EPICSHOT {name} shown=1 src={lay["src"]} rows={lay["rows"]} cur={lay["cur"]} nreq={lay["nreq"]}{bgs} '
              f'rowh={lay["rowh"]} {LAYOUT_TAIL}', flush=True)
    _shot(name, static.resolve().as_uri(), out_root, lay['bottom'], floor)
    return snap, o, lay


def _card_asserts(name, snap, lay, e2e):
    rq = snap['llm']['requests']
    cards = lay['cardinfo']
    _check(len(cards) == 5, f'{name}: {len(cards)} request cards {[c["label"] for c in cards]}')
    want = 'output tok/s' if e2e else 'decode tok/s'
    dec = [c for c in cards if c['label'] == want]
    _check(len(dec) == 1, f'{name}: cards {[c["label"] for c in cards]} lack {want!r}')
    dec = dec[0]
    run, p50 = rq['decode_tps_run'], rq['decode_tps_p50']
    _check(abs(run - p50) > 0.05, f'{name}: fixture run {run} == p50 {p50} cannot tell the two apart')
    _check(abs(float(dec['value'].replace(',', '')) - run) < 0.051, f'{name}: decode card value {dec["value"]!r} != run {run}')
    small = f'whole run{" (end-to-end)" if e2e else ""}, per-request p50 {p50:.1f}'
    _check(dec['small'] == small, f'{name}: decode card small {dec["small"]!r} != {small!r}')
    prefix = 'whole run = total output tokens / total request time' if e2e else 'whole run = total decode tokens / total decode time'
    _check(dec['title'].startswith(prefix), f'{name}: decode card title {dec["title"]!r}')
    _check(len({c['top'] for c in cards}) == 1, f'{name}: cards wrap onto rows, offsetTop {[c["top"] for c in cards]}')
    bad = [(c['label'], c['lines']) for c in cards if c['lines'] != 1]
    _check(not bad, f'{name}: card text wraps (line boxes) {bad}')
    return dec['value'], f'{p50:.1f}'


def _llm_shot(name, snap_path, snap, work, out_root, e2e):
    static = work / name / 'static' / 'index.html'
    _render(snap_path, static)
    o, lay = _probe(name, snap_path, work / name / 'probe', LLM_CFG)
    value, p50 = _card_asserts(name, snap, lay, e2e)
    _layout_clean(name, lay)
    if e2e:
        print(f'EPICSHOT {name} shown=1 label=output value={value} p50={p50} cards=5 tops=1 lines=1 title=1 {LAYOUT_TAIL}',
              flush=True)
    else:
        cost = (o.get('cards') or {}).get('cost') or ''
        _check('/ $' in cost, f'{name}: cloud header cost card lost its limit: {cost!r}')
        print(f'EPICSHOT {name} shown=1 value={value} p50={p50} cards=5 tops=1 lines=1 title=1 climit=1 {LAYOUT_TAIL}',
              flush=True)
    _shot(name, static.resolve().as_uri(), out_root, lay['bottom'])


def test_epicshots_e2e(tmp_path):
    print('')
    if not hs.CHROME.exists():
        print('SKIP: Chrome not installed', flush=True)
        pytest.skip('SKIP: Chrome not installed')
    if not SHOT_PY.is_file():
        print('SKIP: chrome-headless-shot skill missing', flush=True)
        pytest.skip('SKIP: chrome-headless-shot skill missing')
    out_root = Path(os.environ.get('EPIC_SHOTS_OUT') or (tmp_path / 'shots'))
    out_root.mkdir(parents=True, exist_ok=True)
    work = tmp_path / 'work'
    done = 0

    # 1 roadmap-only: scope.json only (build 86), no epic, no record
    sim = mfx.epic_sim(work / 'sim-roadmap-only', create=False, merged=False)
    _, o, lay = _epic_shot('roadmap-only', sim, work, out_root, 'roadmap', 0, 0,
                           extra=lambda s, o, lay: _check(lay['merged'] == '', f'roadmap-only: merged line {lay["merged"]!r}'))
    done += 1

    # mutation control: an overwide epic table must be reported (hscroll, the .tw box scrolls sideways)
    snap_path = work / 'roadmap-only' / 'snapshot.json'
    _, ctl = _probe('control-epic', snap_path, work / 'control-epic' / 'probe', EPIC_CFG, css='#t-epic table{min-width:3000px}')
    print(f'EPICSHOT-CONTROL overwide-table hscroll={ctl["hscroll"]} hover={ctl["hover"]}', flush=True)
    _check(ctl['hscroll'] >= 1, f'control: overwide epic table not reported, hscroll={ctl["hscroll"]} hover={ctl["hover"]}')

    # 2 roadmap-merged: + session-merge.json from the real epic.cmd_merge; 240-char quote, 160-char reason
    def long_text(snap, o, lay):
        _check(mfx.LONG_QUOTE in lay['text'] and mfx.LONG_REASON in lay['text'], 'roadmap-merged: long quote/reason not in the table')
        _check('1 of 8' in lay['merged'], f'roadmap-merged: merged line {lay["merged"]!r}')
    sim = mfx.epic_sim(work / 'sim-roadmap-merged', create=False, merged=True, long_text=True)
    _epic_shot('roadmap-merged', sim, work, out_root, 'roadmap', 1, 7, extra=long_text)
    done += 1

    # 3 epic-merged: make_epic4 + merge, parent bound
    sim = mfx.epic_sim(work / 'sim-epic-merged', create=True, merged=True)
    _epic_shot('epic-merged', sim, work, out_root, 'epic', 1, 7,
               extra=lambda s, o, lay: _check('1 of 8' in lay['merged'], f'epic-merged: merged line {lay["merged"]!r}'))
    done += 1

    # 4 epic-focus: interactive epic, the S1-quality child bound, no record
    def focus(snap, o, lay):
        cur = [r for r in snap['epic']['rows'] if r['current']]
        _check(len(cur) == 1 and (cur[0]['stage'], cur[0]['session']) == ('S1', 'quality'), f'epic-focus: current rows {cur}')
        _check(lay['merged'] == '', f'epic-focus: merged line {lay["merged"]!r}')
    sim = mfx.epic_sim(work / 'sim-epic-focus', create=True, merged=False, bound='child')
    _epic_shot('epic-focus', sim, work, out_root, 'epic', 1, 0, extra=focus)
    done += 1

    # 5 combined-flow: the build-87 run bound to the parent (C-FLOW)
    sim = mfx.s22(work / 'sim-combined', 'parent')
    _epic_shot('combined-flow', sim, work, out_root, 'epic', 1, 7, floor=1500, flow=True)
    done += 1

    # 6, 7 llm-decode-card (ttft basis) and llm-decode-card-e2e: the same collected cloud snapshot, the second rewritten
    sim = hs.llm_cloud(work / 'sim-cloud')
    cloud_path, cloud = _collect(sim, work / 'llm-decode-card')
    rq = cloud['llm']['requests']
    _check(rq.get('ttft_p50_ms') is not None and rq.get('decode_basis') != 'e2e', f'cloud fixture requests {rq}')
    _llm_shot('llm-decode-card', cloud_path, cloud, work, out_root, e2e=False)
    done += 1

    # mutation control: narrow cards with wrapping text must be reported (lines > 1)
    _, ctl = _probe('control-llm', cloud_path, work / 'control-llm' / 'probe', LLM_CFG,
                    css='#llm .card.sm{max-width:70px;min-width:0} .card .cv{white-space:normal}')
    wraps = max(c['lines'] for c in ctl['cardinfo'])
    print(f'EPICSHOT-CONTROL narrow-cards max_lines={wraps}', flush=True)
    _check(wraps >= 2, f'control: wrapped card text not reported, max lines {wraps}')

    e2e = deepcopy(cloud)
    e2e['llm']['requests']['decode_basis'] = 'e2e'  # ttft_p50_ms kept: the row of five cards is the widest case
    e2e_path = work / 'llm-decode-card-e2e' / 'snapshot.json'
    e2e_path.parent.mkdir(parents=True, exist_ok=True)
    e2e_path.write_text(json.dumps(e2e), encoding='utf-8')
    _llm_shot('llm-decode-card-e2e', e2e_path, e2e, work, out_root, e2e=True)
    done += 1

    # 8 local-cost-card: local backend, nothing listens on the url; the cost card has no limit
    s = socket.socket()
    s.bind(('127.0.0.1', 0))
    closed_url = f'http://127.0.0.1:{s.getsockname()[1]}'
    s.close()
    name = 'local-cost-card'
    sim = hs.llm_local(work / 'sim-local', closed_url)
    snap_path, snap = _collect(sim, work / name)
    _check(snap['header']['cost_limit_usd'] is None, f'{name}: header.cost_limit_usd {snap["header"]["cost_limit_usd"]!r}')
    static = work / name / 'static' / 'index.html'
    _render(snap_path, static)
    o, lay = _probe(name, snap_path, work / name / 'probe', HDR_CFG)
    by = {c['label']: c for c in lay['cardinfo']}
    _check('elapsed' in by and 'cost' in by, f'{name}: header cards {list(by)}')
    cost_txt = (o.get('cards') or {}).get('cost') or ''
    _check('/ $' not in cost_txt, f'{name}: cost card still shows a limit: {cost_txt!r}')
    _check('bad' not in by['cost']['cls'].split(), f'{name}: cost card class {by["cost"]["cls"]!r}')
    want = f'/ {_jsnum(snap["header"]["timeout_h"])}h'
    _check(by['elapsed']['small'] == want, f'{name}: elapsed small {by["elapsed"]["small"]!r} != {want!r}')
    two = [by['elapsed'], by['cost']]
    _check(len({c['top'] for c in two}) == 1, f'{name}: elapsed and cost cards on different rows {[c["top"] for c in two]}')
    _check(all(c['lines'] == 1 for c in two), f'{name}: card text wraps {[(c["label"], c["lines"]) for c in two]}')
    _layout_clean(name, lay)
    print(f'EPICSHOT {name} shown=1 climit=0 tlimit=1 htops=1 {LAYOUT_TAIL}', flush=True)
    _shot(name, static.resolve().as_uri(), out_root, lay['bottom'], 700)
    done += 1

    _check(done == 8, f'{done} shots done')
    print(f'EPICSHOTS-DONE {done}', flush=True)
