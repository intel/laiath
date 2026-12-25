# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""L51 (WP31b): external pool, entry router, hands-on badges and panel on the flow page (D43 / D43a).

Snapshots come from a harness_sim run and are edited (items, entry edges, removed nodes) before render_static embeds them;
a node stub walks the rendered svg."""
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402
import test_harness_monitor_page as tp  # noqa: E402
import test_harness_monitor_position as tpos  # noqa: E402
import test_harness_monitor_xgroup as tx  # noqa: E402

FLOW = json.loads((hs.SERVER.parent / 'flow.json').read_text(encoding='utf-8'))
STAGE_IDS = [n['id'] for n in FLOW['nodes'] if not n.get('external')]

_DRIVER = tp._STUB[:tp._STUB.index('function walk')].replace(
    "vm.runInNewContext(js,{document", "const win={};const ctx={document").replace(
    "window:{},", "window:win,").replace(
    "setInterval:()=>0,Date,JSON,Math,Number,String,isNaN,Object});",
    "setInterval:()=>0,Date,JSON,Math,Number,String,isNaN,Object};\n"
    "vm.runInNewContext(js.replace('window.__monitor={','window.__monitor={renderFlow:renderFlow,'),ctx);") + r"""
function walk(n,f){f(n);n.children.forEach(c=>walk(c,f));}
function dump(){
 const svg=ids.flowwrap.children[0],o={boxes:[],frames:[],glabels:[],entries:[],elabels:[],talk:[],badges:[],texts:[],mtexts:[],captionY:null,legend:'',details:null};
 walk(svg,n=>{
  const c=n.attrs['class']||'';
  if(n.tag==='rect'&&/gframe/.test(c))o.frames.push(c);
  if(n.tag==='text'&&c==='glabel')o.glabels.push(n.textContent);
  if(n.tag==='text'&&c==='glabel'&&n.textContent==='main routes every step')o.captionY=+n.attrs.y;
  if(n.tag==='text'&&!c)o.texts.push(n.textContent);
  if(n.tag==='path'&&/\bentry\b/.test(c))o.entries.push({d:n.attrs.d,cls:c,title:n.children[0].textContent,marker:n.attrs['marker-end']});
  n.children.forEach((x,i)=>{if(x.tag==='rect'&&x.attrs['class']==='elbg'){const t=n.children[i+1];if(t)o.elabels.push({text:t.textContent,style:t.attrs.style});}});
  if(n.tag==='line'&&n.children[0]&&/^talk:/.test(n.children[0].textContent))o.talk.push({cls:c,title:n.children[0].textContent});
  if(n.tag==='g'&&c==='hbadge'){const t=n.children.find(x=>x.tag==='title');o.badges.push({text:n.children.find(x=>x.tag==='text').textContent,title:t.textContent});}
  if(n.tag==='g'&&/^n-/.test(c)){
   const m=n.attrs.transform.match(/translate\(([-\d.]+),([-\d.]+)\)/),r=n.children.find(x=>x.tag==='rect'),t=n.children.find(x=>x.tag==='title').textContent;
   if(c==='n-ext'&&/^(Click for the list: )?Main:/.test(t))o.mtexts=n.children.filter(x=>x.tag==='text').map(x=>+x.attrs.y);
   o.boxes.push({cls:c,title:t,id:c==='n-ext'?(/^(Click for the list: )?Main:/.test(t)?'main_agent':'end_user'):t.split(' ')[0],x:+m[1],y:+m[2],w:+r.attrs.width,h:+r.attrs.height,click:!!n.onclick});}
 });
 const lg=ids.flowwrap.children.find(c=>c.className==='legend');o.legend=lg?lg.textContent:'';
 const d=ids.flowwrap.children.find(c=>c.tag==='details');
 if(d){const rows=[];walk(d,n=>{if(n.tag==='tr'&&n.children[0]&&n.children[0].tag==='td')rows.push({title:n.title,cells:n.children.map(x=>x.textContent),cls:n.className});});
  const th=[];walk(d,n=>{if(n.tag==='th')th.push({text:n.textContent,title:n.title});});
 o.details={id:d.id,open:d.open,summary:d.children[0].textContent,rows,th,line:(d.children.find(x=>x.tag==='div')||{textContent:null}).textContent};}
 return o;
}
function findMain(){let g=null;walk(ids.flowwrap.children[0],n=>{if(n.tag==='g'&&n.onclick&&/^(Click for the list: )?Main:/.test(n.children.find(x=>x.tag==='title').textContent))g=n;});return g;}
function findBadge(){let g=null;walk(ids.flowwrap.children[0],n=>{if(n.tag==='g'&&n.attrs['class']==='hbadge'&&!g)g=n;});return g;}
const out={first:dump()},S=JSON.parse(snap);
if(out.first.details){
 findMain().onclick();out.afterMainClick=dump().details.open;       // closed -> open
 win.__monitor.renderFlow(S);out.afterRerender=dump().details.open;  // open state survives the periodic re-render
 findMain().onclick();out.afterSecondClick=dump().details.open;     // toggled closed
 win.__monitor.renderFlow(S);out.afterRerender2=dump().details.open;
 const b=findBadge();if(b){b.onclick();out.afterBadge=dump().details.open;}
}
console.log(JSON.stringify(out));
"""


def _base(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    _p, snap = tpos._snap(sim, tmp_path)
    snap['flow']['edges'] = [e for e in snap['flow']['edges'] if e['kind'] != 'entry']  # WP36: drop the count-0 into_current entry; tests add their own
    return snap


def _item(t, node, call='laiath/crates/laiath-api/src/handlers/chat.rs', tool='Read', cls='source read', denied=False, why='x'):
    return dict(t=t, node=node, tool=tool, **{'class': cls}, call=call, denied=denied, why=why)


def _entry(to, st='idle', count=1, by_user=1, into_current=False, current=False):
    return dict(**{'from': 'main_agent'}, to=to, kind='entry', label='', state=st, count=count, by_user=by_user, current=current, into_current=into_current)


def _render(snap, tmp_path, name='p'):
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    sp = tmp_path / (name + '.json')
    sp.write_text(json.dumps(snap), encoding='utf-8')
    page = tmp_path / (name + '.html')
    subprocess.run([sys.executable, str(hs.SERVER.parent / 'render_static.py'), '--snapshot', str(sp), '--out', str(page)],
                   check=True, timeout=60)
    r = subprocess.run([node, '-e', _DRIVER, str(page)], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _nodes(snap):
    return {n['id']: n for n in snap['flow']['nodes']}


def _hms(t):
    return time.strftime('%H:%M:%S', time.localtime(t))


def test_pool_frame_and_captions(tmp_path):
    d = _render(_base(tmp_path), tmp_path)['first']
    ext = [c for c in d['frames'] if 'ext' in c.split()]
    assert ext == ['gframe ext'] and all(' on' not in c for c in ext)
    assert 'outside the flow' in d['glabels'] and 'main routes every step' in d['glabels']
    cls = {b['id']: b['cls'] for b in d['boxes']}
    assert cls['end_user'] == 'n-ext' and cls['main_agent'] == 'n-ext'
    assert len(d['talk']) == 1 and 'e-active' in d['talk'][0]['cls']


def test_entry_paths_clear_every_other_box_for_every_stage_target(tmp_path):
    """RT5b-16: every non-external flow.json node as an entry target; the sampled path stays >= 4 px off every other box."""
    snap = _base(tmp_path)
    snap['flow']['edges'] += [_entry(i, 'traversed' if k % 2 else 'idle') for k, i in enumerate(STAGE_IDS)]
    d = _render(snap, tmp_path)['first']
    assert len(d['entries']) == len(STAGE_IDS)
    by = {b['id']: b for b in d['boxes']}
    for tgt, e in zip(STAGE_IDS, d['entries']):
        assert 'edge entry' in e['cls'] and FLOW_LABEL[tgt] in e['title']
        for x, y in tx._pts(e['d']):
            for bid, b in by.items():
                if bid in (tgt, 'main_agent'):
                    continue
                assert not (b['x'] - 4 < x < b['x'] + b['w'] + 4 and b['y'] - 4 < y < b['y'] + b['h'] + 4), (tgt, bid, x, y)


FLOW_LABEL = {n['id']: n['label'] for n in FLOW['nodes']}


def test_entry_label_forms(tmp_path):
    snap = _base(tmp_path)
    snap['flow']['edges'] += [_entry('dbg_debug', 'active', 1, 1), _entry('plan', 'traversed', 2, 0), _entry('fix_plan', 'idle', 3, 1)]
    d = _render(snap, tmp_path)['first']
    for t in ('user ×1', 'main ×2', 'user 1 · main 2'):
        assert t in d['texts'], d['texts']


def test_badge_only_where_hands_on_and_title_lists_items(tmp_path):
    snap = _base(tmp_path)
    nd = _nodes(snap)
    nd['implement']['hands_on'] = 3
    nd['main_agent']['hands_on'] = 3
    snap['flow']['main_work']['items'] = [_item(1792084500 + i, 'implement', call='f%d.rs' % i) for i in range(3)]
    d = _render(snap, tmp_path)['first']
    assert [b['text'] for b in d['badges']] == ['main ×3']
    lines = d['badges'][0]['title'].split('\n')
    assert len(lines) == 3 and 'f0.rs' in lines[0] and 'Read (source read)' in lines[0] and lines[0].startswith(_hms(1792084500))


def test_badge_title_caps_at_ten_lines(tmp_path):
    """RT5b-18: 12 items -> 10 item lines + `... 2 more (see panel)`."""
    snap = _base(tmp_path)
    nd = _nodes(snap)
    nd['implement']['hands_on'] = 12
    nd['main_agent']['hands_on'] = 12
    snap['flow']['main_work']['items'] = [_item(1792084500 + i, 'implement', call='f%d.rs' % i) for i in range(12)]
    d = _render(snap, tmp_path)['first']
    lines = d['badges'][0]['title'].split('\n')
    assert len(lines) == 11 and lines[-1] == '... 2 more (see panel)'
    assert all('f' in l for l in lines[:10])
    assert d['details'] is not None and len(d['details']['rows']) == 12  # the panel lists all of them


def test_panel_iff_items_click_toggles_and_survives_rerender(tmp_path):
    base = _base(tmp_path)
    assert _render(base, tmp_path, 'none')['first']['details'] is None
    snap = _base(tmp_path / 'b')
    nd = _nodes(snap)
    nd['implement']['hands_on'] = 1
    nd['main_agent']['hands_on'] = 1
    nd['main_agent']['hands_on_denied'] = 1
    snap['flow']['main_work']['items'] = [
        _item(1792084500, 'implement', why='only open act a1b2c3d4 implement, class source read'),
        _item(1792084400, None, tool='Bash', cls='cargo', call='cd laiath && cargo test', why='ambiguous: 2 open (implement, research)'),
        _item(1792084300, None, tool='Bash', cls='gpu exec', call='gpu run', denied=True, why='denied by headless-main-gate')]
    out = _render(snap, tmp_path / 'b')
    d = out['first']['details']
    assert d['id'] == 'mainwork' and d['open'] is False and len(d['rows']) == 3
    assert [r['cells'][1] for r in d['rows']] == ['Implement', '-', '-']  # node null -> stage `-`
    assert [r['title'] for r in d['rows']] == [i['why'] for i in snap['flow']['main_work']['items']]
    assert d['rows'][2]['cls'] == 'denied' and d['rows'][2]['cells'][5].endswith('(denied)')
    assert [b['click'] for b in out['first']['boxes'] if b['id'] == 'main_agent'] == [True]
    assert out['afterMainClick'] is True and out['afterRerender'] is True       # open state kept across a second renderFlow
    assert out['afterSecondClick'] is False and out['afterRerender2'] is False  # toggled closed, kept closed
    assert out['afterBadge'] is True                                            # a badge click opens it
    assert 'hands-on 1 · denied 1' in out['first']['texts']


def test_legend_titles_and_status_notes(tmp_path):
    snap = _base(tmp_path)
    nd = _nodes(snap)
    nd['end_user']['user_events'] = dict(messages=2, interrupts=1, answers=1, last_t=1792084565.0, last_kind='answer')
    snap['flow']['main_work']['status'] = 'unavailable: ImportError: no hook'
    out = _render(snap, tmp_path)['first']
    assert 'entry: main dispatch with no in-flow cause' in out['legend'] and "main did this step's work itself" in out['legend']
    assert 'main hands-on: unavailable (ImportError: no hook)' in out['legend']
    t = {b['id']: b['title'] for b in out['boxes']}
    assert t['end_user'] == 'messages 2 · interrupts 1 · answers 1 · latest answer %s (this session)' % _hms(1792084565.0)
    assert t['main_agent'].endswith('(this session)')
    snap['flow']['main_work']['status'] = 'degraded: seq/tu mismatch'
    out = _render(snap, tmp_path, 'deg')['first']
    assert 'main hands-on: degraded (seq/tu mismatch)' in out['legend']
    snap['flow']['main_work']['status'] = 'ok'
    assert 'main hands-on:' not in _render(snap, tmp_path, 'ok')['first']['legend']


def test_old_shape_snapshot_and_missing_main_render_without_entry_or_talk(tmp_path):
    snap = _base(tmp_path)
    snap['flow']['nodes'] = [n for n in snap['flow']['nodes'] if n['group'] != 'external']
    snap['flow']['edges'] = [e for e in snap['flow']['edges'] if e['kind'] not in ('talk', 'entry')]
    snap['flow'].pop('main_work')
    d = _render(snap, tmp_path)['first']
    assert d['entries'] == [] and d['talk'] == [] and d['details'] is None and not any('ext' in c.split() for c in d['frames'])
    assert 'entry:' not in d['legend']
    # end_user present, main_agent gone (its edges left behind): no talk edge, no entry edge
    snap = _base(tmp_path / 'm')
    snap['flow']['nodes'] = [n for n in snap['flow']['nodes'] if n['id'] != 'main_agent']
    snap['flow']['edges'] += [_entry('dbg_debug', 'active')]
    d = _render(snap, tmp_path / 'm')['first']
    assert d['entries'] == [] and d['talk'] == []
    # main_agent present, end_user gone: no talk edge, the entry edge still draws
    snap = _base(tmp_path / 'u')
    snap['flow']['nodes'] = [n for n in snap['flow']['nodes'] if n['id'] != 'end_user']
    snap['flow']['edges'] += [_entry('dbg_debug', 'active')]
    d = _render(snap, tmp_path / 'u')['first']
    assert len(d['entries']) == 1 and d['talk'] == []


def test_entry_gutter_follows_leftmost_main_row_box(tmp_path):
    """RT5b-14: the vertical run sits halfway between the pool and the leftmost main-row box, whichever box that is."""
    import re

    def gutter(snap, p):
        snap['flow']['edges'] += [_entry('dbg_fix_verify', 'active')]
        d = _render(snap, p)['first']
        by = {b['id']: b for b in d['boxes']}
        gx = float(re.search(r'Q([\d.]+) ', d['entries'][0]['d']).group(1))
        left = min(b['x'] for b in d['boxes'] if b['id'] in {n['id'] for n in FLOW['nodes'] if n['group'] == 'main'})
        pool = by['main_agent']['x'] + by['main_agent']['w']
        return gx, (pool + left) / 2
    gx1, want1 = gutter(_base(tmp_path / 'a'), tmp_path / 'a')
    assert abs(gx1 - want1) < 0.6
    moved = _base(tmp_path / 'b')
    next(n for n in moved['flow']['nodes'] if n['id'] == 'precheck')['x'] = 3.5  # with GGUF and Scope moved too, the leftmost main-row box is now Plan
    next(n for n in moved['flow']['nodes'] if n['id'] == 'gguf')['x'] = 3.5
    next(n for n in moved['flow']['nodes'] if n['id'] == 'scope')['x'] = 3.5
    gx2, want2 = gutter(moved, tmp_path / 'b')
    assert abs(gx2 - want2) < 0.6 and gx2 > gx1 + 50


# ---- WP37 / L54: entry edges dim by default, lit blue (into current) / yellow (active) ----
_ROWS = [  # (state, current, into_current, count, target)
    ('active', True, True, 2, 'plan'), ('active', False, True, 2, 'dbg_debug'),
    ('traversed', True, True, 2, 'fix_plan'), ('traversed', False, True, 2, 'dbg_fix_verify'),
    ('idle', False, True, 0, 'gguf'), ('traversed', False, False, 2, 'dbg_rerun_stale'),
]


def _l54_snap(tmp_path, rows, hands_on=3):
    snap = _base(tmp_path)
    nd = _nodes(snap)
    nd['main_agent']['hands_on'] = nd['implement']['hands_on'] = hands_on
    snap['flow']['main_work']['items'] = [_item(1792084500 + i, 'implement', call='f%d.rs' % i) for i in range(hands_on)]
    snap['flow']['edges'] += [_entry(t, st, cnt, 0, into_current=ic, current=cur) for st, cur, ic, cnt, t in rows]
    return snap


def _lit(st, cur, ic):
    return 'active' if st == 'active' else 'cur' if (ic or cur) else 'dim'


def test_entry_lighting_table(tmp_path):
    assert set(r[4] for r in _ROWS) <= set(STAGE_IDS)
    d = _render(_l54_snap(tmp_path, _ROWS), tmp_path)['first']
    assert len(d['entries']) == len(_ROWS)
    labels = iter([l for l in d['elabels'] if l['text'].startswith('main ×')])  # by_user 0 -> every entry label is `main ×<n>`
    fill = {'active': '#f0c44c', 'cur': '#5fb3ff', 'dim': '#566170'}
    for (st, cur, ic, cnt, t), e in zip(_ROWS, d['entries']):
        lit = _lit(st, cur, ic)
        cls = e['cls'].split()
        assert ('e-active' in cls) == (st == 'active'), e
        assert ('e-cur' in cls) == (lit == 'cur'), e
        assert e['marker'] == {'active': 'url(#ar-active)', 'cur': 'url(#ar-cur)', 'dim': 'url(#ar-idle)'}[lit], e
        assert '[' + st + ']' in e['title'], e
        if cnt:
            lb = next(labels)
            assert 'fill:' + fill[lit] in lb['style'].replace(' ', ''), (lb, lit)
        else:  # count-0 entry: line + title, no label (RT5c L54 row 2)
            assert e['title'].startswith('entry: main routes the current step'), e
    assert next(labels, None) is None


def test_entry_css_and_legend(tmp_path):
    html = (hs.SERVER.parent / 'static' / 'index.html').read_text(encoding='utf-8')
    assert '.edge.entry:not(.e-active){stroke-dasharray:9 3 2 3}' in html
    assert '.edge.entry:not(.e-active):not(.e-cur){stroke:#4a5562;stroke-width:1.2;opacity:1}' in html
    assert '.edge.entry.e-active' not in html
    d = _render(_l54_snap(tmp_path, _ROWS), tmp_path)['first']
    assert 'entry: main dispatch with no in-flow cause' in d['legend']


def test_mainwork_short_cells_nowrap():
    html = (hs.SERVER.parent / 'static' / 'index.html').read_text(encoding='utf-8')
    assert '#mainwork td:not(.mono){white-space:nowrap}' in html


def test_badge_identical_for_active_and_dim_entry(tmp_path):
    a = _render(_l54_snap(tmp_path, [('active', False, True, 2, 'dbg_debug')]), tmp_path, 'a')['first']
    b = _render(_l54_snap(tmp_path, [('traversed', False, False, 2, 'dbg_debug')]), tmp_path, 'b')['first']
    assert a['badges'] and a['badges'] == b['badges']
    assert a['badges'][0]['text'] == 'main ×3'


def test_pre_5c_entry_without_into_current_falls_back_to_current(tmp_path):
    snap = _l54_snap(tmp_path, [('traversed', True, False, 2, 'dbg_debug')])
    for e in snap['flow']['edges']:
        e.pop('into_current', None)
    e = _render(snap, tmp_path)['first']['entries'][0]
    assert 'e-cur' in e['cls'].split() and e['marker'] == 'url(#ar-cur)'


def _l58_snap(tmp_path):
    snap = _base(tmp_path)
    nd = _nodes(snap)
    nd['main_agent']['hands_on'] = 4
    items = [_item(1792084500 + i, 'implement', call='f%d.rs' % i) for i in range(5)]
    items[0]['during'] = dict(rel='in', nodes=['implement'])
    items[1]['during'] = dict(rel='in', nodes=['implement', 'fix_plan'])
    items[2]['during'] = dict(rel='after', nodes=['plan'])
    items[3]['during'] = dict(rel='before', nodes=[])
    items[4].pop('during', None)
    snap['flow']['main_work']['items'] = items
    snap['flow']['main_work']['during_summary'] = [
        dict(rel='before', nodes=[], count=8), dict(rel='after', nodes=['plan'], count=7),
        dict(rel='in', nodes=['implement', 'fix_plan'], count=3), dict(rel='in', nodes=['implement'], count=2)]
    return snap


def test_during_column_summary_and_main_hint(tmp_path):
    """L58 (DA-78): header order, cell texts, summary line, hint line + title prefix, stage column unchanged."""
    snap = _l58_snap(tmp_path)
    out = _render(snap, tmp_path)['first']
    d = out['details']
    assert [t['text'] for t in d['th']] == ['time', 'stage', 'during', 'tool', 'class', 'call']
    assert 'context, not attribution' in d['th'][2]['title'] and 'D41' in d['th'][1]['title']
    L = FLOW_LABEL
    assert [r['cells'][2] for r in d['rows']] == [
        L['implement'], L['implement'] + ' + ' + L['fix_plan'], 'after ' + L['plan'], 'before the first step', '-']
    assert [r['cells'][1] for r in d['rows']] == [L['implement']] * 5  # stage column unchanged
    assert d['line'] == ('during: before the first step 8 · after %s 7 · during %s + %s 3 · during %s 2'
                         % (L['plan'], L['implement'], L['fix_plan'], L['implement']))
    assert 'click for the list' in out['texts']
    main = [b for b in out['boxes'] if b['id'] == 'main_agent'][0]
    assert main['title'].startswith('Click for the list: Main:')
    # absent -> no line, `-` cells; no items -> no hint, plain title
    snap2 = _l58_snap(tmp_path / 'b')
    snap2['flow']['main_work'].pop('during_summary')
    for it in snap2['flow']['main_work']['items']:
        it.pop('during', None)
    o2 = _render(snap2, tmp_path / 'b')['first']
    assert o2['details']['line'] is None and {r['cells'][2] for r in o2['details']['rows']} == {'-'}
    snap3 = _base(tmp_path / 'c')
    o3 = _render(snap3, tmp_path / 'c')['first']
    assert 'click for the list' not in o3['texts']
    assert [b['title'] for b in o3['boxes'] if b['id'] == 'main_agent'][0].startswith('Main:')


def test_main_box_with_hint_geometry(tmp_path):
    """L58 row (7): the hint grows the Main box by 12; its texts stay inside; no overlap with End user or the pool caption."""
    with_items = _render(_l58_snap(tmp_path), tmp_path)['first']
    without = _render(_base(tmp_path / 'b'), tmp_path / 'b')['first']
    mb = {b['id']: b for b in with_items['boxes']}
    m0 = {b['id']: b for b in without['boxes']}
    assert mb['main_agent']['h'] == m0['main_agent']['h'] + 12
    m, eu = mb['main_agent'], mb['end_user']
    assert m['y'] >= eu['y'] + eu['h'] or eu['y'] >= m['y'] + m['h'] or m['x'] >= eu['x'] + eu['w'] or eu['x'] >= m['x'] + m['w']
    assert mb['end_user']['h'] == m0['end_user']['h']
    for t in with_items['mtexts']:
        assert 0 < t < m['h'], (t, m['h'])
    assert max(with_items['mtexts']) == m['h'] / 2 + 21
    assert with_items['captionY'] >= m['y'] + m['h']
