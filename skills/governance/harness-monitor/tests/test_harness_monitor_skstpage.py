# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Page half of the Skills by stage section (task 10-29-harness-monitor-compact-card-problem-status, WP4; plan.md K9).

Runs index.html in the artpage node stub DOM (copied and extended with the `skst` / `skst-fold` elements) on the fixture
snapshot with a hand-made `skills_by_stage` block and flow-node `skills` fields overlaid. Node is required (no skips).
Nothing here spawns by itself beyond the single `node -e` of `_run` (one process per call, no loop).
"""
import json
import re
import subprocess

import pytest

from test_harness_monitor_artpage import (INDEX, VENDOR, _need_node, _nodes, _overlay, base, heavy,  # noqa: F401
                                          _STUB as _ART_STUB, render_static)

_STUB = (_ART_STUB
         .replace("'art','art-fold','art-modal']", "'art','art-fold','art-modal','skst','skst-fold']")
         .replace("ids['art-fold'].open=false;", "ids['art-fold'].open=false;ids['skst-fold'].open=false;")
         .replace("getElementById:i=>ids[i]||artById(ids.art,i)", "getElementById:i=>ids[i]||artById(ids.art,i)||artById(ids.skst,i)"))
assert _STUB != _ART_STUB and "'skst-fold'" in _STUB and 'ids.skst' in _STUB  # the stub edits applied


def _run(tmp_path, snapshot, driver, name='p'):
    snap = tmp_path / (name + '.json')
    snap.write_text(json.dumps(snapshot, ensure_ascii=False), encoding='utf-8')
    page = tmp_path / (name + '.html')
    page.write_text(render_static.render_snapshot(snap), encoding='utf-8')
    cf = tmp_path / (name + '.cfg.json')
    cf.write_text(json.dumps(dict(page=str(page), live=False, files={}, vendor=str(VENDOR))), encoding='utf-8')
    r = subprocess.run([_need_node(), '-e', _STUB.replace('%DRIVER%', driver), str(cf)], capture_output=True,
                       text=True, encoding='utf-8', timeout=90)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def _snap(base, n0, n1, with_ghost=False):
    s = _overlay(base, n0, n1)
    by = [{'node': n0, 'label': 'Plan (design)', 'calls': 5, 'skills': [
              {'skill': 'S-591', 'calls': 3, 'invoked': 3, 'consulted': 2, 'developed': 0,
               'agents': [{'type': 'plan', 'invoked': 3, 'consulted': 2, 'developed': 0}]},
              {'skill': 'S-584', 'calls': 2, 'invoked': 2, 'consulted': 0, 'developed': 1,
               'agents': [{'type': 'plan', 'invoked': 1, 'consulted': 0, 'developed': 0},
                          {'type': 'main', 'invoked': 1, 'consulted': 0, 'developed': 1}]}]}]
    if with_ghost:  # an entry whose node is not a flow node of this snapshot
        by.append({'node': 'ghost_stage', 'label': 'Ghost', 'calls': 1, 'skills': [
            {'skill': 'S-9', 'calls': 1, 'invoked': 1, 'consulted': 0, 'developed': 0,
             'agents': [{'type': 'check', 'invoked': 1, 'consulted': 0, 'developed': 0}]}]})
    # the no-stage row keeps the older snapshot form (calls + methods): the page must still render it
    by.append({'node': None, 'label': None, 'calls': 1, 'skills': [
        {'skill': 'S-1', 'calls': 1, 'agents': [{'type': 'check', 'calls': 1, 'methods': {'Bash': 1}}]}]})
    s['skills_by_stage'] = by
    for n in s['flow']['nodes']:
        n.pop('skills', None)
        if n['id'] == n0:
            n['skills'] = 5
        if n['id'] == n1:
            n['skills'] = 0   # a zero count never draws a pill
    return s


# ---- light: markup / fold rule ----

def test_skst_markup_after_art_closed_and_script_only_opens():
    html = INDEX.read_text(encoding='utf-8')
    assert ('<section id="s-skst"><details id="skst-fold"><summary><h2>Skills by stage</h2></summary>'
            '<div id="skst"></div></details></section>') in html
    assert html.index('id="s-art"') < html.index('id="s-skst"') < html.index('id="s-st"')
    assert re.search(r'<details id="skst-fold"(?![^>]*\bopen\b)', html)
    js = html[html.rindex('<script>'):]
    # sksGoto is the only script reference to the fold, and it only opens it (K5: the 60 s poll keeps a user-opened fold)
    assert js.count('skst-fold') == 1 and 'f.open=true' in js[js.index('skst-fold'):js.index('skst-fold') + 80]
    assert '#s-skst>details>summary' in html


# ---- node stub DOM ----

@heavy
def test_skst_section_rendered(tmp_path, base):
    n0, n1 = _nodes(base)
    snap = _snap(base, n0, n1)
    driver = r"""
const grp=find(ids.skst,n=>n.tag==='tr'&&hasCls(n,'grp')).map(r=>({id:r.id,text:r.textContent,links:find(r,n=>n.tag==='button').map(b=>b.textContent)}));
const skill=find(ids.skst,n=>n.tag==='tr'&&!hasCls(n,'grp')&&n.children.length===3&&n.children[0].tag==='td').map(r=>r.children.map(c=>c.textContent));
return {grp,skill,open:ids['skst-fold'].open,fold:ids['skst-fold']!==undefined};
"""
    d = _run(tmp_path, snap, driver)
    assert [g['id'] for g in d['grp']] == ['skst-stage-' + n0, 'skst-stage-none']
    assert d['grp'][0]['text'].startswith('Plan (design)') and '5 calls' in d['grp'][0]['text']
    assert d['grp'][0]['links'] == ['flow']
    assert d['grp'][1]['text'].startswith('no stage') and '1 call' in d['grp'][1]['text'] and 'calls' not in d['grp'][1]['text']
    assert d['grp'][1]['links'] == []   # the no-stage entry has no flow node to link to
    assert d['skill'] == [['S-591', '3', 'plan: invoked 3 (consulted 2, developed 0)'],
                          ['S-584', '2', 'plan: invoked 1 (consulted 0, developed 0)\nmain: invoked 1 (consulted 0, developed 1)'],
                          ['S-1', '1', 'check: 1 (Bash 1)']]
    assert d['open'] is False   # closed at load, never opened by the render


@heavy
def test_skst_empty_or_missing_key_shows_none(tmp_path, base):
    n0, n1 = _nodes(base)
    snap = _snap(base, n0, n1)
    snap['skills_by_stage'] = []
    old = _snap(base, n0, n1)
    del old['skills_by_stage']   # an older snapshot without the key
    driver = r"""return {text:ids.skst.textContent,groups:find(ids.skst,n=>n.tag==='tr').length};"""
    for s in (snap, old):
        d = _run(tmp_path, s, driver)
        assert d['text'] == 'none' and d['groups'] == 0


@heavy
def test_skst_flow_pill_and_goto(tmp_path, base):
    n0, n1 = _nodes(base)
    snap = _snap(base, n0, n1)
    driver = r"""
const isSk=n=>n.attrs&&n.attrs['class']==='abadge skb';
const isAb=n=>n.attrs&&(n.attrs['class']==='abadge'||n.attrs['class']==='abadge skb');
const txt=(id)=>find(find(ids.flowwrap,n=>n.attrs&&n.attrs['data-id']===id)[0],n=>n.tag==='text'&&/^[▤↻§]/.test(n.textContent)).map(n=>n.textContent);
const n0=%N0%, n1=%N1%;
const before={n0:txt(n0),n1:txt(n1),sk:find(ids.flowwrap,isSk).length,all:find(ids.flowwrap,isAb).length,
  artOpen:ids['art-fold'].open,fold:ids['skst-fold'].open};
const g0=find(ids.flowwrap,n=>n.attrs&&n.attrs['data-id']===n0)[0];
const pill=find(g0,isSk)[0];
const title=find(pill,n=>n.tag==='title')[0].textContent;
const row=find(ids.skst,n=>n.id==='skst-stage-'+n0)[0];
let scrolled=0;row.scrollIntoView=()=>{scrolled++;};
click(pill);
const afterFirst=ids['skst-fold'].open,hl=hasCls(row,'hl'),artOpen=ids['art-fold'].open,scrolled1=scrolled;
const strip=timers.filter(t=>t.d===2500).pop();strip.f();
const hlAfter=hasCls(row,'hl');
ids['skst-fold'].open=false;click(pill);   // closed again by the user: the next pill click opens it again
return {before,title,afterFirst,hl,scrolled:scrolled1,artOpen,hlAfter,second:ids['skst-fold'].open};
""".replace('%N0%', json.dumps(n0)).replace('%N1%', json.dumps(n1))
    d = _run(tmp_path, snap, driver)
    assert sorted(d['before']['n0']) == sorted(['▤5', '↻3', '§5'])
    assert d['before']['n1'] == ['▤1']              # skills 0: no pill
    assert d['before']['sk'] == 1 and d['before']['all'] == 4   # only the one § pill; the art pills are unchanged (3 + 1)
    assert d['before']['artOpen'] is False and d['before']['fold'] is False
    assert 'Skills by stage' in d['title'] and '5 skill call' in d['title']
    assert d['afterFirst'] is True and d['hl'] is True and d['scrolled'] == 1 and d['hlAfter'] is False
    assert d['artOpen'] is False                    # the § pill opens only its own section
    assert d['second'] is True


@heavy
def test_skst_back_link(tmp_path, base):
    n0, n1 = _nodes(base)
    snap = _snap(base, n0, n1, with_ghost=True)
    driver = r"""
const n0=%N0%;
const g0=find(ids.flowwrap,n=>n.attrs&&n.attrs['data-id']===n0)[0];
const cls0=g0.attrs['class'];
let scrolled=0;g0.scrollIntoView=()=>{scrolled++;};
const links=(id)=>find(find(ids.skst,n=>n.id===id)[0],n=>n.tag==='button');
const lk=links('skst-stage-'+n0)[0];
const none=links('skst-stage-none').length;
click(lk);
const during=g0.attrs['class'];
timers.filter(t=>t.d===2500).pop().f();
const after=g0.attrs['class'];
const ghost=links('skst-stage-ghost_stage')[0];
const nTimers=timers.length;
click(ghost);   // no such flow node: nothing happens, no error
return {cls0,during,after,scrolled,none,ghostNoop:timers.length===nTimers};
""".replace('%N0%', json.dumps(n0))
    d = _run(tmp_path, snap, driver)
    assert d['none'] == 0
    assert d['scrolled'] == 1
    assert d['during'] == d['cls0'] + ' hl' and d['after'] == d['cls0']   # the node class n-<state> is kept; hl is added and stripped
    assert d['ghostNoop'] is True
