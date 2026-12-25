# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP-HARNESS-STAB-3d: wall state (PERF_WALL lines) in perf_view, the per-request wall marks of the perf curve, and
collect's validation-table `wall` column. Spawns: three `git` calls of the e2e fixture; the page tests (STAB-3e) run `render_static.py` (7 calls) and one
`node` (7 calls) each with `timeout`, all in fixed-size loops over `WALL_STATES` / two charts."""
import collections
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
sys.path.append(str(HERE.parents[3] / '.laiath' / 'scripts'))   # epic, validation_status, perf_wall (appended: no shadowing)
import collect  # noqa: E402
import epic_view  # noqa: E402
import perf_fixtures  # noqa: E402
import perf_view  # noqa: E402
from test_harness_monitor_rows import _ctx, _args, _rows, NOW, mf  # noqa: E402

# marks per chart (prefill, decode), brief WP-HARNESS-STAB-3d `Fixture`
EXPECT = {'clean': (0, 0), 'power': (3, 2), 'thermal': (6, 4), 'unknown': (0, 0), 'mixed': (1, 3)}
WK = ('wall', 'wall_marks', 'wall_marks_dropped', 'wall_marks_reason')
MARK_KEYS = {'req', 'kind', 'rule', 'value', 'limit', 'tps', 'pct'}


def _curves(tmp_path, state, fallback=False):
    child = perf_fixtures.build_wall_curve(tmp_path, state, fallback)
    sec = perf_view.build(epic_view.find_epic(child), child)
    return {ph: P['curve'] for ph, P in sec['phases'].items()}


def _pts(cv, mid):
    return next(ln for ln in cv['lines'] if ln['metric'] == mid)['points']


def _n(cv):
    return sum(len(p.get('wall_marks') or []) for ln in cv['lines'] for p in ln['points'])


def _strip(cv):
    cv = json.loads(json.dumps(cv))
    for ln in cv['lines']:
        for p in ln['points']:
            for k in WK:
                p.pop(k, None)
    return cv


def _log(tmp_path, text, name='x.log'):
    p = tmp_path / 'runs' / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding='utf-8')
    return p


# ---------------------------------------------------------------- view: run log points


def test_view_points_flagged_value_over_clean(tmp_path):
    p = _log(tmp_path, perf_fixtures.wall_log(['power', 'thermal']))
    g = perf_view._runlog_points([(str(p), p.read_text(encoding='utf-8').splitlines())], tmp_path)['by_ctx']['4096']
    assert [x['excluded'] for x in g['points']] == [False, True, False, True, False, False]
    assert g['n'] == 4 and g['prefill_tps'] == 2000.0 and g['decode_tps'] == 50.0
    assert g['wall']['state'] == 'filtered' and g['wall']['excluded'] == 2
    # positive control: three excluded requests would move a median that included them (1700 vs 2000)
    p3 = _log(tmp_path, perf_fixtures.wall_log(['power'] * 3), 'three.log')
    g3 = perf_view._runlog_points([(str(p3), p3.read_text(encoding='utf-8').splitlines())], tmp_path)['by_ctx']['4096']
    assert g3['n'] == 3 and g3['prefill_tps'] == 2000.0
    assert sorted(x['req'] for x in g3['points'] if x['excluded']) == ['1', '3', '5']


def test_view_old_log_wall_unknown(tmp_path):
    p = _log(tmp_path, perf_fixtures.wall_log(None))
    g = perf_view._runlog_points([(str(p), p.read_text(encoding='utf-8').splitlines())], tmp_path)['by_ctx']['4096']
    assert g['wall']['state'] == 'unknown' and not any(x['excluded'] for x in g['points']) and g['n'] == 6
    assert perf_view._wall_brief(g['wall']) == {'state': 'unknown', 'excluded': 0}


def test_view_loader_failure_none_no_exception(tmp_path, monkeypatch):
    p = _log(tmp_path, perf_fixtures.wall_log(['power']))
    monkeypatch.setitem(sys.modules, 'perf_wall', None)   # `import perf_wall` raises ImportError
    g = perf_view._runlog_points([(str(p), p.read_text(encoding='utf-8').splitlines())], tmp_path)['by_ctx']['4096']
    assert g['wall'] is None and perf_view._wall_brief(g['wall']) is None
    assert not any(x['excluded'] for x in g['points']) and g['n'] == 6   # nothing is filtered without the loader
    assert perf_view._wall_marks(p, tmp_path) is None
    cv = _curves(tmp_path / 'b', 'power')
    pts = _pts(cv['prefill'], 'prefill-4k')
    assert all(q['wall'] is None and q['wall_marks'] == [] and q['wall_marks_reason'] == 'loader-failed' for q in pts)


def test_view_v2_retested_marks_and_reason(tmp_path):
    """STAB-4c U1/U2: a v2 log marks its retested requests (first / retest / outcome) and the brief names the reason."""
    p = _log(tmp_path, perf_fixtures.wall_log_v2(), 'v2.log')
    got = perf_view._wall_marks(p, tmp_path)[('4096', 'prefill')]
    assert got['state'] == 'retested' and got['excluded'] == 2 and got['sensors'] == 'none' and got['reason'] == 'no-sampler'
    assert [(m['req'], m['first'], m['retest'], m['outcome']) for m in got['marks']] == [
        (1, 1400.0, 2000.0, 'recovered'), (3, 1500.0, 1450.0, 'still-low')]
    g = perf_view._runlog_points([(str(p), p.read_text(encoding='utf-8').splitlines())], tmp_path)['by_ctx']['4096']
    assert not any(x['excluded'] for x in g['points']) and g['n'] == 6   # retested points stay graded
    assert perf_view._wall_brief(g['wall']) == {'state': 'retested', 'excluded': 0, 'sensors': 'none',
                                                'reason': 'no-sampler', 'low': 2}
    # positive control: an old v1 `excluded` line still marks, with no v2 fields
    v1 = perf_view._wall_marks(_log(tmp_path, perf_fixtures.wall_log(['power']), 'v1.log'), tmp_path)[('4096', 'prefill')]
    assert len(v1['marks']) == 1 and 'outcome' not in v1['marks'][0] and 'sensors' not in v1


def test_view_v2_metric_key_marks_one_phase(tmp_path):
    """FIX2: a v2 line with `metric=decode` marks only the decode phase; a v2 line without metric marks both."""
    txt = perf_fixtures.wall_log_v2().replace('metric=prefill', 'metric=decode', 1)
    got = perf_view._wall_marks(_log(tmp_path, txt, 'm.log'), tmp_path)
    assert [m['req'] for m in got[('4096', 'decode')]['marks']] == [1]   # req 1 is the decode line, req 3 the prefill one
    assert [m['req'] for m in got[('4096', 'prefill')]['marks']] == [3]
    # positive control: without any metric key both phases carry both marks
    bare = perf_fixtures.wall_log_v2().replace(' metric=prefill', '')
    g2 = perf_view._wall_marks(_log(tmp_path, bare, 'b.log'), tmp_path)
    assert [m['req'] for m in g2[('4096', 'decode')]['marks']] == [1, 3] == [m['req'] for m in g2[('4096', 'prefill')]['marks']]


def test_epic_wall_note_v2_and_v1():
    import epic
    import perf_wall
    w = perf_wall.parse_summary(perf_fixtures.wall_log_v2())
    note = epic._wall_note(w)
    assert 'wall: 2 low retested (1 recovered, 1 still low: 0 power / 0 thermal / 1 low)' in note
    assert 'sensors none (no-sampler)' in note
    assert 'sensors' not in epic._wall_note(perf_wall.parse_summary(perf_fixtures.wall_log_v2('ok', '-')))
    # v1 and unknown notes are unchanged
    assert epic._wall_note(perf_wall.parse_summary(perf_fixtures.wall_log(['power']))) == \
        '; wall: filtered (1 requests excluded: 1p/0t)'
    assert epic._wall_note(perf_wall.parse_summary(perf_fixtures.wall_log(None))) == \
        '; wall: unknown (no sensors or old log)'


# ---------------------------------------------------------------- view: wall marks


def test_view_wall_marks_parse(tmp_path):
    p = _log(tmp_path, perf_fixtures.wall_log(['power', 'thermal']))
    got = perf_view._wall_marks(p, tmp_path)
    pre, dec = got[('4096', 'prefill')], got[('4096', 'decode')]
    assert pre['state'] == 'filtered' and pre['excluded'] == 2 and pre['dropped'] == 0
    # one excluded request = one mark in both phases; the retry lines are not marks
    assert [(m['req'], m['kind'], m['rule']) for m in pre['marks']] == [(1, 'power', 'P1'), (3, 'thermal', 'T1')]
    assert [m['req'] for m in dec['marks']] == [1, 3]
    assert (pre['marks'][0]['tps'], dec['marks'][0]['tps']) == (1400.0, 35.0)
    assert all(abs(m['rel'] - 0.7) < 1e-9 for m in pre['marks'] + dec['marks'])
    assert (pre['marks'][0]['value'], pre['marks'][0]['limit']) == (0.31, 0.1)
    # no clean valid point (every request excluded): the marks are dropped and counted
    allx = _log(tmp_path, perf_fixtures.wall_log(['power'] * 3).replace('excluded=false', 'excluded=true'), 'all.log')
    d = perf_view._wall_marks(allx, tmp_path)[('4096', 'prefill')]
    assert d['marks'] == [] and d['dropped'] == 3
    assert perf_view._wall_marks(tmp_path / 'absent.log', tmp_path) == {}


@pytest.mark.parametrize('state,fallback', [(s, False) for s in perf_fixtures.WALL_STATES] + [('mixed', True)])
def test_view_marks_table(tmp_path, state, fallback):
    cv = _curves(tmp_path, state, fallback)
    assert (_n(cv['prefill']), _n(cv['decode'])) == EXPECT[state]
    for c in cv.values():
        for ln in c['lines']:
            for p in ln['points']:
                assert 'wall' in p and 'wall_marks' in p
                assert all(m['pct'] < p['pct'] and set(m) == MARK_KEYS for m in p['wall_marks'])
                assert (p['wall_marks'] and 'wall_marks_reason' not in p) or p['wall_marks'] == []
    for mid in ('prefill-8k', 'decode-8k'):   # other points: no 4k-ctx-matching block in any log
        for c in cv.values():
            for ln in c['lines']:
                if ln['metric'] == mid:
                    assert all(p['wall_marks'] == [] and p['wall_marks_reason'] == 'no-log' for p in ln['points'])


def test_view_marks_single_state_details(tmp_path):
    cv = _curves(tmp_path / 'p', 'power')
    base, rnd, prov = _pts(cv['prefill'], 'prefill-4k')
    assert (base['kind'], rnd['kind'], prov['kind']) == ('base', 'round', 'round') and prov['provisional'] is True
    assert [m['pct'] for m in rnd['wall_marks']] == [32.2] and [m['pct'] for m in base['wall_marks']] == [28.0]
    assert rnd['wall_marks'][0] == dict(req=1, kind='power', rule='P1', value=0.31, limit=0.1, tps=1400.0, pct=32.2)
    assert rnd['wall'] == {'state': 'filtered', 'excluded': 1} and rnd['wall_marks_dropped'] == 0
    clean = _curves(tmp_path / 'c', 'clean')
    assert all(p['wall'] == {'state': 'clean', 'excluded': 0} and 'wall_marks_reason' not in p
               for p in _pts(clean['prefill'], 'prefill-4k'))
    unk = _curves(tmp_path / 'u', 'unknown')
    for p in _pts(unk['decode'], 'decode-4k'):
        assert p['wall'] == {'state': 'unknown', 'excluded': 0} and p['wall_marks'] == []
        assert p['wall_marks_reason'] == 'unknown'


def test_view_marks_mixed_and_fallback(tmp_path):
    cv = _curves(tmp_path / 'm', 'mixed')
    d = _pts(cv['decode'], 'decode-4k')
    assert [p['kind'] for p in d] == ['base', 'round', 'round'] and d[2]['provisional'] is True
    assert d[0]['wall_marks_reason'] == 'unknown' and d[0]['wall_marks'] == []
    assert collections.Counter(m['kind'] for p in d for m in p['wall_marks']) == {'thermal': 2, 'power': 1}
    assert [len(p['wall_marks']) for p in d] == [0, 1, 2]
    fb = _curves(tmp_path / 'f', 'mixed', fallback=True)
    assert _pts(fb['prefill'], 'prefill-4k')[0]['wall'] == {'state': 'clean', 'excluded': 0}   # r1 before log via the run record
    assert _n(fb['prefill']) == 1 and _n(fb['decode']) == 3
    # positive control: without the record the base point finds no log
    child = perf_fixtures.build_wall_curve(tmp_path / 'g', 'mixed', fallback=True)
    (child / 'validation-runs.jsonl').write_text('', encoding='utf-8')
    sec = perf_view.build(epic_view.find_epic(child), child)
    base = _pts(sec['phases']['prefill']['curve'], 'prefill-4k')[0]
    assert base['wall'] is None and base['wall_marks_reason'] == 'no-log'


def test_view_marks_carried_points_have_none(tmp_path):
    child = perf_fixtures.build_curve(tmp_path, 'curve-full')
    sec = perf_view.build(epic_view.find_epic(child), child)
    carried = [p for P in sec['phases'].values() for ln in P['curve']['lines'] for p in ln['points'] if p.get('carried')]
    real = [p for P in sec['phases'].values() for ln in P['curve']['lines'] for p in ln['points'] if not p.get('carried')]
    assert carried and real
    assert not any(k in p for p in carried for k in WK)
    assert all(p['wall'] is None and p['wall_marks'] == [] and p['wall_marks_reason'] == 'no-log' for p in real)


def test_view_marks_never_change_the_curve(tmp_path):
    """DA-9: pcts, polyline points and every other curve field are the same whatever the wall state."""
    cvs = {s: _curves(tmp_path / s, s) for s in perf_fixtures.WALL_STATES}
    ref = {ph: _strip(c) for ph, c in cvs['clean'].items()}
    for s in ('power', 'thermal', 'unknown'):
        assert {ph: _strip(c) for ph, c in cvs[s].items()} == ref, s
    key = lambda pts: [(p['x'], p['kind'], p['pct']) for p in pts]   # noqa: E731
    for ph, mid in (('prefill', 'prefill-4k'), ('decode', 'decode-4k')):   # mixed: the r3 round differs, base + round agree
        assert key(_pts(cvs['mixed'][ph], mid))[:2] == key(_pts(ref[ph], mid))[:2]


# ---------------------------------------------------------------- page (node stub DOM, STAB-3e)

# the perfpage stub up to its output section, then: per chart the wall rings, curve polylines, provisional strokes, legend
_PAGE_TAIL = r"""
function find(n,id){if(n.attrs.id===id)return n;for(const c of n.children){const r=find(c,id);if(r)return r;}return null;}
const res={};
for(const ph of ['prefill','decode']){
 const root=find(ids['t-perf'],'perf-curve-'+ph),r={marks:[],line:[],prov:[],legend:'',legwall:[],tbl:[]};
 if(root)walk(root,n=>{const cl=(n.attrs['class']||'').split(' ');
  if(n.tag==='circle'&&cl.includes('pf-cv-wall'))r.marks.push({cls:n.attrs['class'],fill:n.attrs.fill,stroke:n.attrs.stroke,
    dash:n.attrs['stroke-dasharray'],title:n.children[0]?n.children[0].textContent:''});
  if(n.tag==='polyline'&&cl.includes('pf-cv-line'))r.line.push(n.attrs.points);
  if(n.tag==='circle'&&cl.includes('pf-cv-pt')&&cl.includes('prov'))r.prov.push(n.attrs.stroke);
  if(n.tag==='details'&&(n.className||'').split(' ').includes('pf-cv-wall-tbl'))
   r.tbl.push({open:n.attrs.open!==undefined||n.open===true,summary:n.children.filter(c=>c.tag==='summary').map(c=>c.textContent).join(''),
    head:[].concat(...n.children.filter(c=>c.tag==='table').map(t=>t.children.filter(x=>x.tag==='tr'&&x.children.some(y=>y.tag==='th')).map(x=>x.children.map(y=>y.textContent)))),
    rows:[].concat(...n.children.filter(c=>c.tag==='table').map(t=>t.children.filter(x=>x.tag==='tr'&&x.children.some(y=>y.tag==='td')).map(x=>x.children.map(y=>y.textContent))))});
  if((n.className||'').split(' ').includes('pf-cv-help'))r.legend=n.textContent;
  if((n.className||'').split(' ').includes('pf-cv-leg-wall'))r.legwall.push({text:n.textContent,title:n.attrs.title,
    ring:n.children.filter(c=>c.tag==='svg').map(c=>c.children.map(k=>[k.tag,k.attrs.fill,k.attrs.stroke,k.attrs['stroke-dasharray']])),
    sw:n.children.filter(c=>c.tag==='svg').map(c=>[c.attrs['class'],String(c.attrs.width),String(c.attrs.height)])});});
 res[ph]=r;}
console.log(JSON.stringify(res));
"""


def _page_marks(page):
    import test_harness_monitor_perfpage as pp
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    stub = pp._STUB.split('const out=')[0] + _PAGE_TAIL
    r = subprocess.run([node, '-e', stub, str(page)], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_page_wall_marks(tmp_path):
    from test_harness_monitor_wallshots import wall_page
    got = {s: _page_marks(wall_page(tmp_path, s)) for s in perf_fixtures.WALL_STATES}
    for s, (npre, ndec) in EXPECT.items():
        for ph, n in (('prefill', npre), ('decode', ndec)):
            ms = got[s][ph]['marks']
            assert len(ms) == n, (s, ph, len(ms))
            for m in ms:
                assert (m['fill'], m['stroke'], m['dash']) == ('none', '#e5534b', '0.1 3')
                assert 'pf-cv-wall-power' in m['cls'] or 'pf-cv-wall-thermal' in m['cls']
                assert 'excluded' in m['title'] and 'rule' in m['title'] and 'wall' in m['title']
                assert ('power' in m['title']) == ('pf-cv-wall-power' in m['cls'])
            assert 'red dotted ring' not in got[s][ph]['legend'], (s, ph)   # one fact in one place: the legend item
            lw = got[s][ph]['legwall']
            assert len(lw) == (1 if n else 0), (s, ph, lw)   # the item exists exactly when the chart draws rings
            if n:
                assert 'retested: low vs siblings (first value in tip)' in lw[0]['text']
                assert 'retested once after an idle gap' in lw[0]['title']
                assert lw[0]['ring'] == [[['circle', 'none', '#e5534b', '0.1 3']]]
                # HOOK-CHANGE-TRIAGE 2026-12-20 the swatch svg rendered ~160 px: the chart rule `.pf-curve svg{width:100%}`
                # matched it too (CSS beats the width/height attributes); the swatch carries its own 12 px class.
                # verdict: ADDED
                assert lw[0]['sw'] == [['pf-cv-legsw', '12', '12']], lw[0]['sw']
            # collapsed "why invalid" table (STAB-3h): present exactly when the chart draws rings, closed, one row per ring
            tb = got[s][ph]['tbl']
            assert len(tb) == (1 if n else 0), (s, ph, tb)
            if n:
                t = tb[0]
                assert t['open'] is False, (s, ph)
                assert t['summary'] == f'why retested points changed ({n})', t['summary']
                assert t['head'] == [['round', 'request', 'kind', 'rule', 'measured', 'limit', 'first', 'retest', 'outcome',
                                      'tok/s', '% of roofline']]
                assert len(t['rows']) == n, (s, ph, len(t['rows']))
                for row, m in zip(t['rows'], ms):   # draw order; rule / value / limit are the ones the ring tooltip names
                    assert len(row) == 11 and row[6:9] == ['-', '-', '-']   # v1 fixture lines carry no first / retest / outcome
                    assert f'request {row[1]} filtered out by a {row[2]} wall (rule {row[3]}: {row[4]} vs limit {row[5]})' in m['title'], (row, m['title'])
                    assert row[2] in ('power', 'thermal') and row[3] != '-' and row[4] != '-' and row[5] != '-'
            # HOOK-CHANGE-TRIAGE 2026-12-20 build_wall_curve puts the in-progress r3 round (the provisional points) on
            # prefill-4k, on decode-4k for `mixed` only (perf_fixtures.py build_wall_curve docstring); the other chart has
            # none to keep. verdict: TEST-WRONG
            live = 'decode' if s == 'mixed' else 'prefill'
            assert bool(got[s][ph]['prov']) == (ph == live), (s, ph)   # provisional point stays, series colour
            assert all(c != '#e5534b' for c in got[s][ph]['prov'])
    kinds = lambda s, ph: sorted({m['cls'].split()[-1] for m in got[s][ph]['marks']})   # noqa: E731
    assert kinds('power', 'prefill') == ['pf-cv-wall-power'] and kinds('thermal', 'prefill') == ['pf-cv-wall-thermal']
    assert kinds('mixed', 'decode') == ['pf-cv-wall-power', 'pf-cv-wall-thermal']
    assert any('value 0.31' in m['title'] or '0.31' in m['title'] for m in got['power']['prefill']['marks'])
    for s in ('power', 'thermal', 'unknown'):   # marks never feed a line
        for ph in ('prefill', 'decode'):
            assert got[s][ph]['line'] == got['clean'][ph]['line'], (s, ph)
    # HOOK-CHANGE-TRIAGE 2026-12-20 the node stub has no CSS engine: check the stylesheet itself. No `.pf-curve <space>
    # svg` width rule may reach the legend swatch (it did: ~160 px swatch); the swatch's own rule fixes it at 12 px.
    # verdict: ADDED
    css = (HERE.parent / 'scripts' / 'static' / 'index.html').read_text(encoding='utf-8')
    assert not re.search(r'\.pf-curve\s+svg\s*\{[^}]*width', css), 'a .pf-curve descendant svg width rule resizes the legend swatch'
    assert re.search(r'\.pf-cv-legsw\{[^}]*width:12px;height:12px', css), 'legend swatch size rule missing'


def test_page_wall_marks_positive_control(tmp_path):
    """Control: the page draws only what the snapshot says; with every `wall_marks` emptied the power page has none."""
    from test_harness_monitor_wallshots import wall_page

    def drop(o):
        if isinstance(o, dict):
            if 'wall_marks' in o:
                o['wall_marks'] = []
            for v in o.values():
                drop(v)
        elif isinstance(o, list):
            for v in o:
                drop(v)
    mut = _page_marks(wall_page(tmp_path / 'm', 'power', mutate=drop))
    assert (len(mut['prefill']['marks']), len(mut['decode']['marks'])) == (0, 0)
    assert (mut['prefill']['legwall'], mut['decode']['legwall']) == ([], [])   # no rings, no legend item
    assert (mut['prefill']['tbl'], mut['decode']['tbl']) == ([], [])   # no rings, no table
    assert len(_page_marks(wall_page(tmp_path / 'n', 'power'))['prefill']['marks']) == EXPECT['power'][0]


# ---------------------------------------------------------------- collect


def _rec(case, outcome, ts, **kw):
    return dict(case=case, outcome=outcome, commit='abc123', tier='smoke', machine='local', tree='t',
                timestamp=mf._iso(ts), **kw)


def _add(td, name, recs):
    with open(td / name, 'a', encoding='utf-8') as f:
        for r in recs:
            f.write(json.dumps(r) + '\n')


def _val(root):
    return collect.validation_rows(collect.load_ctx(_args(root)))


def _perf(state='filtered', excluded=2, power=1, thermal=1):
    w = dict(v=1, state=state, power=power, thermal=thermal, excluded=excluded, retried=0, clean=6 - excluded, requests=6)
    return [dict(metric='roofline.prefill-4k', value=1449.0, base=3150.0, ratio=0.46, wall=w)]


def test_collect_wall_committed_rows(tmp_path):
    td = _ctx(tmp_path).task_dir
    _add(td, 'validation-runs.jsonl', [
        _rec('C01', 'PASS', NOW - 20, perf=_perf('clean', 0, 0, 0), artifact='runs/old.log'),
        _rec('C01', 'PASS', NOW - 10, perf=_perf(), artifact='runs/C01-perf.log'),
        _rec('C01', 'FAIL', NOW - 5, evidence=['boom']),
        _rec('C02', 'PASS', NOW - 5, perf=[dict(metric='roofline.prefill-4k', value=1.0, base=2.0, ratio=0.5)]),
        _rec('C03', 'PASS', NOW - 5, evidence=['no perf rows']),
        _rec('C05', 'PASS', NOW - 5, perf=_perf(), at_base=True)])
    rows = _rows(_val(tmp_path)['committed']['rows'])
    assert rows['C01']['wall'] == dict(state='filtered', excluded=2, power=1, thermal=1, log='C01-perf.log')
    assert rows['C02']['wall'] is None and rows['C03']['wall'] is None   # an old record carries no wall dict
    assert rows['C05']['wall'] is None and rows['C06']['wall'] is None   # at_base only / no record
    assert not any(r['wall_committed'] for r in rows.values())


def test_collect_wall_pending_rows_and_fallback(tmp_path):
    td = _ctx(tmp_path).task_dir
    _add(td, 'validation-runs.jsonl', [_rec('C01', 'PASS', NOW - 50, perf=_perf('clean', 0, 0, 0))])
    _add(td, 'validation-pending.jsonl', [_rec('C06', 'PASS', NOW - 5, perf=_perf('unknown', 0, 0, 0)),
                                          _rec('C01', 'PASS', NOW - 5, evidence=['nothing'])])
    val = _val(tmp_path)
    prow = _rows(val['pending']['rows'])
    assert prow['C06']['wall']['state'] == 'unknown' and prow['C06']['wall_committed'] is False
    assert prow['C01']['wall']['state'] == 'clean' and prow['C01']['wall_committed'] is True   # committed fallback
    assert _rows(val['committed']['rows'])['C06']['wall'] is None


def test_collect_accept_pick_wrapper_unchanged():
    pa = 'PERF_ACCEPT accept_len=3.31 basis_accept_len=4.35 width=8 drafted=1200 accepted=397'
    recs = [_rec('C01', 'PASS', NOW - 5, evidence=[pa], artifact='runs/C01-spec.log', perf=_perf())]
    got = collect._accept_pick(recs, 'C01')
    assert got == collect._rec_pick(recs, 'C01', 'accept')
    assert set(got) == {'accept_len', 'rate', 'drafted', 'accepted', 'source', 'log'}
    assert (got['accept_len'], got['drafted'], got['accepted'], got['source'], got['log']) == \
        (3.31, 1200, 397, 'PERF_ACCEPT', 'C01-spec.log') and abs(got['rate'] - 397 / 1200) < 1e-9
    assert collect._accept_pick(recs, 'C02') is None
    assert collect._rec_pick(recs, 'C01', 'wall')['state'] == 'filtered'   # the same record feeds both kinds
    assert collect._rec_pick([_rec('C01', 'PASS', NOW - 5, evidence=['x'])], 'C01', 'wall') is None
    assert collect._last_accept(recs, {}, []) == collect._last_of(recs, {}, [], 'accept')


# ---------------------------------------------------------------- e2e


def _git(root, *a):
    return subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', *a], cwd=root, capture_output=True,
                          text=True, check=True, timeout=60).stdout.strip()


def test_e2e_log_to_record_to_round_to_monitor(tmp_path, monkeypatch):
    """run log with PERF_WALL lines -> PERF_RATIO record -> round close measure (STAB-3c) -> perf_view and collect."""
    import epic
    import validation_status as vs
    monkeypatch.setenv('LAIATH_PERF_TRUST_MIN_RUNS', '1')
    root = tmp_path / 'tree'
    root.mkdir()
    _git(root, 'init', '-q')
    _git(root, 'commit', '--allow-empty', '-q', '-m', 'A')
    sha = _git(root, 'rev-parse', 'HEAD')
    child = perf_fixtures.build_wall_curve(root, 'power')
    text = (child / 'runs' / 'r1-after.log').read_text(encoding='utf-8') + \
        'PERF_RATIO roofline.prefill-4k=1449.0 base=3150.0 ratio=0.4600\n'
    # step 1: the record rows carry the run's wall summary (1 power request excluded)
    rows = vs._parse_perf_ratio(text)
    assert rows[0]['wall']['state'] == 'filtered' and rows[0]['wall']['excluded'] == 1
    rec = dict(case='C01', outcome='PASS', machine='gpu', commit=sha, remote_commit=sha, tier='smoke', tree='t',
               timestamp=mf._iso(NOW - 5), artifact='runs/r1-after.log', perf=rows)
    _add(child, 'validation-runs.jsonl', [rec])
    # step 2: the round close measures the metric from that record
    pts, bad = epic._round_window_measure(root, child, child, sha, None, (), 'e2e fixture: other metrics not measured')
    assert bad is None
    pt = {p['id']: p for p in pts}['prefill-4k']
    assert (pt['wall_filtered'], pt['wall_unknown'], pt['run_log'], pt['pct']) == (1, 0, 'r1-after.log', 46.0)
    # step 3: the closed round carries it; perf_view reads the same log and the same counts
    ho = child.parent / 'ep' / 'handoff.json'
    rounds = json.loads(ho.read_text(encoding='utf-8'))['stages'][0]['perf']['followup']['rounds']
    keep = ('id', 'measured', 'pct', 'run_log', 'n', 'flagged', 'wall_filtered', 'wall_unknown')
    rounds[0]['run']['after'] = [{k: pt[k] for k in keep}]
    perf_fixtures._rewrite_rounds(child, rounds)
    prow = perf_view._rows(rounds, [])[0]
    assert (prow['wall_filtered'], prow['wall_unknown'], prow['run_after_log']) == (1, 0, {'prefill-4k': 'r1-after.log'})
    sec = perf_view.build(epic_view.find_epic(child), child)
    point = _pts(sec['phases']['prefill']['curve'], 'prefill-4k')[1]
    assert point['kind'] == 'round' and point['pct'] == 46.0
    assert point['wall'] == {'state': 'filtered', 'excluded': 1} and len(point['wall_marks']) == 1
    runlog = perf_view._wall_marks(child / 'runs' / 'r1-after.log', child)[('4096', 'prefill')]
    # step 4: the monitor's validation table shows the same state and count
    (tmp_path / 'mon').mkdir()
    td = _ctx(tmp_path / 'mon').task_dir
    _add(td, 'validation-runs.jsonl', [rec])
    w = _rows(_val(tmp_path / 'mon')['committed']['rows'])['C01']['wall']
    steps = [(rows[0]['wall']['state'], rows[0]['wall']['excluded']),
             ('filtered' if pt['wall_filtered'] else 'clean', pt['wall_filtered']),
             (point['wall']['state'], point['wall']['excluded']), (runlog['state'], runlog['excluded']),
             (w['state'], w['excluded'])]
    assert steps == [('filtered', 1)] * 5
