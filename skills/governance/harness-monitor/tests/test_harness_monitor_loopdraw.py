# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP3 (debug loop layout): the Flow panel's routing rules (index.html renderFlow, C-ROUTE), measured on the node DOM stub.

Down edges run orthogonally through per-target lanes in the row band, up edges (the Promote + commit returns) over the top
row on one riser, same-row arcs deepen with their span; idle edges are drawn first so a lit edge stays visible.
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402
import test_harness_monitor_page as tp  # noqa: E402
import test_harness_monitor_position as tpos  # noqa: E402
import test_harness_monitor_xgroup as tx  # noqa: E402

HM = HERE.parent
INDEX = HM / 'scripts' / 'static' / 'index.html'
SKILL = HM.parent / 'harness-monitor-flow' / 'SKILL.md'
MAIN = ['gguf', 'scope', 'plan', 'plan_review', 'implement', 'build_ult', 'code_review', 'prep', 'smoke', 'full', 'tier2', 'result_review', 'finish']

_TAIL = tpos._LAYOUT.replace('console.log(JSON.stringify({w:+svg.attrs.width,h:+svg.attrs.height,boxes,frames,gl}));', '') + r"""
const edges=[];let k=0;
walk(svg,n=>{const c=n.attrs['class']||'';
 if((n.tag==='line'||n.tag==='path')&&/\bedge\b/.test(c)&&n.attrs['data-from'])
  edges.push({from:n.attrs['data-from'],to:n.attrs['data-to'],cls:c,d:n.attrs.d||null,i:k++,
   p:n.tag==='line'?[+n.attrs.x1,+n.attrs.y1,+n.attrs.x2,+n.attrs.y2]:null});});
console.log(JSON.stringify({boxes,gl,edges}));
"""
# the same walk with each edge's <title> text (kind, label, note, state and "traversed Nx")
_TAIL_TITLES = _TAIL.replace("i:k++,", "i:k++,title:((n.children.find(c=>c.tag==='title'))||{}).textContent||null,")


# ---- geometry helpers (a path is sampled along its curve by tx._pts: 20 points per segment)

def _poly(e):
    return tx._pts(e['d']) if e['d'] else [(e['p'][0], e['p'][1]), (e['p'][2], e['p'][3])]


def _cross_pts(A, B):
    """Unique crossing points (rounded to 4 px) of two polylines; touching counts, collinear overlap does not."""
    out = set()
    for i in range(len(A) - 1):
        p, r = A[i], (A[i + 1][0] - A[i][0], A[i + 1][1] - A[i][1])
        for j in range(len(B) - 1):
            q, s = B[j], (B[j + 1][0] - B[j][0], B[j + 1][1] - B[j][1])
            den = r[0] * s[1] - r[1] * s[0]
            if abs(den) < 1e-9:
                continue
            t = ((q[0] - p[0]) * s[1] - (q[1] - p[1]) * s[0]) / den
            u = ((q[0] - p[0]) * r[1] - (q[1] - p[1]) * r[0]) / den
            if -1e-9 <= t <= 1 + 1e-9 and -1e-9 <= u <= 1 + 1e-9:
                out.add((round((p[0] + t * r[0]) / 4), round((p[1] + t * r[1]) / 4)))
    return out


def _overlap(A, B):
    """Total length where an axis-aligned run of A lies within 3 px of a parallel run of B (same line)."""
    tot = 0.0
    for i in range(len(A) - 1):
        for j in range(len(B) - 1):
            for ax in (0, 1):  # 0: horizontal runs (y const), 1: vertical runs (x const)
                o = 1 - ax
                a0, a1, b0, b1 = A[i], A[i + 1], B[j], B[j + 1]
                if abs(a0[o] - a1[o]) > 0.01 or abs(b0[o] - b1[o]) > 0.01 or abs(a0[o] - b0[o]) >= 3:
                    continue
                lo = max(min(a0[ax], a1[ax]), min(b0[ax], b1[ax]))
                hi = min(max(a0[ax], a1[ax]), max(b0[ax], b1[ax]))
                tot += max(0.0, hi - lo)
    return tot


def _render(sim, tmp_path, patch=None, tail=None):
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    sp, snap = tpos._snap(sim, tmp_path)
    if patch:
        patch(snap)
        sp.write_text(json.dumps(snap), encoding='utf-8')
    page = tmp_path / 'final.html'
    subprocess.run([sys.executable, str(hs.SERVER.parent / 'render_static.py'), '--snapshot', str(sp), '--out', str(page)],
                   check=True, timeout=60)
    r = subprocess.run([node, '-e', tp._STUB[:tp._STUB.index('function walk')] + (tail or _TAIL), str(page)],
                       capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    for e in d['edges']:
        e['poly'] = _poly(e)
    return d


def _static(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)
    return _render(sim, tmp_path)


def _is_return(e):
    return e['from'] == 'dbg_promote_commit' and e['to'] in MAIN


def _ends(e, d):
    return {b['id']: b for b in d['boxes']}


def test_sampler_follows_curve():
    """The sampler follows the drawn quadratic, not its control polygon: s1 crosses the curve only, s2 the polygon only."""
    arc = tx._pts('M0 0 Q50 -100 100 0')  # peak (50,-50); control point (50,-100)
    polygon = [(0, 0), (50, -100), (100, 0)]
    s1 = [(50, -60), (50, -40)]  # crosses the arc at its peak, nowhere near the polygon
    s2 = [(50, -90), (50, -110)]  # crosses the polygon at the control point, above the arc
    assert (len(_cross_pts(arc, s1)), len(_cross_pts(polygon, s1))) == (1, 0)
    assert (len(_cross_pts(arc, s2)), len(_cross_pts(polygon, s2))) == (0, 1)


def test_loop_edges_clear_boxes(tmp_path):
    """No edge (curves sampled) enters a box other than its own endpoints; one debug frame replaces fixloop + debug."""
    d = _static(tmp_path)
    assert [g for g in d['gl'] if g not in ('outside the flow', 'main routes every step')] == ['debug']
    assert len(d['edges']) >= 30
    for e in d['edges']:
        for b in d['boxes']:
            if b['id'] in (e['from'], e['to']):
                continue
            inside = [p for p in e['poly'] if b['x'] + 2 < p[0] < b['x'] + b['w'] - 2 and b['y'] + 2 < p[1] < b['y'] + b['h'] - 2]
            assert not inside, (e['from'], e['to'], b['id'], inside[:2])


def test_return_bus_crosses_nothing(tmp_path):
    """The six Promote + commit returns are orthogonal, run above the top row except their riser (and start / drop), and
    cross no other edge on the static flow; on a Smoke -> Result review bypass they only cross that arc (it spans Full)."""
    d = _static(tmp_path)
    _check_returns(d, allow_arcs=False)
    sim = hs.Sim(tmp_path / 'w2', elapsed=3000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    hs._review_ok(sim)
    sim.runner(f'{hs.TASKRUN} --tier smoke', handback='smoke ok')
    sim.agent('check', 'CHECK-MODE: gate', [('Read', dict(file_path='s.json')), hs.mf.record_call('gate', 'clear')],
              handback='gate-results: abc VALIDATION_FINISH')
    d2 = _render(sim, tmp_path / 's2')
    assert any(e['from'] == 'smoke' and e['to'] == 'result_review' and 'bypass' in e['cls'] for e in d2['edges'])
    _check_returns(d2, allow_arcs=True)


# Prep sits between Build+ULT and Code review (x 6, plan 11-03-hm-phased-implement-flow 6.4): Build+ULT -> Prep and Code review ->
# Tier 0 are adjacent hops; Prep -> Implement (next phase) and Build+ULT -> Code review (the exit after the last phase) are
# same-row arcs over the top row that span the return drops onto their inner boxes.
PREP_ARCS = {('prep', 'implement'), ('build_ult', 'code_review')}


def _check_returns(d, allow_arcs):
    rets = [e for e in d['edges'] if _is_return(e)]
    assert sorted(e['to'] for e in rets) == sorted(['implement', 'build_ult', 'code_review', 'prep', 'smoke', 'full', 'tier2', 'result_review'])
    boxes = {b['id']: b for b in d['boxes']}
    top = min(boxes[i]['y'] for i in MAIN if i in boxes)
    others = [e for e in d['edges'] if not _is_return(e)]
    for e in rets:
        pts, tb = e['poly'], boxes[e['to']]
        tok = re.findall(r'[MQL]|-?[\d.]+', e['d'])
        cur = None
        for i, c in enumerate(tok):  # every L run is horizontal or vertical
            if c == 'M':
                cur = (float(tok[i + 1]), float(tok[i + 2]))
            elif c == 'L':
                nxt = (float(tok[i + 1]), float(tok[i + 2]))
                assert cur is not None, (e['to'], 'path does not start with M')
                assert abs(nxt[0] - cur[0]) < 0.01 or abs(nxt[1] - cur[1]) < 0.01, (e['to'], cur, nxt)
                cur = nxt
            elif c == 'Q':
                cur = (float(tok[i + 3]), float(tok[i + 4]))
        sy, riser = pts[0][1], max(p[0] for p in pts)
        for p in pts:
            assert abs(p[1] - sy) < 12.1 or abs(p[0] - riser) < 12.1 or p[1] <= tb['y'] + 0.6, (e['to'], p)  # 12.1: corner radius
        assert min(p[1] for p in pts) < top  # the lane lies above the top row
        for o in others:
            if allow_arcs and 'bypass' in o['cls']:
                continue
            if (o.get('from'), o.get('to')) in PREP_ARCS:  # plan 6.7: a same-row arc above the top row must cross the drops it spans
                continue
            assert not _cross_pts(pts, o['poly']), ('return crosses', e['to'], o['from'], o['to'])
            assert _overlap(pts, o['poly']) < 6, ('return overlaps', e['to'], o['from'], o['to'])


def test_replan_return_route(tmp_path):
    """The re-plan returns (fix_plan / fix_plan_review -> implement) leave the source's bottom centre, run orthogonally below every
    loop-row box, then over the top, and end at Implement's top; they enter no box but their endpoints (shrunk 2 px)."""
    d = _static(tmp_path)
    boxes = {b['id']: b for b in d['boxes']}
    loop = [b for b in d['boxes'] if b['y'] == boxes['fix_plan']['y']]
    low = max(b['y'] + b['h'] for b in loop)
    for src in ('fix_plan', 'fix_plan_review'):
        es = [e for e in d['edges'] if e['from'] == src and e['to'] == 'implement']
        assert len(es) == 1, src
        pts, sb, tb = es[0]['poly'], boxes[src], boxes['implement']
        tok = re.findall(r'[MQL]|-?[\d.]+', es[0]['d'])
        assert abs(float(tok[1]) - (sb['x'] + sb['w'] / 2)) < 0.6 and abs(float(tok[2]) - (sb['y'] + sb['h'])) < 0.6, (src, tok[:3])
        assert max(p[1] for p in pts) > low, src  # lowest y below every loop-row box
        assert abs(pts[-1][0] - (tb['x'] + tb['w'] / 2)) <= 14 and abs(pts[-1][1] - tb['y']) < 0.6, (src, pts[-1])
        cur = None
        for i, c in enumerate(tok):  # orthogonal: every L run is horizontal or vertical
            if c == 'M':
                cur = (float(tok[i + 1]), float(tok[i + 2]))
            elif c == 'L':
                nxt = (float(tok[i + 1]), float(tok[i + 2]))
                assert cur is not None, (src, 'path does not start with M')
                assert abs(nxt[0] - cur[0]) < 0.01 or abs(nxt[1] - cur[1]) < 0.01, (src, cur, nxt)
                cur = nxt
            elif c == 'Q':
                cur = (float(tok[i + 3]), float(tok[i + 4]))
        for b in d['boxes']:
            if b['id'] in (src, 'implement'):
                continue
            assert not [p for p in pts if b['x'] + 2 < p[0] < b['x'] + b['w'] - 2 and b['y'] + 2 < p[1] < b['y'] + b['h'] - 2], (src, b['id'])


@pytest.fixture
def emit():
    """Prints after the test's PASSED line (teardown), so '<name> PASSED' stays contiguous under -v -s."""
    out = []
    yield out.append
    for line in out:
        print(' ' + line)


def test_crossing_budget(tmp_path, emit):
    """Unique crossing points between edge pairs sharing neither source nor target, on the static flow: at most 18 (R8: the dbg_build_ult node adds two crossings to the former 9; plan 6.7 / 11-03 6.4: the two
    Prep-loop arcs Prep -> Implement and Build+ULT -> Code review (they cross once) add their crossings with the return drops they span;
    Build+ULT -> Prep and Code review -> Tier 0 are adjacent hops now, so the bound is kept)."""
    d = _static(tmp_path)
    pts = set()
    es = [e for e in d['edges'] if 'entry' not in e['cls']]
    for i, a in enumerate(es):
        for b in es[i + 1:]:
            if a['from'] == b['from'] or a['to'] == b['to']:
                continue
            pts |= {(a['from'], a['to'], b['from'], b['to'], p) for p in _cross_pts(a['poly'], b['poly'])}
    n = len({p[4] for p in pts})
    emit(f'crossings={n}')
    assert n <= 18, sorted(pts)


def _two_phase_sim(tmp_path):
    """Plan, WP1, Build+ULT, a green prep sweep, WP2 (phase 2), then the code review."""
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP-BUILD-ULT-1.md', [('Bash', dict(command='echo u1'))],
              handback='stage done')
    sim.case(1, tier='prep', wp=['WP1'], outcome='PASS', state='fresh')
    sim.case(2, tier='smoke', outcome=None, state='not_run')
    sim.runner(f'{hs.TASKRUN} --tier prep', handback='exit 0')
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP2.md', [('Edit', dict(file_path='f2.rs'))], handback='WP2 done')
    hs._review_ok(sim)
    return sim


def test_dom_phase_loop_render(tmp_path):
    """The two-phase sim through the DOM stub: the Implement box reads phase 2, the Prep -> Implement and Build+ULT -> Code review
    paths are drawn (traversed once), Prep lies between Build+ULT and Code review on x, and the Prep -> Implement arc stays out of
    the Code review box."""
    d = _render(_two_phase_sim(tmp_path), tmp_path, tail=_TAIL_TITLES)
    boxes = {b['id']: b for b in d['boxes']}
    assert 'phase 2' in ' '.join(boxes['implement']['lines'])
    es = {(e['from'], e['to']): e for e in d['edges'] if e.get('to')}  # a runner-work edge (rwedge) has no data-to
    for k in (('prep', 'implement'), ('build_ult', 'code_review')):
        assert k in es and 'e-traversed' in es[k]['cls'] and es[k]['d'], k  # a drawn path (span-2 arc), lit
        assert es[k]['title'].endswith('traversed 1x'), (k, es[k]['title'])
    assert 'next phase' in es[('prep', 'implement')]['title']
    bu, pr, cr = boxes['build_ult'], boxes['prep'], boxes['code_review']
    assert bu['x'] + bu['w'] <= pr['x'] and pr['x'] + pr['w'] <= cr['x'], (bu, pr, cr)  # RT-11: prep between them on x
    inside = [p for p in es[('prep', 'implement')]['poly']
              if cr['x'] + 2 < p[0] < cr['x'] + cr['w'] - 2 and cr['y'] + 2 < p[1] < cr['y'] + cr['h'] - 2]
    assert not inside, inside[:2]


def _live_patch(snap):
    """Main entry edges into fix_implement, fix-verify and the code gate and a Code review -> Debug bypass, on a real snapshot."""
    ed = snap['flow']['edges']
    for to in ('fix_implement', 'dbg_fix_verify', 'dbg_code_gate'):
        ed[:] = [e for e in ed if not (e['kind'] == 'entry' and e['to'] == to)]
        ed.append({'from': 'main_agent', 'to': to, 'kind': 'entry', 'label': '', 'state': 'traversed', 'count': 1, 'by_user': 0})
    ed.append({'from': 'code_review', 'to': 'dbg_debug', 'kind': 'bypass', 'label': '', 'state': 'traversed', 'count': 1,
               'skipped': ['smoke'], 'unobserved': False})


def test_live_entry_bypass_no_overlap(tmp_path, emit):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    hs._review_ok(sim)
    d = _render(sim, tmp_path, _live_patch)
    ext = [e for e in d['edges'] if 'entry' in e['cls'] or 'bypass' in e['cls']]
    assert {e['to'] for e in ext if 'entry' in e['cls']} >= {'fix_implement', 'dbg_fix_verify', 'dbg_code_gate'}
    assert any('bypass' in e['cls'] for e in ext)
    loop = [e for e in d['edges'] if e not in ext]
    down = [e for e in loop if e['from'] in MAIN and e['to'] not in MAIN]
    assert down
    for e in ext:
        for o in down:
            assert _overlap(e['poly'], o['poly']) < 6, ('collinear', e['from'], e['to'], o['from'], o['to'])
    n = set()
    for e in ext:
        for o in loop:
            if e['to'] != o['to'] and e['from'] != o['from']:
                n |= _cross_pts(e['poly'], o['poly'])
    emit(f'live_crossings={len(n)}')


def test_lit_edge_drawn_over_idle(tmp_path):
    """A lit (active) edge comes after every idle edge sharing its lane in DOM order (draw order idle, traversed, lit)."""
    def patch(snap):
        for e in snap['flow']['edges']:
            if (e['from'], e['to']) == ('smoke', 'dbg_debug'):
                e['state'], e['count'] = 'active', 1

    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)
    d = _render(sim, tmp_path, patch)
    lit = next(e for e in d['edges'] if (e['from'], e['to']) == ('smoke', 'dbg_debug'))
    assert 'e-active' in lit['cls']
    sharing = [e for e in d['edges'] if e['to'] == 'dbg_debug' and e['from'] in MAIN and e is not lit and 'e-idle' in e['cls']]
    assert sharing and all(e['i'] < lit['i'] for e in sharing)
    assert max(e['i'] for e in d['edges'] if 'e-idle' in e['cls'] and 'entry' not in e['cls']) < lit['i']


def test_skill_doc_matches_layout():
    skill = SKILL.read_text(encoding='utf-8')
    assert 'fixloop' not in skill
    gx = re.search(r'\bGX=(\d+)', INDEX.read_text(encoding='utf-8')).group(1)
    assert f'GX={gx}' in skill
    det = next(ln for ln in skill.splitlines() if 'dbg_code_gate is the code gate' in ln).lower()
    assert 'code gate' in det and 'regression sweep' in det and det.index('code gate') < det.index('regression sweep')
