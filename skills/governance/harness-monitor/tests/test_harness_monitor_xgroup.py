# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""t94: arrows between the flow groups (main line, fixloop, debug loop) -- a debug spawned after Code review with no
smoke run, the FIX-brief fix proof, a debug TESTSET-WRONG re-plan -- light up and are routed beside, not through, boxes."""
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

TASKRUN = hs.TASKRUN


def _review(sim, sha):
    sim.agent('check', f'CHECK-MODE: review {sha}', [('Read', dict(file_path='a.rs')), hs.mf.record_call('review', 'clear')],
              handback=hs.CHECK_CLEAR)


def test_user_reported_debug_after_code_review_enters_from_main(tmp_path):
    """Main -> debug: a debug for a user report right after Code review has no in-flow cause (smoke never ran, so no FAIL
    edge and no bypass over it): it enters from Main (D30, D38)."""
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    _review(sim, 'abc123')
    sim.agent('debug', 'debug a user report\nObserved: x', [('Bash', dict(command='cargo test'))], running=True)
    _p, snap = tpos._snap(sim, tmp_path)
    nodes, ed = tpos._parts(snap)
    en = ed[('main_agent', 'dbg_debug')]
    assert en['kind'] == 'entry' and en['state'] == 'active' and en['count'] == 1 and en['by_user'] == 0
    # the only bypass is Implement -> Code review over the skipped Build+ULT stage; none reaches Debug
    assert ('code_review', 'dbg_debug') not in ed and [k for k, e in ed.items() if e['kind'] == 'bypass'] == [('implement', 'code_review')]
    assert ed[('smoke', 'dbg_debug')]['state'] == 'idle' and ed[('code_review', 'smoke')]['state'] == 'idle'
    assert nodes['smoke']['runs'] == 0


def test_fix_brief_proof_enters_debug_fix_verify(tmp_path):
    """Fixloop -> debug: a FIX brief's fix proof (`run <task> <id>`) follows the FIX implement (CLAUDE.md fix loop:
    'For each fix (a debug fix or a check-written wp/FIX<n>.md brief)'), not the earlier debug."""
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    sim.main_bash('git commit -m fix')
    _review(sim, 'abc200')
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/FIX1.md', [('Edit', dict(file_path='c.rs'))],
              handback='FIX1 done')
    sim.main_bash(f'{TASKRUN} C04')
    _p, snap = tpos._snap(sim, tmp_path)
    nodes, ed = tpos._parts(snap)
    assert nodes['fix_implement']['runs'] == 1 and nodes['dbg_fix_verify']['runs'] == 1
    e = ed[('fix_implement', 'dbg_fix_verify')]
    assert e['kind'] == 'bypass' and e['skipped'] == ['dbg_build_ult'] and e['count'] == 1 and e['current']  # R8: no loop Build+ULT ran
    assert ed.get(('dbg_debug', 'dbg_fix_verify'), {}).get('count', 0) == 0  # no edge unless a debug bypassed the stage


def test_debug_testset_wrong_replans(tmp_path):
    """Debug -> fixloop: a `NEXT: plan <id> — TESTSET-WRONG` plan spawn is the Re-plan node, entered from debug."""
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))],
              handback='TESTSET-WRONG C04: spec.md:3\nNEXT: plan C04 — TESTSET-WRONG spec.md:3')
    sim.agent('plan', 'NEXT: plan C04 — TESTSET-WRONG spec.md:3; checked against logs/C04.log',
              [('Edit', dict(file_path='validation-testset.yaml'))], handback='testset fixed')
    _p, snap = tpos._snap(sim, tmp_path)
    nodes, ed = tpos._parts(snap)
    assert nodes['fix_plan']['runs'] == 1 and nodes['plan']['runs'] == 2  # plan phase: L1 + L2-RT (on plan, C-LOOP)
    e = ed[('dbg_debug', 'fix_plan')]
    assert e['kind'] == 'return' and e['label'] == 'TESTSET-WRONG' and e['count'] == 1


def test_fix_brief_loop_without_any_debug(tmp_path):
    """A first-ever FIX brief (no debug before it): its fix proof is Fix-verify, no false bypass, commit -> code gate."""
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    _review(sim, 'abc100')
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/FIX1.md', [('Edit', dict(file_path='c.rs'))],
              handback='FIX1 done')
    sim.main_bash(f'{TASKRUN} C04')
    _review(sim, 'abc200')  # new order: the review is the Code gate on the uncommitted fix, before the sweep and the commit
    sim.main_bash(f'{TASKRUN} --stale --target C04')
    sim.main_bash('git commit -m fix1')
    _p, snap = tpos._snap(sim, tmp_path)
    nodes, ed = tpos._parts(snap)
    assert nodes['dbg_fix_verify']['runs'] == 1
    assert ed[('fix_implement', 'dbg_fix_verify')]['count'] == 1
    assert not [e for e in snap['flow']['edges'] if e['kind'] == 'bypass' and 'dbg_fix_verify' in (e.get('skipped') or [])
                and e.get('count')]
    # old: promote->code_review == 1 (commit -> code gate); new: fix-verify -> Code gate, and no review follows the promote
    assert nodes['dbg_code_gate']['runs'] == 1 and ed[('dbg_fix_verify', 'dbg_code_gate')]['count'] == 1
    assert ed[('dbg_promote_commit', 'code_review')]['count'] == 0


def test_plan_quoting_testset_wrong_rule_is_not_replan(tmp_path):
    """Only a debug `NEXT: plan ... TESTSET-WRONG` line makes a plan the Re-plan node, not a prompt quoting the rule."""
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    sim.agent('plan', 'design WP3; rules: debug reports TESTSET-WRONG / CANNOT-FIX',
              [('Write', dict(file_path='plan.md'))], handback='plan done')
    _p, snap = tpos._snap(sim, tmp_path)
    nodes, _ed = tpos._parts(snap)
    assert nodes['fix_plan']['runs'] == 0


_GEOM = tpos._LAYOUT.replace('console.log(JSON.stringify({w:+svg.attrs.width,h:+svg.attrs.height,boxes,frames,gl}));', r"""
const arcs=[],arcFT=[],idle=[];walk(svg,n=>{if(n.tag==='path'&&/\bbypass\b/.test(n.attrs['class']||'')){arcs.push(n.attrs.d);arcFT.push(n.attrs['data-from']+'>'+n.attrs['data-to']);}
 if(n.tag==='line'&&/\be-idle\b/.test(n.attrs['class']||''))idle.push(n.attrs['class']);});
const css=[...html.matchAll(/\.edge\.e-idle\{([^}]*)\}/g)].map(m=>m[1]);
console.log(JSON.stringify({boxes,arcs,arcFT,idle:idle.length,css}));
""")


def _pts(d):
    """Sample points of an M/Q/L svg path."""
    tok = re.findall(r'[MQL]|-?[\d.]+', d)
    out, cur, i = [], None, 0
    while i < len(tok):
        c = tok[i]
        if c == 'M':
            cur = (float(tok[i + 1]), float(tok[i + 2])); out.append(cur); i += 3
        elif c == 'L':
            nxt = (float(tok[i + 1]), float(tok[i + 2]))
            out += [(cur[0] + (nxt[0] - cur[0]) * k / 20, cur[1] + (nxt[1] - cur[1]) * k / 20) for k in range(1, 21)]
            cur = nxt; i += 3
        else:
            c1, nxt = (float(tok[i + 1]), float(tok[i + 2])), (float(tok[i + 3]), float(tok[i + 4]))
            for k in range(1, 21):
                t = k / 20
                out.append(tuple((1 - t) ** 2 * cur[j] + 2 * (1 - t) * t * c1[j] + t * t * nxt[j] for j in (0, 1)))
            cur = nxt; i += 5
    return out


def _render_geom(sim, tmp_path):
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    sp, _snap = tpos._snap(sim, tmp_path)
    page = tmp_path / 'final.html'
    subprocess.run([sys.executable, str(hs.SERVER.parent / 'render_static.py'), '--snapshot', str(sp), '--out', str(page)],
                   check=True, timeout=60)
    stub = tp._STUB[:tp._STUB.index('function walk')] + _GEOM
    r = subprocess.run([node, '-e', stub, str(page)], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    return d


def test_cross_row_bypass_arc_clears_boxes_and_idle_edges_visible(tmp_path):
    """The Implement FIX brief -> Promote + commit arc (fix-verify and --stale skipped) runs down the gutter beside the
    debug row's boxes, never through a box; idle (not used) edges keep a visible stroke."""
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    _review(sim, 'abc123')
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/FIX1.md', [('Edit', dict(file_path='c.rs'))],
              handback='FIX1 done')
    sim.main_bash(f'python .laiath/scripts/validation_status.py promote .laiath/tasks/{hs.TASK} --target C04 && git commit -m fix')
    d = _render_geom(sim, tmp_path)
    # plus Implement -> Code review over the skipped Build+ULT stage (no stage ran; plan.md re-plan 4 §R1)
    assert sorted(d['arcFT']) == ['fix_implement>dbg_promote_commit', 'implement>code_review']
    pts = _pts(d['arcs'][d['arcFT'].index('fix_implement>dbg_promote_commit')])
    for b in d['boxes']:
        inside = [p for p in pts if b['x'] + 1 < p[0] < b['x'] + b['w'] - 1 and b['y'] + 1 < p[1] < b['y'] + b['h'] - 1]
        assert not inside, (b['id'], inside[:3])
    by = {b['id']: b for b in d['boxes']}
    fi, pc = by['fix_implement'], by['dbg_promote_commit']
    # C-ROUTE (WP3): Implement Fix and Promote share the loop row, the forward arc bows above it: top of fix_implement -> top of
    # promote (was bottom -> top when they sat in two rows; old pin: pts[0] at fi y+h)
    assert abs(pts[0][1] - fi['y']) < 1 and abs(pts[-1][1] - pc['y']) < 1
    assert d['idle'] > 0 and d['css'] and 'opacity:.55' not in d['css'][0] and '#2a323d' not in d['css'][0]


def test_user_reported_debug_draws_no_bypass_arc(tmp_path):
    """D30: a debug right after Implement (no review, no smoke) is not joined by a bypass arc over the skipped stages."""
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('debug', 'debug a user report\nObserved: x', [('Bash', dict(command='cargo test'))], running=True)
    d = _render_geom(sim, tmp_path)
    assert d['arcs'] == []


def test_implement_not_mine_fail_goes_to_debug(tmp_path):
    """An implement reporting `NOT-MINE: FAIL -> debug <log>` (CLAUDE.md, implement.md) lights Implement -> Debug; an
    implement without that line followed by an unrelated debug does not."""
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP-BUILD-ULT.md', [('Bash', dict(command='pytest -q'))],
              handback='WP1 done\n| C04 | t::c04 | run C04 | NOT-MINE: FAIL -> debug logs/C04.log |')
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    _p, snap = tpos._snap(sim, tmp_path)
    # R8: the legacy implement -> debug edge is gone; the Build+ULT stage carries the NOT-MINE
    assert not [e for e in snap['flow']['edges'] if (e['from'], e['to']) == ('implement', 'dbg_debug')]
    e = next(e for e in snap['flow']['edges'] if (e['from'], e['to'], e['kind']) == ('build_ult', 'dbg_debug', 'fail'))
    assert e['label'] == 'self-test FAIL (NOT-MINE)' and e['count'] == 1
    sim2 = hs.Sim(tmp_path / 'w2', elapsed=4000)
    hs._plan_phase(sim2)
    hs._impl_phase(sim2, 1)
    sim2.agent('debug', 'debug a user report' + chr(10) + 'Observed: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    _p, snap2 = tpos._snap(sim2, tmp_path / 's2')
    assert not [e for e in snap2['flow']['edges'] if (e['from'], e['to']) == ('implement', 'dbg_debug')]


_TAGS = r"""
function walk(n,f){f(n);n.children.forEach(c=>walk(c,f));}
const svg=ids.flowwrap.children[0],tags=[];
walk(svg,n=>{if(n.tag==='text'&&n.attrs['class']==='curtag')tags.push(n.textContent);});
console.log(JSON.stringify({tags,legend:ids.flowwrap.textContent}));
"""


def test_parallel_running_steps_are_separate_positions(tmp_path):
    """A FIX implement and an unrelated debug both running: both are current positions, each lights only the edge that
    carried it (Code gate -> FIX brief for the implement); nothing joins the FIX implement to the debug."""
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    sim.main_bash(f'{TASKRUN} C04')  # new order: the not-clear review is the Code gate before any commit (was after `git commit`)
    sim.agent('check', 'CHECK-MODE: review abc200', [('Read', dict(file_path='a.rs')), hs.mf.record_call('review', 'not_clear')],
              handback='FINDING MED a.rs:1 x\nwp/FIX1.md')
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/FIX1.md', [('Edit', dict(file_path='c.rs'))],
              running=True)
    sim.agent('debug', 'debug a new user report\nObserved: y', [('Bash', dict(command='cargo test'))], running=True)
    sp, snap = tpos._snap(sim, tmp_path)
    nodes, ed = tpos._parts(snap)
    assert nodes['fix_implement']['state'] == nodes['dbg_debug']['state'] == 'running'
    assert sorted(k for k, n in nodes.items() if n['current']) == ['dbg_debug', 'fix_implement']
    assert snap['flow']['position'] == ['dbg_debug', 'fix_implement']  # newest first
    assert ed[('dbg_code_gate', 'fix_implement')]['current']
    assert not any(e['current'] or e['count'] for (a, b), e in ed.items() if a == 'fix_implement' and b == 'dbg_debug')
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    page = tmp_path / 'final.html'
    subprocess.run([sys.executable, str(hs.SERVER.parent / 'render_static.py'), '--snapshot', str(sp), '--out', str(page)],
                   check=True, timeout=60)
    r = subprocess.run([node, '-e', tp._STUB[:tp._STUB.index('function walk')] + _TAGS, str(page)],
                       capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d['tags'] == ['▶ now', '▶ now']
    assert ('position: Debug (running) | Implement Fix (running) - 2 independent work items in '
            'parallel') in d['legend']


_LBL = tpos._LAYOUT.replace('console.log(JSON.stringify({w:+svg.attrs.width,h:+svg.attrs.height,boxes,frames,gl}));', r"""
const lb=[];walk(svg,n=>{if(n.tag==='rect'&&n.attrs['class']==='elbg')lb.push(['x','y','width','height'].map(k=>+n.attrs[k]));});
const seq=[];walk(svg,n=>{if(n.tag==='rect'&&n.attrs['class']==='elbg')seq.push('R');else if(n.tag==='text'&&seq[seq.length-1]==='R')seq[seq.length-1]=n.textContent;});
console.log(JSON.stringify({boxes,lb,texts:seq}));
""")


# Drawn edge-label texts at base 8e458caaf (before WP17), captured by running the collector above (_LBL 'texts') on the
# unedited tree: pytest -k labels_do_not_overlap_labels with the texts dumped sorted via json.dumps.
# Re-pinned at the one-loop-row layout (WP3): '--remaining' / 'code gate' belonged to the removed promote->code_review/gate edges;
# 'TESTSET-WRONG' is undrawn (Debug -> Re-plan are grid neighbours, 26 px gap, tooltip only); drawn newly: 'LINT-TESTSET'
# (R8: Build+ULT and loop Build+ULT -> Re-plan, two edges), the 5th 'FAIL' (Regression sweep -> Debug) and the one 'back to origin' caption.
# Tier split (C-SPLIT 3): the 6th 'FAIL' is the new Tier 2 -> Debug fail edge.
# Prep node (plan 6.7): the 7th 'FAIL' is Prep -> Debug.
# Phased implement loop (11-03 plan 6.4): prep x6 / code_review x7 makes Code review -> Tier 0 a straight adjacent hop, so
# its 'clear' is undrawn again (short horizontal edge, index.html label rule; tooltip only).
_DRAWN_LABELS_AT_BASE = ['FAIL', 'FAIL', 'FAIL', 'FAIL', 'FAIL', 'FAIL', 'FAIL', 'FIX brief', 'FIX brief', 'LINT-TESTSET', 'LINT-TESTSET', 'NOT-MINE', 'NOT-MINE',
                         'back to origin', 'contract-wrong / escalate']


def test_edge_labels_do_not_overlap_labels_or_boxes(tmp_path):
    """The NOT-MINE labels (Implement -> Debug, FIX implement -> Debug) slide clear of contract-wrong / TESTSET-WRONG."""
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sp, _snap = tpos._snap(sim, tmp_path)
    page = tmp_path / 'final.html'
    subprocess.run([sys.executable, str(hs.SERVER.parent / 'render_static.py'), '--snapshot', str(sp), '--out', str(page)],
                   check=True, timeout=60)
    r = subprocess.run([node, '-e', tp._STUB[:tp._STUB.index('function walk')] + _LBL, str(page)],
                       capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    lb = d['lb']
    assert len(lb) >= 10
    assert sorted(d['texts']) == sorted(t.replace('NOT-MINE', 'self-test FAIL (NOT-MINE)') for t in _DRAWN_LABELS_AT_BASE), d['texts']

    def hit(a, b):
        return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]

    for i, a in enumerate(lb):
        for b in lb[i + 1:]:
            assert not hit(a, b), ('labels overlap', a, b)
        for bx in d['boxes']:
            assert not hit(a, (bx['x'], bx['y'], bx['w'], bx['h'])), ('label over box', bx['id'], a)


# ---- WP30a: edge evidence (plan D30), external nodes and the entry rule (D37, D38)

def _edge(ed, a, b):
    return ed[(a, b)]


def _notmine(c='C04', kind='FAIL'):
    return f'WP1 done\n| {c} | t::{c} | run {c} | NOT-MINE: {kind} -> debug logs/{c}.log |'


def _impl_then_debug(tmp_path, handback, n_debug=1):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP-BUILD-ULT.md', [('Bash', dict(command='pytest -q'))],
              handback=handback)
    for _ in range(n_debug):
        sim.agent('debug', 'debug C04 failure' + chr(10) + 'Observed: x', [('Bash', dict(command='cargo test'))],
                  handback=hs.FIXED('C04'))
    return tpos._parts(tpos._snap(sim, tmp_path)[1])


def test_fail_edge_needs_a_failed_source(tmp_path):
    """A smoke run that passed does not carry a later debug over the FAIL edge; a failed one does."""
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.runner(f'{TASKRUN} --tier smoke', handback='smoke ok')
    sim.agent('debug', 'debug a user report' + chr(10) + 'Observed: x', [('Bash', dict(command='cargo test'))],
              handback=hs.FIXED('C04'))
    sim.main_bash(f'{TASKRUN} C04')
    _n, ed = tpos._parts(tpos._snap(sim, tmp_path)[1])
    assert ed[('smoke', 'dbg_debug')]['count'] == 0 and ed[('main_agent', 'dbg_debug')]['count'] == 1
    sim = hs.Sim(tmp_path / 'w2', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.runner(f'{TASKRUN} --tier smoke', handback='smoke FAIL', results='err')
    sim.agent('debug', 'debug C04 failure' + chr(10) + 'Observed: x', [('Bash', dict(command='cargo test'))],
              handback=hs.FIXED('C04'))
    nodes, ed = tpos._parts(tpos._snap(sim, tmp_path / 's2')[1])
    assert nodes['smoke']['fails'] == 1
    assert ed[('smoke', 'dbg_debug')]['count'] == 1 and ed.get(('main_agent', 'dbg_debug'), {}).get('count', 0) == 0  # WP36: count-0 into_current entry allowed


def test_not_mine_inconclusive_is_carried(tmp_path):
    _n, ed = _impl_then_debug(tmp_path, _notmine(kind='INCONCLUSIVE'))
    assert ('implement', 'dbg_debug') not in ed and ed[('build_ult', 'dbg_debug')]['count'] == 1  # R8: the stage carries NOT-MINE
    assert ed.get(('main_agent', 'dbg_debug'), {}).get('count', 0) == 0


def test_one_not_mine_carries_one_debug(tmp_path):
    """Each source act credits at most one target act on an evidence-key edge: the second debug has no in-flow cause."""
    _n, ed = _impl_then_debug(tmp_path, _notmine(), n_debug=2)
    assert ('implement', 'dbg_debug') not in ed and ed[('build_ult', 'dbg_debug')]['count'] == 1
    assert ed[('main_agent', 'dbg_debug')]['kind'] == 'entry' and ed[('main_agent', 'dbg_debug')]['count'] == 1


def test_debug_failure_needs_a_failure_report(tmp_path):
    """A diagnose-only report with `NEXT: check` is done; `BLOCKED:` is failed (flow.json dbg_debug `fail_re`)."""
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.runner(f'{TASKRUN} --tier smoke', handback='smoke FAIL', results='err')
    sim.agent('debug', 'debug C04 failure' + chr(10) + 'Observed: x', [('Bash', dict(command='cargo test'))],
              handback='Root cause: x' + chr(10) + 'NEXT: check')
    nodes, _ed = tpos._parts(tpos._snap(sim, tmp_path)[1])
    assert nodes['dbg_debug']['state'] == 'done' and nodes['dbg_debug']['fails'] == 0
    sim.agent('debug', 'debug C05 failure' + chr(10) + 'Observed: x', [('Bash', dict(command='cargo test'))],
              handback='BLOCKED: no repro')
    nodes, _ed = tpos._parts(tpos._snap(sim, tmp_path / 's2')[1])
    assert nodes['dbg_debug']['state'] == 'failed' and nodes['dbg_debug']['fails'] == 1
    flow = json.loads((hs.SERVER.parent / 'flow.json').read_text(encoding='utf-8'))
    assert 'pass_re' not in next(n for n in flow['nodes'] if n['id'] == 'dbg_debug')


def test_testset_wrong_debug_report_is_a_handoff_not_a_failure(tmp_path):
    """external run #60 13:50: debug t51 ended `TESTSET-WRONG V11 ...`, `Verdict: FAIL (testset-side)` and `NEXT: plan V11 —
    TESTSET-WRONG ...`. That is a valid hand-off: Debug stays done (not red) and the TESTSET-WRONG edge to Re-plan is lit."""
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    td = f'.laiath/tasks/{hs.TASK}'
    sim.agent('debug', f'SUBTASK: t51\nSweep FAIL at HEAD f2fb10f4: C04 smoke gpu FAIL 75 /work/laiath/{td}/runs/C04.log',
              [('Bash', dict(command='tail -80 .laiath/tmp/C04.log'))],
              handback=f'### Fix Applied\n- None.\n\nTESTSET-WRONG C04 `{td}/plan.md:309`: the requirement `reused(O1) > 0` '
                       'cannot be met with the case\'s prompt and settings.\n\n### Verification\n- Verdict: FAIL '
                       f'(testset-side).\n\nNEXT: plan C04 — TESTSET-WRONG {td}/plan.md:309 (contradicts state.rs:155-165)'
                       f'; checked against /work/laiath/{td}/runs/C04.log')
    sim.agent('plan', f'SUBTASK: t52\nTESTSET-WRONG C04 {td}/plan.md:309 — make the prompt multi-chunk',
              [('Edit', dict(file_path='validation-testset.yaml'))], running=True, results='pending')
    nodes, ed = tpos._parts(tpos._snap(sim, tmp_path)[1])
    assert nodes['dbg_debug']['state'] == 'done' and nodes['dbg_debug']['fails'] == 0
    assert ed[('dbg_debug', 'fix_plan')]['count'] == 1 and nodes['fix_plan']['state'] == 'running'


def test_nohup_smoke_poll_error_without_fail_row_is_not_a_failure(tmp_path):
    """A runner's later `sleep; tail; pgrep` poll of a nohup smoke sweep exits 1 once the sweep has ended (pgrep finds
    nothing). Only a sweep-table FAIL row in a later poll fails the smoke, not the poll's own exit status."""
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    td = f'.laiath/tasks/{hs.TASK}'
    vs = 'python .laiath/scripts/validation_status.py'
    sim.agent('runner', f'SUBTASK: t34\nRun the smoke sweep: `{vs} run {td} --tier smoke`.',
              [('Bash', dict(command=f'nohup {vs} run {td} --tier smoke > .laiath/tmp/s.log 2>&1 &\nsleep 240; tail -5 .laiath/tmp/s.log')),
               ('Bash', dict(command='sleep 240; tail -5 .laiath/tmp/s.log; pgrep -f "validation_status.py run"'))],
              results=['(Bash completed with no output)',
                       ('err', 'C03 smoke local PASS 4 -\nC04 smoke gpu PASS 363 -\ngate_ready=false\nExit code 1')],
              handback='smoke: all PASS')
    nodes, _ed = tpos._parts(tpos._snap(sim, tmp_path)[1])
    assert nodes['smoke']['runs'] == 1 and nodes['smoke']['fails'] == 0


def test_first_attributed_act_draws_no_entry_edge(tmp_path):
    """The start is implicit: a plain run has no counted `entry` edge (count > 0), only the count-0 `into_current` entry
    into the position node (WP36, D46a); the talk edge is present with the sim's two user records."""
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 2)
    _review(sim, 'abc123')
    _p, snap = tpos._snap(sim, tmp_path)
    nodes, ed = tpos._parts(snap)
    ent = [e for e in snap['flow']['edges'] if e['kind'] == 'entry']
    assert [e for e in ent if e['count'] > 0] == []
    assert [e['to'] for e in ent] == snap['flow']['position'] and all(
        e['count'] == 0 and e['by_user'] == 0 and e['state'] == 'idle' and not e['current'] and e['into_current'] for e in ent)
    talk = ed[('end_user', 'main_agent')]
    assert talk['kind'] == 'talk' and talk['count'] == 2 and talk['state'] == 'active'  # WP30c: the sim's two user records (start, end)
    assert nodes['end_user']['state'] == nodes['main_agent']['state'] == 'external'
    assert nodes['end_user']['group'] == 'external' and nodes['main_agent']['runs'] == 0


def test_flow_without_external_nodes_has_no_talk_or_entry_edges(tmp_path):
    sys.path.insert(0, str(hs.SERVER.parent))
    import collect
    import flow_state
    import server
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('debug', 'debug a user report' + chr(10) + 'Observed: x', [('Bash', dict(command='cargo test'))],
              handback=hs.FIXED('C04'))
    sim.main_bash(f'{TASKRUN} C04')
    sim.flush()
    flow = json.loads((hs.SERVER.parent / 'flow.json').read_text(encoding='utf-8'))
    ctx = collect.load_ctx(server.parse_args(sim.args('--out', str(tmp_path / 'o'))))
    kinds = {e['kind'] for e in flow_state.compute(ctx, flow)['flow']['edges'] if e['to'] == 'dbg_debug'}
    assert 'entry' in kinds
    flow['nodes'] = [n for n in flow['nodes'] if not n.get('external')]
    out = flow_state.compute(collect.load_ctx(server.parse_args(sim.args('--out', str(tmp_path / 'o')))), flow)['flow']
    assert not [e for e in out['edges'] if e['kind'] in ('talk', 'entry')]
    assert not [n for n in out['nodes'] if n['group'] == 'external']


# ---- FIX32: precise smoke exit evidence, bypass consumes evidence, plan path suffix, code-gate exclude

def _smoke_then_debug(tmp_path, result, prompt='debug a user report'):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.runner(f'{TASKRUN} --tier smoke', handback='smoke done', results=result)
    sim.agent('debug', prompt + chr(10) + 'Observed: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    sim.main_bash(f'{TASKRUN} C04')
    return tpos._parts(tpos._snap(sim, tmp_path)[1])


def test_smoke_fail_line_marks_failed_and_carries_debug(tmp_path):
    nodes, ed = _smoke_then_debug(tmp_path, 'V08 FAIL exit=1 100s log=x')
    assert nodes['smoke']['fails'] == 1 and ed[('smoke', 'dbg_debug')]['count'] == 1


def test_smoke_script_text_exit_is_not_a_failure(tmp_path):
    nodes, ed = _smoke_then_debug(tmp_path, 'V01 PASS exit=0 3s' + chr(10) + '  *) echo bad >&2; exit 2 ;;')
    assert nodes['smoke']['fails'] == 0
    assert ed[('smoke', 'dbg_debug')]['count'] == 0 and ed[('main_agent', 'dbg_debug')]['count'] == 1


def test_smoke_timeout_exit_minus_one_is_failed(tmp_path):
    nodes, _ed = _smoke_then_debug(tmp_path, 'V08 FAIL exit=-1 600s log=x')
    assert nodes['smoke']['fails'] == 1


def test_bypass_over_evidence_edge_carries_one_act(tmp_path):
    """fix_plan -> (fix_implement never ran) -> Fix-verify: the FIX-brief evidence of one plan act is consumed by the first
    bypassed act only (flow copy: Fix-verify detect without its `after` gate, so it can run with no earlier debug/FIX)."""
    sys.path.insert(0, str(hs.SERVER.parent))
    import collect
    import flow_state
    import server
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('plan', f'revise .laiath/tasks/{hs.TASK}/plan.md', [('Edit', dict(file_path='plan.md'))],
              handback='plan revised; wrote wp/FIX1.md')
    sim.main_bash(f'{TASKRUN} C04')
    sim.main_bash(f'{TASKRUN} C05')
    sim.flush()
    flow = json.loads((hs.SERVER.parent / 'flow.json').read_text(encoding='utf-8'))
    for n in flow['nodes']:
        if n['id'] == 'dbg_fix_verify':
            for d in n['detect']:
                d.pop('after', None)
    out = flow_state.compute(collect.load_ctx(server.parse_args(sim.args('--out', str(tmp_path / 'o')))), flow)['flow']
    assert next(n for n in out['nodes'] if n['id'] == 'fix_plan')['runs'] == 1
    assert next(n for n in out['nodes'] if n['id'] == 'dbg_fix_verify')['runs'] == 2
    byp = [e for e in out['edges'] if e['kind'] == 'bypass' and e['from'] == 'fix_plan' and e['to'] == 'dbg_fix_verify']
    assert sum(e['count'] for e in byp) == 1


def test_plan_append_to_plan_md_bak_is_not_plan_touch(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    sim.agent('plan', f'note for .laiath/tasks/{hs.TASK}', [('Bash', dict(command=f'cat >> .laiath/tasks/{hs.TASK}/plan.md.bak <<EOF'))],
              handback='noted')
    nodes, _ed = tpos._parts(tpos._snap(sim, tmp_path)[1])
    assert nodes['fix_plan']['runs'] == 0 and nodes['plan']['runs'] == 1


def test_code_gate_prompt_mentioning_uncommitted_working_tree_still_counts(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('debug', 'debug C04 failure' + chr(10) + 'Observed: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    sim.main_bash(f'{TASKRUN} C04')
    sim.agent('check', 'CHECK-MODE: review abc' + chr(10) + 'The uncommitted working-tree files are not yours.',
              [('Read', dict(file_path='a.rs')), hs.mf.record_call('review', 'clear')], handback=hs.CHECK_CLEAR)
    nodes, _ed = tpos._parts(tpos._snap(sim, tmp_path)[1])
    assert nodes['dbg_code_gate']['runs'] == 1


# ---- L53 (WP36, plan D46a): Main -> each credited position node, `into_current`

def _entries(snap):
    return {e['to']: e for e in snap['flow']['edges'] if e['kind'] == 'entry'}


def _dbg(sim, prompt='debug a user report', **kw):
    sim.agent('debug', prompt + chr(10) + 'Observed: x', [('Bash', dict(command='cargo test'))], **kw)


def _base_review(tmp_path, elapsed=4000):
    sim = hs.Sim(tmp_path / 'w', elapsed=elapsed)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    _review(sim, 'abc123')
    return sim


def test_l53a_parallel_running_entries_both_lit(tmp_path):
    sim = _base_review(tmp_path)
    _dbg(sim, running=True)
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/FIX9.md', [('Edit', dict(file_path='c.rs'))], running=True)
    _p, snap = tpos._snap(sim, tmp_path)
    en = _entries(snap)
    assert set(snap['flow']['position']) == {'dbg_debug', 'fix_implement'}
    for t in ('dbg_debug', 'fix_implement'):
        assert en[t]['state'] == 'active' and en[t]['current'] and en[t]['into_current'] and en[t]['count'] == 1, (t, en[t])
    assert not [e for k, e in en.items() if k not in ('dbg_debug', 'fix_implement') and e['into_current']]


def _smoke_fail(sim):
    sim.runner(f'{TASKRUN} --tier smoke', handback='smoke FAIL', results='err')


def test_l53b_running_step_over_flow_edge_after_entry_run(tmp_path):
    sim = _base_review(tmp_path)
    _dbg(sim, handback=hs.FIXED('C04'))  # entry run (user report, no in-flow cause)
    sim.main_bash(f'{TASKRUN} C04')
    _smoke_fail(sim)
    _dbg(sim, 'debug C04 failure', running=True)  # carried by smoke -> dbg_debug (fail)
    _p, snap = tpos._snap(sim, tmp_path)
    _n, ed = tpos._parts(snap)
    en = ed[('main_agent', 'dbg_debug')]
    assert snap['flow']['position'] == ['dbg_debug']
    assert en['state'] == 'traversed' and not en['current'] and en['into_current'] and en['count'] == 1
    assert ed[('smoke', 'dbg_debug')]['state'] == 'active' and ed[('smoke', 'dbg_debug')]['current']


def test_l53b2_two_running_acts_older_entry_newer_flow_edge(tmp_path):
    sim = _base_review(tmp_path)
    _dbg(sim, running=True)  # older: by entry
    _smoke_fail(sim)
    _dbg(sim, 'debug C04 failure', running=True)  # newer: by the smoke fail edge
    _p, snap = tpos._snap(sim, tmp_path)
    _n, ed = tpos._parts(snap)
    en = ed[('main_agent', 'dbg_debug')]
    assert en['state'] == 'traversed' and not en['current'] and en['into_current'] and en['count'] == 1
    assert ed[('smoke', 'dbg_debug')]['state'] == 'active' and ed[('smoke', 'dbg_debug')]['current']


def test_l53c_finished_last_step_carried_by_entry(tmp_path):
    sim = _base_review(tmp_path)
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/FIX9.md', [('Edit', dict(file_path='c.rs'))], handback='FIX9 done')
    _p, snap = tpos._snap(sim, tmp_path)
    en = _entries(snap)['fix_implement']
    assert snap['flow']['position'] == ['fix_implement']
    assert en['state'] == 'traversed' and en['current'] and en['into_current'] and en['count'] == 1


def test_l53c2_position_over_flow_edge_gets_one_count0_entry(tmp_path):
    sim = _base_review(tmp_path)
    _smoke_fail(sim)
    _dbg(sim, 'debug C04 failure', handback=hs.FIXED('C04'))
    _p, snap = tpos._snap(sim, tmp_path)
    en = [e for e in snap['flow']['edges'] if e['kind'] == 'entry']
    assert snap['flow']['position'] == ['dbg_debug'] and len(en) == 1
    e = en[0]
    assert (e['to'], e['count'], e['by_user'], e['state'], e['current'], e['into_current']) == ('dbg_debug', 0, 0, 'idle', False, True)


def test_l53e_first_running_act_has_no_entry(tmp_path):
    """Accepted limit L-i: the session's first act has no carrier at all."""
    sim = hs.Sim(tmp_path / 'w', elapsed=120)
    sim.agent('plan', 'Level 1 design for sim-task', [('Read', dict(file_path='prd.md'))], running=True)
    _p, snap = tpos._snap(sim, tmp_path)
    assert snap['flow']['position'] == ['plan'] and _entries(snap) == {}


def test_l53f_node_without_in_edges_gets_no_entry(tmp_path):
    """Accepted limit L-ii: a position node with no flow.json in-edge is never credited."""
    sys.path.insert(0, str(hs.SERVER.parent))
    import collect
    import flow_state
    import server
    sim = _base_review(tmp_path)
    _dbg(sim, running=True)
    sim.flush()
    flow = json.loads((hs.SERVER.parent / 'flow.json').read_text(encoding='utf-8'))
    args = server.parse_args(sim.args('--out', str(tmp_path / 'o')))
    out = flow_state.compute(collect.load_ctx(args), flow)['flow']
    assert out['position'] == ['dbg_debug'] and [e for e in out['edges'] if e['kind'] == 'entry' and e['into_current']]
    flow['edges'] = [e for e in flow['edges'] if e['to'] != 'dbg_debug']
    out = flow_state.compute(collect.load_ctx(args), flow)['flow']
    assert out['position'] == ['dbg_debug'] and not [e for e in out['edges'] if e['kind'] == 'entry' and e['to'] == 'dbg_debug']
