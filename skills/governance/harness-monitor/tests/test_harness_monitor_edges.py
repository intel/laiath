# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP14 (L22): flow edges light only the edge being traversed now (plan R2.3 / D14)."""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402

PAGE = hs.SERVER.parent / 'static' / 'index.html'


def _edges(root, sim, tmp_path):
    out = tmp_path / 'out'
    r = subprocess.run([sys.executable, str(hs.SERVER), '--once', '--out', str(out), *sim.args()],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    snap = json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))
    return {(e['from'], e['to']): e for e in snap['flow']['edges']}


def test_s4_single_active_edge(tmp_path):
    sim = hs.build_scenario('S4', tmp_path / 'w')
    ed = _edges(None, sim, tmp_path)
    assert all('state' in e and 'count' in e for e in ed.values())
    assert [k for k, e in ed.items() if e['state'] == 'active' and e['kind'] != 'talk'] == [('smoke', 'dbg_debug')]
    assert ed[('full', 'dbg_debug')]['state'] == 'idle'
    assert ed[('result_review', 'dbg_debug')]['state'] == 'idle'
    assert ed[('implement', 'code_review')]['state'] == 'traversed'
    assert ed[('implement', 'code_review')]['count'] >= 1


def test_s7_no_active_edge(tmp_path):
    sim = hs.build_scenario('S7', tmp_path / 'w')
    ed = _edges(None, sim, tmp_path)
    assert not [k for k, e in ed.items() if e['state'] == 'active' and e['kind'] != 'talk']
    assert any(e['state'] == 'traversed' for e in ed.values())


def test_parallel_entry_falls_back_to_largest_start(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._impl_phase(sim, 1)
    sim.agent('check', 'CHECK-MODE: review abc123', [('Read', dict(file_path='a.rs')), hs.mf.record_call('review', 'clear')],
              handback=hs.CHECK_CLEAR, dur=300.0)
    sim.t -= 250.0  # smoke is dispatched while the review is still running
    sim.runner(f'{hs.TASKRUN} --tier smoke', handback='smoke ok')
    sim.flush()
    ed = _edges(None, sim, tmp_path)
    assert ed[('code_review', 'smoke')]['count'] == 1
    assert ed[('implement', 'code_review')]['count'] == 1


def test_render_flow_no_group_based_edges():
    t = PAGE.read_text(encoding='utf-8')
    body = t[t.index('function renderFlow'):]
    body = body[:body.index('\nfunction ', 10)]
    assert 'active[a.group]' not in body
    assert "'edge e-'" in body


def test_fix26_headless_not_mine_edge_and_replan_detectors(tmp_path):
    """A headless implement (no SubagentHandback) reporting NOT-MINE lights its edge from its last assistant text;
    a plan spawn citing LINT-TESTSET after implement, or TESTSET-WRONG after debug, is a Re-plan run."""
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._impl_phase(sim, 1)
    aid = sim.agent('implement', 'SUBTASK: t9\nWP-BRIEF: x', [('Edit', dict(file_path='f.rs'))], dur=60.0)
    f = sim.sub / f'agent-{aid}.jsonl'
    with open(f, 'a', encoding='utf-8') as fh:
        fh.write(hs.mf._jl([hs.mf._asst(sim.t - 5, 'm_final', [{'type': 'text', 'text': 'NOT-MINE: FAIL -> debug .laiath/tmp/x.log'}])]))
    os.utime(f, (sim.now - 900, sim.now - 900))  # the appended text must not make the sender look still running (D30)
    sim.agent('plan', 'LINT-TESTSET V10 unknown-key', handback='plan ok')
    sim.agent('debug', 'debug V19', [('Read', dict(file_path='a.rs'))], handback='NEXT: plan V19 - TESTSET-WRONG')
    sim.agent('plan', 'testset wrong: TESTSET-WRONG V19 in plan.yaml:553', handback='plan ok')
    sim.flush()
    ed = _edges(None, sim, tmp_path)
    assert ('implement', 'dbg_debug') not in ed and ed[('main_agent', 'dbg_debug')]['count'] == 1  # R8: a WP NOT-MINE is a main-agent entry
    assert ed[('dbg_debug', 'fix_plan')]['count'] == 1


def _debug_nodes(tmp_path, handback):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._impl_phase(sim, 1)
    sim.runner(f'{hs.TASKRUN} --tier smoke', handback='smoke FAIL', results='err')
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Read', dict(file_path='a.rs'))], handback=handback)
    sim.flush()
    out = tmp_path / 'out'
    r = subprocess.run([sys.executable, str(hs.SERVER), '--once', '--out', str(out), *sim.args()],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return {n['id']: n for n in json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))['flow']['nodes']}


def test_fix44_debug_fail_re_only_suppressed_by_next_line_testset_wrong(tmp_path):
    nd = _debug_nodes(tmp_path / 'a', 'CANNOT-FIX C04 (not TESTSET-WRONG)')
    assert nd['dbg_debug']['fails'] == 1 and nd['dbg_debug']['state'] == 'failed'
    nd = _debug_nodes(tmp_path / 'b', 'It is not CANNOT-FIX.\nNEXT: plan V13 — TESTSET-WRONG prd.md:198')
    assert nd['dbg_debug']['fails'] == 0


def test_fix26_revision_of_written_plan_is_replan(tmp_path):
    """Before this task's first implement, a plan spawn that rewrites a plan.md is design (D37), as is a L2-RT spawn.
    Counts: all four spawns are on `plan` (the L2-RT one falls to the plan detect with no review activity before it), so plan 4, fix_plan 0, plan_review 0."""
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    t = '.laiath/tasks/10-01-x'
    sim.agent('plan', f'Level-1 design. Task dir: {t}', [('Write', dict(file_path=f'{t}/plan.md'))], handback='ok')
    sim.agent('plan', f'L2-RT. Task dir: {t}', [('Edit', dict(file_path=f'{t}/plan.md'))], handback='ok')
    sim.agent('plan', f'Round 2 for {t}', [('Edit', dict(file_path=f'{t}/plan.md'))], handback='ok')
    t2 = '.laiath/tasks/10-02-y'  # a second task's first design stays Plan (design) even though the session already planned
    sim.agent('plan', f'Level-1 design. Task dir: {t2} (see also {t})', [('Write', dict(file_path=f'{t2}/plan.md'))], handback='ok')
    sim.flush()
    out = tmp_path / 'out'
    r = subprocess.run([sys.executable, str(hs.SERVER), '--once', '--out', str(out), *sim.args()],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    nodes = {n['id']: n for n in json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))['flow']['nodes']}
    assert nodes['plan']['runs'] == 4 and nodes['fix_plan']['runs'] == 0 and nodes['plan_review']['runs'] == 0


def test_l2rt_plan_on_plan_node(tmp_path):
    """C-LOOP (WP16): an L2-RT plan spawn after a red-team lands on `plan` (edge plan_review -> plan), and the re-plan
    analogue on `fix_plan` (edge fix_plan_review -> fix_plan); `window_as` keeps the review window, so the probe stays
    on the review node and the implement still enters from it."""
    import test_harness_monitor_position as tpos
    task = hs.TASK
    probe = f'python .laiath/scripts/validation_status.py probe .laiath/tasks/{task}'
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    sim.agent('plan', 'Level 1 design for sim-task', [('Write', dict(file_path='plan.md'))], handback='plan done')
    sim.agent('red-team', 'Red-team the testset (testset mode)', [('Read', dict(file_path='ts.yaml'))],
              handback='VERDICT: 0 BLOCK, 0 HIGH')
    sim.agent('plan', 'L2-RT dispose RT-DISPOSE C01', [('Edit', dict(file_path='plan.md'))], handback='disposed')
    sim.main_bash(probe)
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{task}/wp/WP1.md', [('Edit', dict(file_path='w1.rs'))], handback='WP1 done')
    nodes, ed = tpos._parts(tpos._snap(sim, tmp_path / 'a')[1])
    assert nodes['plan']['runs'] == 2 and nodes['plan_review']['runs'] == 2 and nodes['implement']['runs'] == 1
    assert ed[('plan_review', 'plan')]['count'] == 1 and ed[('plan_review', 'plan')]['kind'] == 'return'
    assert ed[('plan_review', 'implement')]['count'] == 1
    # re-plan row (RT-39)
    sim = hs.Sim(tmp_path / 'w2', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('check', 'CHECK-MODE: review abc9', [('Read', dict(file_path='a.rs'))], handback='FINDING HIGH contract-wrong x')
    sim.agent('plan', 'Re-plan after review: rewrite the approach', [('Edit', dict(file_path='plan.md'))], handback='replanned')
    sim.agent('red-team', 'Red-team the testset (testset mode)', [('Read', dict(file_path='ts.yaml'))],
              handback='VERDICT: 0 BLOCK, 0 HIGH')
    sim.agent('plan', 'L2-RT dispose RT-DISPOSE C01', [('Edit', dict(file_path='plan.md'))], handback='disposed')
    sim.runner(probe, prompt='run validation_status.py probe')
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{task}/wp/WP9.md', [('Edit', dict(file_path='w9.rs'))], handback='WP9 done')
    nodes, ed = tpos._parts(tpos._snap(sim, tmp_path / 'b')[1])
    assert nodes['fix_plan']['runs'] == 2 and nodes['fix_plan_review']['runs'] == 2 and nodes['fix_implement']['runs'] == 0
    assert ed[('fix_plan_review', 'fix_implement')]['count'] == 0
    assert ed[('fix_plan_review', 'fix_plan')]['count'] == 1 and ed[('fix_plan_review', 'fix_plan')]['kind'] == 'return'


# ---- WP17: Build+ULT / FIX implement -> debug edges read `self-test FAIL (NOT-MINE)`, with a legend note (V08);
# the WP Implement -> Debug edge is legacy (a WP runs no tests, implement.md), unlabelled

NOTE = ('the Build+ULT stage (a FIX brief: on its own rows) runs the ULT rows; a row it cannot get green '
        '(FAIL or INCONCLUSIVE) comes back as NOT-MINE -> debug')
LABEL = 'self-test FAIL (NOT-MINE)'
_NM = 'WP done\n| C04 | t::c04 | run C04 | NOT-MINE: FAIL -> debug logs/C04.log |'


def test_not_mine_edge_label_note(tmp_path):
    import test_harness_monitor_position as tpos
    flow = json.loads((hs.SERVER.parent / 'flow.json').read_text(encoding='utf-8'))
    fe = {(e['from'], e['to']): e for e in flow['edges']}
    assert ('implement', 'dbg_debug') not in fe and ('fix_implement', 'dbg_debug') not in fe  # R8: removed edges
    for k in (('build_ult', 'dbg_debug'), ('dbg_build_ult', 'dbg_debug')):
        assert fe[k]['label'] == LABEL and fe[k]['from_re'] == r'NOT-MINE:\s*(?:FAIL|INCONCLUSIVE)' and 'NOT-MINE -> debug' in fe[k]['note']
    assert fe[('build_ult', 'dbg_debug')]['note'] == NOTE
    task = hs.TASK
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{task}/wp/WP-BUILD-ULT.md', [('Bash', dict(command='pytest -q'))], handback=_NM)
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    _n, ed = tpos._parts(tpos._snap(sim, tmp_path / 'a')[1])
    assert ('implement', 'dbg_debug') not in ed
    e = ed[('build_ult', 'dbg_debug')]
    assert e['count'] == 1 and e['kind'] == 'fail' and e['label'] == LABEL
    # RT-53: a re-plan lands the implement on fix_implement; its NOT-MINE goes to debug over the fix_implement edge
    sim = hs.Sim(tmp_path / 'w2', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('check', 'CHECK-MODE: review abc9', [('Read', dict(file_path='a.rs'))], handback='FINDING HIGH contract-wrong x')
    sim.agent('plan', 'Re-plan after review: rewrite the approach', [('Edit', dict(file_path='plan.md'))], handback='replanned')
    sim.agent('red-team', 'Red-team the testset (testset mode)', [('Read', dict(file_path='ts.yaml'))],
              handback='VERDICT: 0 BLOCK, 0 HIGH')
    sim.agent('plan', 'L2-RT dispose RT-DISPOSE C01', [('Edit', dict(file_path='plan.md'))], handback='disposed')
    sim.runner(f'python .laiath/scripts/validation_status.py probe .laiath/tasks/{task}', prompt='run validation_status.py probe')
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{task}/wp/WP-BUILD-ULT.md', [('Bash', dict(command='pytest -q'))], handback=_NM)
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    nodes, ed = tpos._parts(tpos._snap(sim, tmp_path / 'b')[1])
    assert nodes['fix_implement']['runs'] == 0 and nodes['implement']['runs'] == 1  # R8: the NOT-MINE stage is Build+ULT, not an implement run
    assert ('implement', 'dbg_debug') not in ed
    e = ed[('build_ult', 'dbg_debug')]
    assert e['count'] == 1 and e['kind'] == 'fail' and e['label'] == LABEL


_LEG = r"""
function walk(n,f){f(n);n.children.forEach(c=>walk(c,f));}
const svg=ids.flowwrap.children[0],leg=[],lbl=[],titles=[];
walk(ids.flowwrap,n=>{if(n.className==='legend')n.children.forEach(c=>leg.push(c.textContent));});
let prev=null;walk(svg,n=>{if(n.tag==='rect'&&n.attrs['class']==='elbg')prev='R';else if(n.tag==='text'&&prev==='R'){lbl.push(n.textContent);prev=null;}
 if((n.tag==='line'||n.tag==='path')&&n.attrs['data-from']&&n.children[0])titles.push([n.attrs['data-from'],n.attrs['data-to'],n.children[0].textContent]);});
console.log(JSON.stringify({leg,lbl,titles}));
"""


def _legend_dom(snap_path, tmp_path, name, edit=None):
    import shutil
    import pytest
    import test_harness_monitor_page as tp
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    snap = json.loads(Path(snap_path).read_text(encoding='utf-8'))
    if edit:
        edit(snap['flow']['edges'])
    sp = tmp_path / (name + '.json')
    sp.write_text(json.dumps(snap), encoding='utf-8')
    page = tmp_path / (name + '.html')
    subprocess.run([sys.executable, str(hs.SERVER.parent / 'render_static.py'), '--snapshot', str(sp), '--out', str(page)],
                   check=True, timeout=60)
    r = subprocess.run([node, '-e', tp._STUB[:tp._STUB.index('function walk')] + _LEG, str(page)],
                       capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_not_mine_legend_note(tmp_path):
    import test_harness_monitor_position as tpos
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sp, _snap = tpos._snap(sim, tmp_path)
    d = _legend_dom(sp, tmp_path, 'real')
    assert sum(1 for t in d['leg'] if t == f'{LABEL}: {NOTE}') == 1
    assert any(f == 'build_ult' and t == 'dbg_debug' and NOTE in x for f, t, x in d['titles'])
    assert d['lbl'].count(LABEL) == 2  # RT-50: one drawn label per edge
    n_real = len(d['leg'])

    def sentinel(edges):
        for e in edges:
            if e.get('note'):
                e['label'], e['note'] = 'L-SENTINEL', 'N-SENTINEL'
    d = _legend_dom(sp, tmp_path, 'sent', sentinel)
    assert sum(1 for t in d['leg'] if t == 'L-SENTINEL: N-SENTINEL') == 1
    assert not any('runs the ULT rows' in t for t in d['leg'])

    def strip(edges):
        for e in edges:
            e.pop('note', None)
    d = _legend_dom(sp, tmp_path, 'nonote', strip)
    assert len(d['leg']) == n_real - 2
    assert not any(f'{LABEL}:' in t for t in d['leg'])
