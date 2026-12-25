# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Debug-loop layout task: the fix-loop order in the workflow docs (code gate before the regression sweep)."""
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]

OLD_PHRASES = [
    "commit, then the code gate",
    "after each promoted fix commit",
    "after the commit and a clear code gate",
    "later fix commits get a delta `CHECK-MODE: review <HEAD>` (code gate)",
    "Review code only when HEAD is past R",
]
DOCS = ['CLAUDE.md', '.claude/agents/check.md', '.claude/commands/laiath/validation-testset.md',
        'skills/governance/harness-monitor-flow/SKILL.md']


def _read(rel):
    return (REPO / rel).read_text(encoding='utf-8')


def test_fix_loop_order_in_docs():
    claude = _read('CLAUDE.md')
    start = claude.index('- **Fix loop:')
    bullet = claude[start:claude.index('\n- ', start + 1)]
    q7 = 'git commit-tree "$(git write-tree)" -p HEAD'
    assert q7 in bullet
    i = bullet.index('then the code gate on the uncommitted fix')  # Q1
    for quote in ['then once it is clear one `run <task> --stale --target <ids>` regression sweep',  # Q3
                  'then promote', '`run <task> --remaining`']:
        j = bullet.find(quote, i + 1)
        assert j > i, quote
        i = j
    assert 'the flow resumes at the step the loop left from' in bullet  # Q4
    check = _read('.claude/agents/check.md')
    assert 'main dispatches `review <S>`' in check  # Q5
    assert 'neither R nor its parent `R^` is an ancestor of HEAD' in check  # Q6
    for rel in DOCS:
        text = _read(rel)
        for phrase in OLD_PHRASES:
            assert phrase not in text, (rel, phrase)


# ---- WP2a: flow.json has one debug loop row in the user's order, with return edges to every origin ----
import json  # noqa: E402
import sys  # noqa: E402
import pytest  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402
import test_harness_monitor_position as tpos  # noqa: E402

FLOW = REPO / 'skills/governance/harness-monitor/scripts/flow.json'
LOOP = ['dbg_debug', 'fix_plan', 'fix_plan_review', 'fix_implement', 'dbg_build_ult', 'dbg_fix_verify', 'dbg_code_gate',
        'dbg_rerun_stale', 'dbg_promote_commit']
TASKRUN = hs.TASKRUN
PIN = 'git commit-tree "$(git write-tree)" -p HEAD -m pin'
PROMOTE = f'python .laiath/scripts/validation_status.py promote .laiath/tasks/{hs.TASK} --target C04 && git commit -m fix1'


def _flow():
    return json.loads(FLOW.read_text(encoding='utf-8'))


def test_debug_loop_single_row_order():
    f = _flow()
    nodes = {n['id']: n for n in f['nodes']}
    assert not [n for n in f['nodes'] if n['group'] == 'fixloop']
    assert [nodes[i]['group'] for i in LOOP] == ['debug'] * 9
    assert len({nodes[i]['y'] for i in LOOP}) == 1
    xs = [nodes[i]['x'] for i in LOOP]
    assert xs == sorted(set(xs))
    nxt = {(e['from'], e['to']) for e in f['edges'] if e['kind'] == 'next'}
    for a, b in [('dbg_fix_verify', 'dbg_code_gate'), ('dbg_code_gate', 'dbg_rerun_stale'),
                 ('dbg_rerun_stale', 'dbg_promote_commit')]:
        assert (a, b) in nxt
    keys = {(e['from'], e['to']) for e in f['edges']}
    for gone in [('dbg_promote_commit', 'dbg_code_gate'),
                 ('dbg_code_gate', 'full'), ('dbg_fix_verify', 'dbg_rerun_stale')]:
        assert gone not in keys


def test_return_edges_cover_every_origin():
    f = _flow()
    main = {n['id'] for n in f['nodes'] if n['group'] == 'main'}
    entering = {e['from'] for e in f['edges'] if e['to'] in LOOP and e['from'] in main}
    returns = {e['to'] for e in f['edges'] if e['from'] == 'dbg_promote_commit' and e['kind'] == 'return'}
    # R8 D24: no Implement -> Debug edge, but a mid-implement fix loop still returns to Implement
    assert returns == entering | {'implement'}
    out = {e['to'] for e in f['edges'] if e['from'] in LOOP and e['to'] not in LOOP}
    assert out == returns
    # C-REPLAN: an implement-origin re-plan returns to Implement from the re-plan nodes themselves
    replan = {(e['from'], e['to']): e['kind'] for e in f['edges']
              if e['from'] in LOOP and e['to'] in main and e['from'] != 'dbg_promote_commit'}
    assert replan == {('fix_plan', 'implement'): 'return', ('fix_plan_review', 'implement'): 'return'}


def _review(sim, sha):
    sim.agent('check', f'CHECK-MODE: review {sha}', [('Read', dict(file_path='a.rs')), hs.mf.record_call('review', 'clear')],
              handback=hs.CHECK_CLEAR)


def _fix(sim):
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/FIX1.md', [('Edit', dict(file_path='c.rs'))],
              handback='FIX1 done')


def _stray_bypass(snap):
    """Bypass edges in or out of the debug loop, other than the ones drawn over the skipped loop Build+ULT (R8)."""
    return [e for e in snap['flow']['edges'] if e['kind'] == 'bypass' and e.get('count')
            and (e['from'] in LOOP or e['to'] in LOOP) and e.get('skipped') != ['dbg_build_ult']]


def _snap_parts(sim, tmp_path):
    _p, snap = tpos._snap(sim, tmp_path)
    nodes, ed = tpos._parts(snap)
    return snap, nodes, ed


def test_debug_loop_new_order_edges(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.runner(f'{TASKRUN} --tier smoke', handback='smoke FAIL', results='err')
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    sim.main_bash(f'{TASKRUN} C04')
    sim.main_bash(PIN)
    _review(sim, 'abc100')
    sim.main_bash(f'{TASKRUN} --stale --target C04')
    sim.main_bash(PROMOTE)
    snap, nodes, ed = _snap_parts(sim, tmp_path)
    for k in [('dbg_debug', 'dbg_fix_verify'), ('dbg_fix_verify', 'dbg_code_gate'), ('dbg_code_gate', 'dbg_rerun_stale'),
              ('dbg_rerun_stale', 'dbg_promote_commit')]:
        assert ed[k]['count'] == 1, k
    assert _stray_bypass(snap) == []
    # R8: no loop Build+ULT ran, so the debug -> Fix-verify hop is the synthetic bypass over it
    assert ed[('dbg_debug', 'dbg_fix_verify')]['kind'] == 'bypass' and ed[('dbg_debug', 'dbg_fix_verify')]['skipped'] == ['dbg_build_ult']
    assert nodes['dbg_code_gate']['runs'] == 1 and nodes['dbg_promote_commit']['runs'] == 1
    assert nodes['code_review']['runs'] == 0  # the pin (git commit-tree) is not a commit: no early promote act


def test_pin_message_with_commit_word_is_no_promote(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.runner(f'{TASKRUN} --tier smoke', handback='smoke FAIL', results='err')
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    sim.main_bash(f'{TASKRUN} C04')
    sim.main_bash('git commit-tree "$(git write-tree)" -p HEAD -m "fix commit regex"')
    sim.main_bash('pre-commit run --all-files')
    _review(sim, 'abc100')
    sim.main_bash(f'{TASKRUN} --stale --target C04')
    sim.main_bash(PROMOTE)
    _snap, nodes, ed = _snap_parts(sim, tmp_path)
    assert nodes['dbg_promote_commit']['runs'] == 1
    assert nodes['dbg_code_gate']['runs'] == 1
    assert ed[('dbg_code_gate', 'dbg_rerun_stale')]['count'] == 1


def test_fix_brief_loop_code_gate_in_loop(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    _review(sim, 'abc100')
    _fix(sim)
    sim.main_bash(f'{TASKRUN} C04')
    sim.main_bash(PIN)
    _review(sim, 'abc200')
    _snap, nodes, ed = _snap_parts(sim, tmp_path)
    assert nodes['code_review']['runs'] == 1
    assert nodes['dbg_code_gate']['runs'] == 1
    assert ed[('dbg_fix_verify', 'dbg_code_gate')]['count'] == 1


def test_old_order_shows_code_gate_skipped(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    _review(sim, 'abc100')
    _fix(sim)
    sim.main_bash(f'{TASKRUN} C04')
    sim.main_bash(f'{TASKRUN} --stale --target C04')
    sim.main_bash(PROMOTE)
    _review(sim, 'abc200')
    snap, nodes, _ed = _snap_parts(sim, tmp_path)
    bp = [e for e in snap['flow']['edges'] if e['kind'] == 'bypass' and e.get('count')
          and (e['from'], e['to']) == ('dbg_fix_verify', 'dbg_rerun_stale')]
    assert bp and bp[0]['skipped'] == ['dbg_code_gate']
    assert nodes['code_review']['runs'] == 2 and nodes['dbg_code_gate']['runs'] == 0


def test_post_loop_implement_review_is_code_review(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    _review(sim, 'abc100')
    _fix(sim)
    sim.main_bash(f'{TASKRUN} C04')
    sim.main_bash(PIN)
    _review(sim, 'abc200')
    sim.main_bash(f'{TASKRUN} --stale --target C04')
    sim.main_bash(PROMOTE)
    _resumed(sim)
    sim.agent('plan', 'Level 1 re-plan', [('Write', dict(file_path='plan.md'))], handback='plan done')
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP2.md', [('Edit', dict(file_path='b.rs'))],
              handback='WP2 done')
    _review(sim, 'abc300')
    _snap, nodes, _ed = _snap_parts(sim, tmp_path)
    assert nodes['dbg_code_gate']['runs'] == 1
    assert nodes['code_review']['runs'] == 2


@pytest.mark.parametrize('earlier_debug', [False, True])
def test_fix_implement_self_proof_is_fix_verify(tmp_path, earlier_debug):
    """Reported issue 3: the FIX implement proves its fix itself (`validation_status.py run <task> <id>`, no runner);
    that run is the fix-verify stage, so the pinned review is the code gate (not a second Code review captioned
    "from Implement"), and Implement Fix -> Regression sweep is no dashed bypass. A finished earlier debug does not
    carry that fix-verify (it is a stage of the implement agent itself), so the loop still returns to Code review,
    and the Code review caption names that return (scope D13 / D14)."""
    sim = hs.Sim(tmp_path / 'w', elapsed=8000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    if earlier_debug:
        _not_mine(sim)
        sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))],
                  handback='Observed: criterion wrong\nVerdict: TESTSET-WRONG\nNEXT: plan C04 TESTSET-WRONG')
        sim.agent('plan', 'Fix the test set: TESTSET-WRONG C04', [('Edit', dict(file_path='validation-testset.yaml'))],
                  handback='testset fixed')
        _impl(sim)
    sim.agent('check', 'CHECK-MODE: review abc100', [('Read', dict(file_path='a.rs')), hs.mf.record_call('review', 'not_clear')],
              handback=f'FINDING MED\n.laiath/tasks/{hs.TASK}/wp/FIX1.md')
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/FIX1.md',
              [('Edit', dict(file_path='c.rs')),
               ('Bash', dict(command=f'T=.laiath/tasks/{hs.TASK}\npython .laiath/scripts/validation_status.py run $T C04 2>&1 | tail -3'))],
              handback='FIX1 done')
    sim.main_bash(PIN)
    _review(sim, 'eea920561352e865e3949c5a6809a8ebc1b024eb')
    sim.runner(f'{TASKRUN} --stale --target C04', handback='sweep done')
    sim.main_bash(PROMOTE)
    _resumed(sim)
    snap, nodes, ed = _snap_parts(sim, tmp_path)
    assert [nodes[k]['runs'] for k in ('code_review', 'fix_implement', 'dbg_fix_verify', 'dbg_code_gate')] == [1, 1, 1, 1]
    for k in [('code_review', 'fix_implement'), ('fix_implement', 'dbg_fix_verify'), ('dbg_fix_verify', 'dbg_code_gate'),
              ('dbg_code_gate', 'dbg_rerun_stale'), ('dbg_rerun_stale', 'dbg_promote_commit'),
              ('dbg_promote_commit', 'code_review')]:
        assert ed[k]['count'] == 1, k
    assert _stray_bypass(snap) == []
    assert ed[('fix_implement', 'dbg_fix_verify')]['kind'] == 'bypass'  # R8: drawn over the skipped loop Build+ULT
    og = nodes['code_review']['origin']  # D13: the caption names the loop's return, not "from Implement Fix"
    assert (og['frm'], og['frm_label'], og['trigger']) == ('dbg_promote_commit', 'Promote + commit', 'back from the debug loop')
    assert ed.get(('dbg_debug', 'dbg_fix_verify'), {}).get('count', 0) == 0


# ---- WP2c: the loop's return edge lights the node the loop started from (C-RET) ----
import pytest  # noqa: E402

import subprocess  # noqa: E402

SCRIPTS = HERE.parent / 'scripts'

RETURN_TO = ['implement', 'build_ult', 'code_review', 'prep', 'smoke', 'full', 'tier2', 'result_review']
REMAINING = f'{TASKRUN} --remaining'
GATE_FAIL = 'GATE FAIL: C04 regressed\nVERDICT: FAIL'


def _resumed(sim, case='C05', tier='tier1', outcome='PASS', handback='remaining done', results='ok'):
    """The `--remaining` sweep that resumes the flow after a promoted fix: it re-runs only the cases that last FAILed or
    never ran (the fixed case is fresh, SKIP-FRESH), so the one case it starts is the run record just after its call.
    A sweep lights only the tier nodes whose cases started (plan K5), so the case's tier decides the lit node."""
    t0 = sim.t
    sim.runner(REMAINING, handback=handback, results=results)
    sim.runs.append(dict(case=case, outcome=outcome, commit='abc123', tier=tier, machine='local', duration_s=2, tree='t',
                         timestamp=hs.mf._iso(t0 + 10)))


def _loop(sim, sha, brief=False):
    """One debug loop that ends with promote + commit (a code-review FIX brief enters at Implement Fix)."""
    if brief:
        _fix(sim)
    else:
        sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    sim.main_bash(f'{TASKRUN} C04')
    sim.main_bash(PIN)
    _review(sim, sha)
    sim.main_bash(f'{TASKRUN} --stale --target C04')
    sim.main_bash(PROMOTE)


def _smoke_fail(sim):
    sim.runner(f'{TASKRUN} --tier smoke', handback='smoke FAIL', results='err')


def _prep_fail(sim):
    sim.runner(f'{TASKRUN} --tier prep', handback='prep FAIL', results='err')


def _full_fail(sim):
    sim.runner(f'{TASKRUN} --tier smoke', handback='smoke PASS')
    sim.runner(f'{TASKRUN} --tier full', handback='full FAIL', results='err')


def _tier2_fail(sim):
    """A heavy case (testset tier2) FAILs in a `--tier tier2` sweep: the FAIL row routes the failed act to the tier2 node."""
    sim.case(7, tier='tier2', outcome=None, state='not_run')
    sim.runner(f'{TASKRUN} --tier tier2', handback='tier2 FAIL', results='C07 tier2 gpu FAIL 12.0 .laiath/tmp/c07.log\n')


def _gate_fail(sim):
    sim.agent('check', 'CHECK-MODE: gate abc900', [('Read', dict(file_path='a.rs')), hs.mf.record_call('gate', 'not_clear')],
              handback=GATE_FAIL)


def _fix_brief(sim):
    sim.agent('check', 'CHECK-MODE: review abc050', [('Read', dict(file_path='a.rs'))],
              handback=f'FINDING MED wp/FIX1.md written\n.laiath/tasks/{hs.TASK}/wp/FIX1.md')


def _not_mine(sim):
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP2.md', [('Edit', dict(file_path='b.rs'))],
              handback='NOT-MINE: FAIL -> debug .laiath/tmp/log')


# origin -> (scenario that leaves the flow at the origin, loop uses a FIX brief, the act that resumes)
ORIGINS = {
    'prep': (_prep_fail, False, lambda s: s.runner(f'{TASKRUN} --tier prep', handback='prep PASS')),  # plan 6.7: Prep FAIL -> debug, resume re-runs prep
    'smoke': (_smoke_fail, False, lambda s: _resumed(s)),
    'full': (_full_fail, False, lambda s: _resumed(s)),
    'tier2': (_tier2_fail, False, lambda s: _resumed(s, 'C07', 'tier2')),  # re-runs the FAILed heavy case C07
    'result_review': (_gate_fail, False, lambda s: _resumed(s)),
    'code_review': (_fix_brief, True, lambda s: _resumed(s)),
    'implement': (_not_mine, False, lambda s: _impl(s)),
    'build_ult': (lambda s: _stage(s, 'NOT-MINE: FAIL -> debug .laiath/tmp/log'), False, lambda s: _stage(s)),
}


def _stage(sim, handback='stage done'):
    sim.agent('implement', f'SUBTASK: t9\nWP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP-BUILD-ULT.md',
              [('Edit', dict(file_path='b.rs'))], handback=handback)


def _impl(sim):
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP3.md', [('Edit', dict(file_path='c.rs'))],
              handback='WP3 done')


def _returns(ed):
    return {n: ed.get(('dbg_promote_commit', n), {}).get('count', 0) for n in RETURN_TO}


@pytest.mark.parametrize('origin', list(ORIGINS))
def test_return_lights_origin(tmp_path, origin):
    leave, brief, resume = ORIGINS[origin]
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    leave(sim)
    _loop(sim, 'abc100', brief)
    resume(sim)
    _snap, _nodes, ed = _snap_parts(sim, tmp_path)
    assert _returns(ed) == {n: int(n == origin) for n in RETURN_TO}
    if origin == 'tier2':  # C-SPLIT 4b: the loop's return lands on Tier 2, none on Tier 1
        assert ed[('dbg_promote_commit', 'tier2')]['count'] == 1
        assert ed.get(('dbg_promote_commit', 'full'), {}).get('count', 0) == 0


def _three_loops(sim):
    """c: code-review FIX brief loop, a: smoke FAIL loop, b: full FAIL loop with a code-gate FIX brief re-entry.
    Each loop's resume act is the next loop's entry act (any other act right after a promote also gets a return edge)."""
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    _fix_brief(sim)
    _loop(sim, 'abc100', brief=True)
    _smoke_fail(sim)  # c's resume act, and a's entry
    _loop(sim, 'abc200')
    _resumed(sim, outcome='FAIL', handback='full FAIL', results='err')  # the resumed sweep's tier1 case C05 FAILs
    sim.agent('debug', 'debug C05 failure\nObserved: y', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C05'))
    sim.main_bash(f'{TASKRUN} C05')
    sim.main_bash(PIN)
    sim.agent('check', 'CHECK-MODE: review abc300', [('Read', dict(file_path='a.rs'))],
              handback=f'FINDING MED wp/FIX2.md written\n.laiath/tasks/{hs.TASK}/wp/FIX2.md')
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/FIX2.md', [('Edit', dict(file_path='d.rs'))],
              handback='FIX2 done')
    sim.main_bash(f'{TASKRUN} C05')
    sim.main_bash(PIN)
    _review(sim, 'abc310')
    sim.main_bash(f'{TASKRUN} --stale --target C05')
    sim.main_bash(PROMOTE)
    _resumed(sim)


def test_return_three_loops_in_sequence(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=9000)
    _three_loops(sim)
    snap, _nodes, ed = _snap_parts(sim, tmp_path)
    flow_state_edges = {k: v['count'] for k, v in ed.items()}
    assert ed[('dbg_promote_commit', 'smoke')]['count'] == 1
    assert ed[('dbg_promote_commit', 'full')]['count'] == 1
    assert ed[('dbg_promote_commit', 'code_review')]['count'] == 1
    assert ed.get(('dbg_promote_commit', 'implement'), {}).get('count', 0) == 0
    assert ed.get(('dbg_promote_commit', 'result_review'), {}).get('count', 0) == 0
    assert ed[('dbg_code_gate', 'fix_implement')]['count'] == 1
    # with the post-pass off, only the return edges move; every other count is identical and the sum is the same
    sim2 = hs.Sim(tmp_path / 'w2', elapsed=9000)
    _three_loops(sim2)
    sim2.flush()
    out = tmp_path / 'out2'
    code = ('import runpy, sys; sys.path.insert(0, %r); import flow_state; '
            'flow_state._credit_return_origin = lambda *a, **k: None; '
            'sys.argv = [%r] + sys.argv[1:]; runpy.run_path(%r, run_name="__main__")'
            % (str(SCRIPTS), str(hs.SERVER), str(hs.SERVER)))
    r = subprocess.run([sys.executable, '-c', code, '--once', '--out', str(out), *sim2.args()],
                       capture_output=True, text=True, timeout=120)  # one process, bounded by timeout=120
    assert r.returncode == 0, r.stderr
    _n2, ed2 = tpos._parts(json.loads((out / 'snapshot.json').read_text(encoding='utf-8')))
    base = {k: v['count'] for k, v in ed2.items()}
    ret = lambda d: {k: v for k, v in d.items() if k[0] == 'dbg_promote_commit'}  # noqa: E731
    assert {k: v for k, v in flow_state_edges.items() if k not in ret(flow_state_edges)} == \
           {k: v for k, v in base.items() if k not in ret(base)}
    assert sum(flow_state_edges.values()) == sum(base.values())


def test_return_also_lights_main_line(tmp_path):  # build 75 (evidence/build75-api-state-edges.json): C-PASS
    """A step the loop's return edge carried also lit its main-line in-edge when the step before it ran since: the
    tier0 sweep after the code-review loop lights Code review -> Tier 0, the first Tier 1 act lights Tier 0 -> Tier 1."""
    sim = hs.Sim(tmp_path / 'w', elapsed=9000)
    _three_loops(sim)
    _snap, _nodes, ed = _snap_parts(sim, tmp_path)
    got = {k: (ed[k]['count'], ed[k]['state']) for k in [('code_review', 'smoke'), ('smoke', 'full')]}
    assert got == {('code_review', 'smoke'): (1, 'traversed'), ('smoke', 'full'): (1, 'traversed')}, got
    assert ed[('dbg_promote_commit', 'smoke')]['count'] == 1 and ed[('dbg_promote_commit', 'full')]['count'] == 1


def _parallel_review_loop(sim, running_last):
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    t0 = sim.t
    _smoke_fail(sim)  # smoke act s1, FAILs
    sim.t = t0 + 5  # check review in parallel with tier0 (code_review -> smoke parallel_s 15)
    _review(sim, 'abc050')
    sim.t = t0 + 300
    _loop(sim, 'abc200')  # smoke FAIL loop -> promote + commit
    sim.runner(f'{TASKRUN} --tier smoke', handback=None if running_last else 'smoke PASS',
               running=running_last, results='pending' if running_last else 'ok')


@pytest.mark.parametrize('running_last', [False, True])
def test_return_after_parallel_review_counts_once(tmp_path, running_last):
    """C-PASS must not re-count a main-line source act that already carried an earlier act of the node: the review act that
    started in parallel with the first tier0 sweep carried it, so the resumed tier0 sweep lights only the return edge."""
    sim = hs.Sim(tmp_path / 'w', elapsed=9000)
    _parallel_review_loop(sim, running_last)
    snap, _nodes, ed = _snap_parts(sim, tmp_path)
    assert ed[('code_review', 'smoke')]['count'] == 1
    assert ed[('dbg_promote_commit', 'smoke')]['count'] == 1
    if running_last:
        active = [(e['from'], e['to']) for e in snap['flow']['edges']
                  if e['to'] == 'smoke' and e['kind'] != 'talk' and e.get('state') == 'active']
        assert active == [('dbg_promote_commit', 'smoke')], active


# ---- WP8: a spawn's self-proof is its first validation run after its first code edit (C-SELFPROOF) ----
RUN_C04 = ('Bash', dict(command=f'{TASKRUN} C04'))
FIX_OK = hs.FIXED('C04')
# param -> (debug tool calls, handback, expected dbg_fix_verify runs)
SELF_PROOF = {
    'edit_then_run': ([('Edit', dict(file_path='c.rs')), RUN_C04], FIX_OK, 1),
    'repro_then_fix': ([RUN_C04, ('Edit', dict(file_path='c.rs')), RUN_C04], FIX_OK, 1),
    'diagnose_only': ([RUN_C04], 'Observed: criterion wrong\nVerdict: TESTSET-WRONG\nNEXT: plan C04 TESTSET-WRONG', 0),
    'scratch_write_only': ([('Write', dict(file_path=f'.laiath/tasks/{hs.TASK}/debug-graph.json')),
                            ('Write', dict(file_path='/c/tmp/x.log')), RUN_C04], FIX_OK, 0),
    'cannot_fix': ([('Edit', dict(file_path='c.rs')), RUN_C04], 'Observed: x\nCANNOT-FIX', 0),
    'temp_scratch_write': ([('Write', dict(file_path=r'C:\Users\user\AppData\Local\Temp\claude\x.log')),
                            ('Write', dict(file_path='C:/work/x/out.txt')), RUN_C04], FIX_OK, 0),
    'repo_tmp_edit': ([('Edit', dict(file_path='laiath/target/tmp/gen.rs')), RUN_C04], FIX_OK, 1),
    'waiting_on_experiment': ([('Edit', dict(file_path='laiath/src/x.rs')), RUN_C04],
                              'WAITING ON EXPERIMENT E1 - debug-graph.json\nNEXT: resume-debug', 0),
    'kernel_handoff': ([('Edit', dict(file_path='laiath/src/tap.rs')), RUN_C04],
                       'Root cause: kernel race\nkernel-debug-handoff.json written', 0),
    'notebook_edit': ([('NotebookEdit', dict(notebook_path='tools/a.ipynb')), RUN_C04], FIX_OK, 1),
}


@pytest.mark.parametrize('name', list(SELF_PROOF) + ['implement_run_before_edit'])
def test_debug_self_proof_is_fix_verify(tmp_path, name):
    sim = hs.Sim(tmp_path / 'w', elapsed=8000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    if name == 'implement_run_before_edit':
        _fix_brief(sim)
        sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/FIX1.md',
                  [RUN_C04, ('Edit', dict(file_path='c.rs')), RUN_C04], handback='FIX1 done')
        sim.main_bash(PIN)
        _review(sim, 'abc200')
        _snap, nodes, ed = _snap_parts(sim, tmp_path)
        assert nodes['dbg_fix_verify']['runs'] == 1
        assert ed[('fix_implement', 'dbg_fix_verify')]['count'] == 1
        assert ed[('fix_implement', 'dbg_fix_verify')]['kind'] == 'bypass'
        # discriminating: a run only BEFORE the edit is not the self-proof (old "first run" rule would count it)
        sim2 = hs.Sim(tmp_path / 'w2', elapsed=8000)
        hs._plan_phase(sim2)
        hs._impl_phase(sim2, 1)
        _fix_brief(sim2)
        sim2.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/FIX1.md',
                   [RUN_C04, ('Edit', dict(file_path='c.rs'))], handback='FIX1 done')
        _s2, nodes2, ed2 = _snap_parts(sim2, tmp_path / 's2')
        assert nodes2['dbg_fix_verify']['runs'] == 0
        assert ed2.get(('fix_implement', 'dbg_fix_verify'), {}).get('count', 0) == 0
        return
    tools, handback, want = SELF_PROOF[name]
    _smoke_fail(sim)
    sim.agent('debug', 'debug C04 failure\nObserved: x', tools, handback=handback)
    if name == 'waiting_on_experiment':
        _review(sim, 'abc100')  # no pin: not a code gate
        _snap, nodes, _ed = _snap_parts(sim, tmp_path)
        assert nodes['dbg_fix_verify']['runs'] == 0 and nodes['dbg_code_gate']['runs'] == 0
        return
    if want:
        sim.main_bash(PIN)
        _review(sim, 'abc100')
        sim.main_bash(f'{TASKRUN} --stale --target C04')
        sim.main_bash(PROMOTE)
        _resumed(sim)
    snap, nodes, ed = _snap_parts(sim, tmp_path)
    assert nodes['dbg_fix_verify']['runs'] == want
    if name == 'repro_then_fix':
        sim2 = hs.Sim(tmp_path / 'w2', elapsed=8000)
        hs._plan_phase(sim2)
        hs._impl_phase(sim2, 1)
        _smoke_fail(sim2)
        sim2.agent('debug', 'debug C04 failure\nObserved: x', [RUN_C04, ('Edit', dict(file_path='c.rs'))], handback=FIX_OK)
        _s2, nodes2, _ed2 = _snap_parts(sim2, tmp_path / 's2')
        assert nodes2['dbg_fix_verify']['runs'] == 0  # run before the edit only
    if name == 'edit_then_run':
        assert nodes['dbg_code_gate']['runs'] == 1 and nodes['code_review']['runs'] == 0
        for k in [('dbg_debug', 'dbg_fix_verify'), ('dbg_fix_verify', 'dbg_code_gate'), ('dbg_code_gate', 'dbg_rerun_stale'),
                  ('dbg_rerun_stale', 'dbg_promote_commit'), ('dbg_promote_commit', 'smoke')]:
            assert ed[k]['count'] == 1, k
        assert _stray_bypass(snap) == []
        assert ed[('dbg_debug', 'dbg_fix_verify')]['kind'] == 'bypass'


def _pn(nodes, nid):
    return nodes[nid]['runs']


def test_loop_build_ult_resume_proof(tmp_path):
    """R8: the debug's `validation_status.py run` after the loop Build+ULT stage is Fix-verify, whether the same debug
    transcript is resumed (SendMessage: its proof call lies after the stage's start) or a fresh debug spawn (graph
    path) makes no code edit after the stage."""
    # resumed: the debug transcript patches, then proves; the stage started between its start and its proof call
    sim = hs.Sim(tmp_path / 'resume', elapsed=8000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    _smoke_fail(sim)
    t_dbg = sim.t
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Edit', dict(file_path='c.rs')), RUN_C04], handback=FIX_OK)
    sim.t = t_dbg + 1
    _stage(sim)
    snap, nodes, ed = _snap_parts(sim, tmp_path / 'sr')
    assert (_pn(nodes, 'dbg_debug'), _pn(nodes, 'dbg_build_ult'), _pn(nodes, 'dbg_fix_verify'), _pn(nodes, 'build_ult')) == (1, 1, 1, 0)
    assert ed[('dbg_debug', 'dbg_build_ult')]['count'] == 1 and ed[('dbg_build_ult', 'dbg_fix_verify')]['count'] == 1
    assert ed[('dbg_debug', 'dbg_build_ult')]['kind'] == 'next'
    # fresh spawn: the first debug only patches, the stage runs, a new debug spawn proves without any edit
    sim2 = hs.Sim(tmp_path / 'fresh', elapsed=8000)
    hs._plan_phase(sim2)
    hs._impl_phase(sim2, 1)
    _smoke_fail(sim2)
    sim2.agent('debug', 'debug C04 failure\nObserved: x', [('Edit', dict(file_path='c.rs'))],
               handback='Root cause: off-by-one\nNEXT: build-ult wp/WP-BUILD-ULT.md - then resume-debug debug-graph.json - proof C04')
    _stage(sim2)
    sim2.agent('debug', 'resume debug-graph-1.json: prove C04', [RUN_C04], handback=FIX_OK)
    snap2, nodes2, ed2 = _snap_parts(sim2, tmp_path / 'sf')
    assert (_pn(nodes2, 'dbg_debug'), _pn(nodes2, 'dbg_build_ult'), _pn(nodes2, 'dbg_fix_verify'), _pn(nodes2, 'build_ult')) == (2, 1, 1, 0)
    assert ed2[('dbg_debug', 'dbg_build_ult')]['count'] == 1 and ed2[('dbg_build_ult', 'dbg_fix_verify')]['count'] == 1
    # without the loop stage a fresh debug that makes no edit proves nothing (or_after needs a finished dbg_build_ult act)
    sim3 = hs.Sim(tmp_path / 'nostage', elapsed=8000)
    hs._plan_phase(sim3)
    hs._impl_phase(sim3, 1)
    _smoke_fail(sim3)
    sim3.agent('debug', 'debug C04 failure\nObserved: x', [('Edit', dict(file_path='c.rs'))], handback='Root cause: x')
    sim3.agent('debug', 'resume debug-graph-1.json: prove C04', [RUN_C04], handback=FIX_OK)
    _s3, nodes3, _ed3 = _snap_parts(sim3, tmp_path / 'sn')
    assert _pn(nodes3, 'dbg_fix_verify') == 0 and _pn(nodes3, 'dbg_build_ult') == 0


def test_caption_after_return_then_new_review(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=8000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    _fix_brief(sim)
    _loop(sim, 'abc200', brief=True)
    _resumed(sim)
    _impl(sim)
    _review(sim, 'abc300')
    _snap, nodes, _ed = _snap_parts(sim, tmp_path)
    assert nodes['code_review']['runs'] == 2
    assert nodes['code_review']['origin']['frm'] != 'dbg_promote_commit'


def test_unless_later_blocks_on_any_act_in_window():
    """`unless_later` looks at every act of the window node in (last[after], t], not only its latest: a later act
    dated after t (a chained act that has not happened yet) must not hide an act inside the window."""
    sys.path.insert(0, str(hs.SERVER.parent))
    import flow_state
    det = {'agent': 'implement', 'after': 'a', 'unless_later': ['u']}
    first, last = {'a': 1}, {'a': 1, 'u': 10}
    assert flow_state._match(det, 'implement', '', [], 5, first, last, hist={'u': [3, 10]}) is None
    assert flow_state._match(det, 'implement', '', [], 5, first, last, hist={'u': [10]}) is not None


def test_unstarted_fix_skips_fix_verify(tmp_path):
    """A review FIX brief whose cases are all UNSTARTED (no record yet): no FIX-VERIFY runner, so the pinned
    review after the loop Build+ULT is the code gate, carried by the Build+ULT -> Code gate edge."""
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('check', 'CHECK-MODE: review abc100', [('Read', dict(file_path='a.rs')), hs.mf.record_call('review', 'not_clear')],
              handback=f'FINDING MED\n.laiath/tasks/{hs.TASK}/wp/FIX1.md')
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/FIX1.md', [('Edit', dict(file_path='c.rs'))],
              handback='FIX-READY: C04')
    _stage(sim)
    sim.main_bash(PIN)
    _review(sim, 'eea920561352e865e3949c5a6809a8ebc1b024eb')
    sim.runner(f'{TASKRUN} --stale --target C04', handback='sweep done')
    sim.main_bash(PROMOTE)
    _snap, nodes, ed = _snap_parts(sim, tmp_path)
    assert nodes['dbg_fix_verify']['runs'] == 0 and nodes['dbg_code_gate']['runs'] == 1
    assert ed[('dbg_build_ult', 'dbg_code_gate')]['count'] == 1
    assert ed[('dbg_code_gate', 'dbg_rerun_stale')]['count'] == 1
