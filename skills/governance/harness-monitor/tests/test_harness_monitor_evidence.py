# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""L45: FIX brief identity (`same_re`) on the edges into fix_implement and the Plan review -> Implement FIX edge (D45)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402
import test_harness_monitor_position as tpos  # noqa: E402


def _fix(sim, n):
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/FIX{n}.md', [('Edit', dict(file_path='c.rs'))],
              handback=f'FIX{n} done')


def _base(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    return sim


def test_check_named_fix_brief_carries_that_implement(tmp_path):
    sim = _base(tmp_path)
    sim.agent('check', 'CHECK-MODE: review abc1', [('Read', dict(file_path='a.rs'))],
              handback='FINDING MED x\nwritten .laiath/tasks/t/wp/FIX27.md')
    _fix(sim, 27)
    _n, ed = tpos._parts(tpos._snap(sim, tmp_path)[1])
    assert ed[('code_review', 'fix_implement')]['count'] == 1
    assert ed.get(('main_agent', 'fix_implement'), {}).get('count', 0) == 0  # WP36: only a count-0 into_current entry may exist


def test_main_written_fix_brief_enters_from_main(tmp_path):
    sim = _base(tmp_path)
    sim.agent('check', 'CHECK-MODE: review abc1', [('Read', dict(file_path='a.rs'))],
              handback='FINDING MED x\nwritten .laiath/tasks/t/wp/FIX27.md')
    _fix(sim, 27)
    _fix(sim, 28)
    _n, ed = tpos._parts(tpos._snap(sim, tmp_path)[1])
    assert ed[('code_review', 'fix_implement')]['count'] == 1
    e = ed[('main_agent', 'fix_implement')]
    assert e['kind'] == 'entry' and e['count'] == 1


def test_unnamed_fix_brief_does_not_take_the_review_credit(tmp_path):
    # without `same_re` the review's unused FIX27 credit would carry FIX28 (the evidence source is still unused)
    sim = _base(tmp_path)
    sim.agent('check', 'CHECK-MODE: review abc1', [('Read', dict(file_path='a.rs'))],
              handback='FINDING MED x\nwritten .laiath/tasks/t/wp/FIX27.md')
    _fix(sim, 28)
    _n, ed = tpos._parts(tpos._snap(sim, tmp_path)[1])
    assert ed.get(('code_review', 'fix_implement'), {}).get('count', 0) == 0
    e = ed[('main_agent', 'fix_implement')]
    assert e['kind'] == 'entry' and e['count'] == 1


def test_replan_then_fix_plan_review_then_fix_implement(tmp_path):
    sim = _base(tmp_path)
    sim.agent('check', 'CHECK-MODE: review abc1', [('Read', dict(file_path='a.rs'))],
              handback='FINDING HIGH contract-wrong x', )
    sim.agent('plan', 'Re-plan after review: rewrite the approach', [('Edit', dict(file_path='plan.md'))], handback='replanned')
    sim.agent('red-team', 'Red-team the testset (testset mode)', [('Read', dict(file_path='ts.yaml'))],
              handback='VERDICT: 0 BLOCK, 0 HIGH')
    _fix(sim, 29)
    nodes, ed = tpos._parts(tpos._snap(sim, tmp_path)[1])
    assert nodes['fix_plan']['runs'] == 1 and nodes['fix_plan_review']['runs'] == 1 and nodes['fix_implement']['runs'] == 0
    assert ed[('fix_plan', 'fix_plan_review')]['count'] == 1
    assert ed[('fix_plan_review', 'fix_implement')]['count'] == 0
    assert not [k for k in ed if k[1] == 'fix_implement' and ed[k]['kind'] == 'entry' and ed[k]['count'] > 0]
    ent = [ed[k] for k in ed if k[1] == 'fix_implement' and ed[k]['kind'] == 'entry']
    assert all(e['count'] == 0 for e in ent)  # C-REPLAN: the implement-origin re-plan returns to Implement, not fix_implement
    assert ed[('fix_plan_review', 'implement')]['kind'] == 'return'
    assert ed[('fix_plan_review', 'implement')]['count'] == 1 and ed[('fix_plan', 'implement')].get('count', 0) == 0
    assert nodes['implement']['runs'] == 2


# ---------------------------------------------------------------------- L55 (WP38a2): re-plan review routing table

PROBE = f'python .laiath/scripts/validation_status.py probe .laiath/tasks/{hs.TASK}'


PROMOTE = f'python .laiath/scripts/validation_status.py promote .laiath/tasks/{hs.TASK} --target C04'


def _wp(sim, n):
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP{n}.md', [('Edit', dict(file_path=f'w{n}.rs'))],
              handback=f'WP{n} done')


def _gate(sim):
    sim.agent('check', 'CHECK-MODE: review abc9', [('Read', dict(file_path='a.rs'))], handback='FINDING HIGH contract-wrong x')


def _replan(sim, prompt='Re-plan after review: rewrite the approach'):
    sim.agent('plan', prompt, [('Edit', dict(file_path='plan.md'))], handback='replanned')


def _rt(sim):
    sim.agent('red-team', 'Red-team the testset (testset mode)', [('Read', dict(file_path='ts.yaml'))],
              handback='VERDICT: 0 BLOCK, 0 HIGH')


def _res(sim):
    sim.agent('research', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP1.md facts', [('Read', dict(file_path='x.md'))], handback='facts')


def _at_base(sim):
    sim.runner(f'{hs.TASKRUN} --tier smoke --at-base', prompt='run the baselines with --at-base')


def _l2rt(sim, prompt='L2-RT dispose RT-DISPOSE C01'):
    sim.agent('plan', prompt, [('Edit', dict(file_path='plan.md'))], handback='disposed')


def _debug(sim):
    sim.agent('debug', 'debug C04 failure\nObserved: wrong output on C04', [('Bash', dict(command='cargo test'))],
              handback=hs.FIXED('C04'))


def _b(sim):  # row (b): re-plan, then the whole review window
    _gate(sim)
    _replan(sim)
    _rt(sim)
    _res(sim)
    sim.runner('cat base-tests.log', prompt='run base-tests.log')
    _l2rt(sim)
    sim.main_bash(PROBE)


_FIELDS = ('plan_review', 'fix_plan_review', 'fix_plan', 'implement', 'fix_implement')
_BASE = dict(plan_review=1, fix_plan_review=0, fix_plan=0, implement=1, fix_implement=0)  # _base(): plan phase + WP1 (its L2-RT plan spawn is on `plan`, C-LOOP)


def _row(tmp_path, build, base=True):
    sim = _base(tmp_path) if base else hs.Sim(tmp_path / 'w', elapsed=4000)
    build(sim)
    nodes, ed = tpos._parts(tpos._snap(sim, tmp_path)[1])
    return {k: nodes[k]['runs'] for k in _FIELDS}, {k: v['count'] for k, v in ed.items()}


def test_fix_loop_replan_review_routing(tmp_path):
    def a(sim):
        sim.agent('plan', 'Level 1 design for sim-task', [('Write', dict(file_path='plan.md'))], handback='plan done')
        _rt(sim)
        _res(sim)
        _at_base(sim)
        _l2rt(sim)

    def c(sim):
        _b(sim)
        _fix(sim, 1)

    def d(sim):
        _gate(sim)
        _replan(sim)
        sim.agent('plan', 'Level 1 design again', [('Write', dict(file_path='plan.md'))], handback='plan done')
        _rt(sim)

    def e(sim):
        _gate(sim)
        _replan(sim)
        _wp(sim, 2)
        _at_base(sim)

    def f(sim):
        _debug(sim)
        sim.agent('plan', 'TESTSET-WRONG C04.2 spec line', [('Edit', dict(file_path='ts.yaml'))], handback='test set fixed')
        _fix(sim, 2)

    def g(sim):
        _debug(sim)
        sim.agent('plan', 'TESTSET-WRONG C04.2 spec line', [('Edit', dict(file_path='ts.yaml'))],
                  handback=f'fixed; written .laiath/tasks/{hs.TASK}/wp/FIX3.md')
        _fix(sim, 3)

    def h(sim):
        _b(sim)
        _wp(sim, 9)

    def h2(sim):
        _b(sim)
        _gate(sim)
        _wp(sim, 9)

    def i(sim):
        h(sim)
        _at_base(sim)
        _rt(sim)

    def j(sim):
        _b(sim)
        _debug(sim)  # `dbg_promote_commit` is credited only after a debug act
        sim.main_bash(PROMOTE)
        _wp(sim, 9)

    def k(sim):
        _b(sim)
        _debug(sim)
        sim.main_bash(f'{hs.TASKRUN} C04')
        _gate(sim)
        _wp(sim, 9)

    def l(sim):
        _b(sim)
        sim.agent('plan', 'Level 1 design', [('Write', dict(file_path='plan.md'))], handback='plan done')
        _wp(sim, 9)

    def m(sim):
        _gate(sim)
        _replan(sim)
        _wp(sim, 9)

    def n(sim):
        h(sim)
        _replan(sim, 'Re-plan again: rewrite the approach')
        _wp(sim, 10)

    def o(sim):
        _b(sim)
        _wp(sim, 9)
        sim.main_bash('git commit -m x')
        _wp(sim, 10)

    def o2(sim):
        _b(sim)
        _wp(sim, 9)
        sim.main_bash('git commit -m x', err=True)
        _wp(sim, 10)

    def p(sim):
        _replan(sim, 'Level-2 fold: append the fact cards to existing plan.md')
        _at_base(sim)
        _wp(sim, 1)

    def q(sim):
        _debug(sim)
        sim.agent('plan', 'TESTSET-WRONG C04.2 spec line', [('Edit', dict(file_path='ts.yaml'))], handback='test set fixed')
        sim.runner(PROBE, prompt='run validation_status.py probe')
        _wp(sim, 9)

    def r(sim):
        _gate(sim)
        _replan(sim)
        _rt(sim)
        _l2rt(sim, 'L2-RT: dispose RT-3 (escalate to user)')

    def s(sim):
        _gate(sim)
        _replan(sim)
        _rt(sim)
        sim.main_bash('git commit -m x')
        _at_base(sim)

    def s2(sim):
        _gate(sim)
        _replan(sim)
        _rt(sim)
        _at_base(sim)

    _, base_ed = _row(tmp_path / 'b0', lambda sim: None)
    pr = lambda ed: {k: v for k, v in ed.items() if 'plan_review' in k and 'fix_plan_review' not in k}
    FPR, FI = ('fix_plan', 'fix_plan_review'), ('fix_plan_review', 'fix_implement')
    # id: (build, from _base?, runs delta over the base counts, edge counts that must hold, plan_review edges == base?)
    rows = [
        ('a', a, False, dict(plan_review=3), {}, False),
        ('b', _b, True, dict(fix_plan_review=4, fix_plan=2), {FPR: 4}, True),
        ('c', c, True, dict(fix_plan_review=4, fix_plan=2, implement=1), {FI: 0}, True),
        ('d', d, True, dict(fix_plan=1, plan_review=1), {}, False),
        ('e', e, True, dict(fix_plan=1, implement=1, plan_review=1), {}, False),
        ('f', f, True, dict(fix_plan=1, implement=1), {('fix_plan', 'fix_implement'): 0, ('main_agent', 'fix_implement'): 0}, False),
        ('g', g, True, dict(fix_plan=1, implement=1), {('fix_plan', 'fix_implement'): 0}, False),
        ('h', h, True, dict(fix_plan_review=4, fix_plan=2, implement=1), {FI: 0}, True),
        ('h2', h2, True, dict(fix_plan_review=4, fix_plan=2, fix_implement=1), {FI: 1}, True),
        ('i', i, True, dict(plan_review=2, fix_plan_review=4, fix_plan=2, implement=1), {FI: 0}, False),
        ('j', j, True, dict(fix_plan_review=4, fix_plan=2, implement=1), {}, False),
        ('k', k, True, dict(fix_plan_review=4, fix_plan=2, implement=1), {}, False),
        ('l', l, True, dict(fix_plan_review=4, fix_plan=2, implement=1), {}, False),
        ('m', m, True, dict(fix_plan=1, implement=1), {}, False),
        ('n', n, True, dict(fix_plan_review=4, fix_plan=3, implement=2), {}, False),
        ('o', o, True, dict(fix_plan_review=4, fix_plan=2, implement=2), {}, False),
        ('o2', o2, True, dict(fix_plan_review=4, fix_plan=2, implement=2), {}, True),
        ('p', p, True, dict(fix_plan=1, plan_review=1, implement=1), {}, False),
        ('q', q, True, dict(fix_plan=1, plan_review=1, implement=1), {}, False),
        ('r', r, True, dict(fix_plan=2, fix_plan_review=1), {}, False),
        ('s', s, True, dict(fix_plan=1, fix_plan_review=1, plan_review=1), {}, False),
        ('s2', s2, True, dict(fix_plan=1, fix_plan_review=2), {}, False),
    ]
    bad = []
    for rid, build, base, delta, edges, nopr in rows:
        got, ed = _row(tmp_path / f'r_{rid}', build, base)
        exp = {k: (_BASE[k] if base else 0) + delta.get(k, 0) for k in _FIELDS}
        if got != exp:
            bad.append((rid, 'runs', got, exp))
        for k, v in edges.items():
            if ed.get(k, 0) != v:
                bad.append((rid, 'edge', k, ed.get(k, 0), v))
        if nopr and pr(ed) != pr(base_ed):
            bad.append((rid, 'plan_review edges', pr(ed), pr(base_ed)))
    assert not bad, '\n'.join(map(str, bad))
