# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Build 75: a `check` spawn with `CHECK-MODE: plan-review` (a review of the plan main dispatches after `plan`) lights
Re-plan review after a Re-plan, Plan review after the first plan, and never takes a `CHECK-MODE: review <sha>` / gate
spawn away from Code review / Result gate.

Each scenario is a harness_sim transcript; the asserts read node run counts, flow.position and edge counts."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402
from test_harness_monitor_debugloop import _review, _snap_parts  # noqa: E402

PR = 'SUBTASK: t154\nCHECK-MODE: plan-review of plan §23 (revision 2 of D29) for task x'


def _wp(sim, name):
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/{name}.md', [('Edit', dict(file_path=f'{name}.rs'))],
              handback=f'{name} done')


def _replan(sim):
    """WP1, Code review, then a contract-wrong re-plan (the build-75 order: plan t153)."""
    _wp(sim, 'WP1')
    _review(sim, 'abc100')
    sim.agent('plan', 'contract-wrong D29 (plan.md:22): re-plan', [('Edit', dict(file_path='plan.md'))],
              handback='replanned, wp/FIX17.md written')


def _plan_review(sim, running=False):
    sim.agent('check', PR, [('Read', dict(file_path='plan.md'))], handback=None if running else 'verdict not_clear',
              running=running)


def _run(tmp_path, steps):
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    hs._plan_phase(sim)
    steps(sim)
    return _snap_parts(sim, tmp_path)


def test_running_plan_review_after_replan_is_current(tmp_path):
    snap, nodes, ed = _run(tmp_path, lambda s: (_replan(s), _plan_review(s, running=True)))
    assert nodes['fix_plan_review']['runs'] == 1
    assert nodes['fix_plan_review']['state'] == 'running'
    assert snap['flow']['position'] == ['fix_plan_review']
    assert nodes['code_review']['runs'] == 1  # the plan-review spawn is not a Code review act
    assert ed.get(('fix_plan', 'fix_plan_review'), {}).get('count', 0) == 1


def test_plan_review_then_fix_brief(tmp_path):
    def steps(sim):
        _replan(sim)
        _plan_review(sim)
        sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/FIX17.md', [('Edit', dict(file_path='c.rs'))],
                  handback='FIX17 done')
    _snap, nodes, ed = _run(tmp_path, steps)
    assert nodes['fix_plan_review']['runs'] == 1
    assert nodes['fix_implement']['runs'] == 1
    assert ed.get(('fix_plan', 'fix_plan_review'), {}).get('count', 0) == 1
    assert ed.get(('fix_plan_review', 'fix_implement'), {}).get('count', 0) == 1
    assert ed.get(('fix_plan', 'fix_implement'), {}).get('count', 0) == 0


def test_plan_review_findings_return_to_replan(tmp_path):
    def steps(sim):
        _replan(sim)
        _plan_review(sim)
        sim.agent('plan', "contract-wrong: check's plan-review MED finding 1", [('Edit', dict(file_path='plan.md'))],
                  handback='amended')
    _snap, nodes, ed = _run(tmp_path, steps)
    assert nodes['fix_plan']['runs'] == 2
    assert nodes['fix_plan_review']['runs'] == 1
    assert ed.get(('fix_plan_review', 'fix_plan'), {}).get('count', 0) == 1


def test_code_review_after_replan_stays_code_review(tmp_path):
    def steps(sim):
        _replan(sim)
        _review(sim, 'abc200')
    _snap, nodes, _ed = _run(tmp_path, steps)
    assert nodes['fix_plan_review']['runs'] == 0
    assert nodes['code_review']['runs'] + nodes['dbg_code_gate']['runs'] == 2


def test_gate_after_replan_stays_result_gate(tmp_path):
    def steps(sim):
        _replan(sim)
        sim.agent('check', 'CHECK-MODE: gate', [('Read', dict(file_path='a.rs'))], handback='gate clear')
    _snap, nodes, _ed = _run(tmp_path, steps)
    assert nodes['fix_plan_review']['runs'] == 0
    assert nodes['plan_review']['runs'] == 1  # the plan phase's red-team only


def test_plan_review_after_implement_is_not_replan_review(tmp_path):
    def steps(sim):
        _replan(sim)
        _wp(sim, 'WP2')
        _plan_review(sim)
    _snap, nodes, _ed = _run(tmp_path, steps)
    assert nodes['fix_plan_review']['runs'] == 0
    assert nodes['plan_review']['runs'] == 1


Q = ('SUBTASK: t35\nCHECK-MODE: review abc300\n'
     'Judge: main dispatched `check` with `CHECK-MODE: plan-review` five times.')


def test_review_quoting_plan_review_after_replan_stays_code_review(tmp_path):
    def steps(sim):
        _replan(sim)
        sim.agent('check', Q, [('Read', dict(file_path='a.rs')), hs.mf.record_call('review', 'clear')],
                  handback=hs.CHECK_CLEAR)
    _snap, nodes, _ed = _run(tmp_path, steps)
    assert nodes['fix_plan_review']['runs'] == 0
    assert nodes['code_review']['runs'] + nodes['dbg_code_gate']['runs'] == 2


def test_review_quoting_plan_review_after_first_plan_is_not_plan_review(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    sim.agent('plan', 'Level 1 design for sim-task', [('Write', dict(file_path='plan.md'))], handback='plan done')
    sim.agent('check', Q, [('Read', dict(file_path='plan.md'))], running=True)
    _snap, nodes, _ed = _snap_parts(sim, tmp_path)
    assert nodes['plan_review']['runs'] == 0
    assert nodes['code_review']['runs'] == 1


def test_plan_review_after_first_plan_lights_plan_review(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    sim.agent('plan', 'Level 1 design for sim-task', [('Write', dict(file_path='plan.md'))], handback='plan done')
    sim.agent('check', 'CHECK-MODE: plan-review of plan.md', [('Read', dict(file_path='plan.md'))], running=True)
    snap, nodes, ed = _snap_parts(sim, tmp_path)
    assert nodes['plan_review']['runs'] == 1
    assert nodes['code_review']['runs'] == 0
    assert nodes['fix_plan_review']['runs'] == 0
    assert snap['flow']['position'] == ['plan_review']
    assert ed.get(('plan', 'plan_review'), {}).get('count', 0) == 1
