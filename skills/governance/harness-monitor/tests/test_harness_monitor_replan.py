# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP6a / V13: a re-plan in a loop that left from Implement returns to Implement (C-REPLAN, C-ORIGIN).

Each scenario is a harness_sim transcript; the asserts read the node run counts and edge counts of the snapshot."""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402
from test_harness_monitor_debugloop import (PIN, TASKRUN, _fix_brief, _not_mine, _review, _smoke_fail,  # noqa: E402
                                            _snap_parts)

TW = 'Observed: bad case\nVerdict: TESTSET-WRONG\nNEXT: plan C04.2 — TESTSET-WRONG'
RT = 'VERDICT: 0 BLOCK, 0 HIGH'
FIXED = hs.FIXED('C04')


def _debug(sim, handback=TW):
    return sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=handback)


def _plan_tw(sim):
    sim.agent('plan', 'TESTSET-WRONG C04.2 spec line', [('Edit', dict(file_path='ts.yaml'))],
              handback='test set fixed, wp/FIX1.md written')


def _red_team(sim):
    sim.agent('red-team', 'Red-team the testset (testset mode)', [('Read', dict(file_path='ts.yaml'))], handback=RT)


def _wp(sim, name):
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/{name}.md', [('Edit', dict(file_path=f'{name}.rs'))],
              handback=f'{name} done')


def _impl_fix(sim):
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/FIX1.md', [('Edit', dict(file_path='c.rs'))],
              handback='FIX1 done')


def _parallel(sim, first, second):
    """Start `first` and `second` in one MAIN turn, 1 s apart (`first` is the longer one); the clock then moves
    past both."""
    t0 = sim.t
    first()
    end = sim.t
    sim.t = t0 + 1
    second()
    sim.t = max(end, sim.t)


def _notmine_replan(sim, review=True):
    _not_mine(sim)
    _debug(sim)
    _plan_tw(sim)
    if review:
        _red_team(sim)


# ---- loops that left from Implement: the spawn is counted on Implement ----
# each scenario returns (implement runs, expected edge count of the one return edge it names)

def s_notmine_testsetwrong(sim):
    _notmine_replan(sim, review=False)
    _wp(sim, 'WP3')
    return 2, 'fix_plan', 1


def s_lint_testset(sim):
    _wp(sim, 'WP2')
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP-BUILD-ULT.md', [('Bash', dict(command='pytest -q'))],
              handback='LINT-TESTSET V10 unknown-key')
    sim.agent('plan', 'LINT-TESTSET V10 unknown-key', handback='plan ok')
    _wp(sim, 'WP3')
    return 2, 'fix_plan', 1


def s_user_feedback_replan(sim):
    _wp(sim, 'WP1')
    _review(sim, 'abc100')
    sim.runner(f'{TASKRUN} --tier smoke', handback='smoke PASS')
    sim.runner(f'{TASKRUN} --tier full', handback='full PASS')
    sim.agent('plan', 'Re-plan after review: rewrite the approach', [('Edit', dict(file_path='plan.md'))], handback='replanned')
    _red_team(sim)
    sim.agent('plan', 'L2-RT dispose RT-DISPOSE C01', [('Edit', dict(file_path='plan.md'))], handback='disposed')
    _wp(sim, 'WP2')
    return 2, 'fix_plan_review', 1


def s_fix_brief_from_replan(sim):
    _notmine_replan(sim, review=False)
    _impl_fix(sim)
    return 2, 'fix_plan', 1


def s_replan_then_two_wps(sim):
    _notmine_replan(sim)
    _wp(sim, 'WP-A')
    _wp(sim, 'WP-B')
    return 3, 'fix_plan_review', 2


def s_replan_then_two_wps_parallel(sim):
    _notmine_replan(sim)
    _parallel(sim, lambda: _wp(sim, 'WP-A'), lambda: _wp(sim, 'WP-B'))
    return 3, 'fix_plan_review', 2


def s_notmine_with_parallel_review(sim):
    _not_mine(sim)
    _parallel(sim, lambda: sim.agent('check', 'CHECK-MODE: review abc050', [('Read', dict(file_path='a.rs'))],
                                     handback='review clear', dur=600), lambda: _debug(sim))
    _plan_tw(sim)
    _red_team(sim)
    _impl_fix(sim)
    return 2, 'fix_plan_review', 1


def s_notmine_with_parallel_smoke(sim):
    _not_mine(sim)
    _parallel(sim, lambda: sim.runner(f'{TASKRUN} --tier smoke', handback='smoke PASS', dur=600), lambda: _debug(sim))
    _plan_tw(sim)
    _red_team(sim)
    _impl_fix(sim)
    return 2, 'fix_plan_review', 1


RETURNS = [n[2:] for n in list(globals()) if n.startswith('s_')]


@pytest.mark.parametrize('name', RETURNS)
def test_replan_returns_to_implement(tmp_path, name):
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    hs._plan_phase(sim)
    runs, src, count = globals()['s_' + name](sim)
    _snap, nodes, ed = _snap_parts(sim, tmp_path)
    assert nodes['implement']['runs'] == runs
    assert nodes['fix_implement']['runs'] == 0
    assert sum(ed.get((n, 'implement'), {}).get('count', 0) for n in ('fix_plan', 'fix_plan_review')) == count
    if name != 'user_feedback_replan':  # there the L2-RT plan act (on Re-plan) is the newest finished source
        assert ed.get((src, 'implement'), {}).get('count', 0) == count
    assert ed.get(('dbg_promote_commit', 'implement'), {}).get('count', 0) == 0
    assert not [k for k, v in ed.items() if k[1] == 'fix_implement' and v.get('count', 0)]


# ---- loops that did not leave from Implement keep Implement Fix ----

def k_code_review_origin(sim):
    _wp(sim, 'WP1')
    sim.agent('check', 'CHECK-MODE: review abc050', [('Read', dict(file_path='a.rs'))],
              handback='FINDING HIGH contract-wrong x\nwp/FIX1.md')
    sim.agent('plan', 'contract-wrong x: re-plan', [('Edit', dict(file_path='plan.md'))], handback='replanned, wp/FIX1.md written')
    _impl_fix(sim)
    return 1, 1, 'fix_plan'


def k_smoke_origin(sim):
    _wp(sim, 'WP1')
    _smoke_fail(sim)
    _debug(sim)
    _plan_tw(sim)
    _impl_fix(sim)
    return 1, 1, 'fix_plan'


def k_code_gate_fix_in_implement_loop(sim):
    _not_mine(sim)
    _debug(sim, FIXED)
    sim.main_bash(f'{TASKRUN} C04')
    sim.main_bash(PIN)
    _fix_brief(sim)
    _impl_fix(sim)
    return 1, 1, None


def k_implement_loop_then_smoke_loop(sim):
    _notmine_replan(sim, review=False)
    _wp(sim, 'WP3')
    _review(sim, 'abc100')
    _smoke_fail(sim)
    _debug(sim)
    _plan_tw(sim)
    _impl_fix(sim)
    return 2, 1, 'fix_plan'


KEEPS = [n[2:] for n in list(globals()) if n.startswith('k_')]


@pytest.mark.parametrize('name', KEEPS)
def test_replan_keeps_fix_implement(tmp_path, name):
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    hs._plan_phase(sim)
    runs, fix_runs, src = globals()['k_' + name](sim)
    _snap, nodes, ed = _snap_parts(sim, tmp_path)
    assert nodes['implement']['runs'] == runs
    assert nodes['fix_implement']['runs'] == fix_runs
    if src:
        assert ed.get((src, 'fix_implement'), {}).get('count', 0) == 1
        assert ed.get((src, 'implement'), {}).get('count', 0) == runs - 1  # the earlier Implement loop's return only
