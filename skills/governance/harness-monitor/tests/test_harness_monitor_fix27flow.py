# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""FIX27b: phrase re-plan detector after plan, multi-stage runner, stray MAIN commit (D35), working-tree review (D36)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402
import test_harness_monitor_position as tpos  # noqa: E402

TASKRUN = hs.TASKRUN
PROMOTE = f'python .laiath/scripts/validation_status.py promote .laiath/tasks/{hs.TASK} --target C04'


def _debugged(sim):
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))


def _nodes_edges(sim, tmp_path):
    _p, snap = tpos._snap(sim, tmp_path)
    nodes, ed = tpos._parts(snap)
    return snap, nodes, ed


def test_first_design_plan_naming_scope_additions_is_not_replan(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    sim.agent('plan', 'Design the plan for t. Name protected paths on a Scope additions: line.',
              [('Write', dict(file_path='plan.md'))], handback='plan done')
    _s, nodes, _e = _nodes_edges(sim, tmp_path)
    assert nodes['plan']['runs'] == 1 and nodes['fix_plan']['runs'] == 0


def test_phrase_plan_after_a_plan_is_replan(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    sim.agent('plan', 'Design the plan for t.', [('Write', dict(file_path='plan.md'))], handback='plan done')
    sim.agent('plan', 'Revise the plan: append a section to the existing plan.md', [('Edit', dict(file_path='plan.md'))],
              handback='revised')
    _s, nodes, _e = _nodes_edges(sim, tmp_path)
    assert nodes['plan']['runs'] == 2 and nodes['fix_plan']['runs'] == 0


def test_multi_stage_runner_lights_stale_and_promote(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    _debugged(sim)
    sim.agent('runner', 'run the fix proof', [('Bash', dict(command=f'{TASKRUN} C04')),
                                             ('Bash', dict(command=f'{TASKRUN} --stale --target C04')),
                                             ('Bash', dict(command=PROMOTE))], handback='done')
    snap, nodes, ed = _nodes_edges(sim, tmp_path)
    assert [nodes[k]['runs'] for k in ('dbg_fix_verify', 'dbg_rerun_stale', 'dbg_promote_commit')] == [1, 1, 1]
    assert not [e for e in snap['flow']['edges'] if e['kind'] == 'bypass' and e['count']
                and (e['from'], e['to']) == ('dbg_fix_verify', 'dbg_code_gate')]


def test_single_stage_runner_is_unchanged(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    _debugged(sim)
    sim.runner(f'{TASKRUN} C04', handback='done')
    _s, nodes, _e = _nodes_edges(sim, tmp_path)
    assert [nodes[k]['runs'] for k in ('dbg_fix_verify', 'dbg_rerun_stale', 'dbg_promote_commit')] == [1, 0, 0]


def test_main_commit_without_runner_act_is_not_promote(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    _debugged(sim)
    sim.main_bash('git commit -m branch-switch')
    _s, nodes, _e = _nodes_edges(sim, tmp_path)
    assert nodes['dbg_promote_commit']['runs'] == 0


def test_docs_commit_after_remaining_is_not_promote(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    tpos._review(sim, 'abc100')
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/FIX1.md', [('Edit', dict(file_path='c.rs'))],
              handback='FIX1 done')
    sim.main_bash(f'{TASKRUN} C04')
    sim.main_bash(f'{TASKRUN} --stale --target C04')
    sim.main_bash(f'{PROMOTE} && git commit -m fix1')
    tpos._review(sim, 'abc200')
    sim.main_bash(f'{TASKRUN} --remaining')
    sim.main_bash('git commit -m docs')
    _s, nodes, _e = _nodes_edges(sim, tmp_path)
    assert nodes['dbg_promote_commit']['runs'] == 1


def test_working_tree_review_is_code_review_not_code_gate(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    _debugged(sim)
    sim.agent('check', 'CHECK-MODE: review working-tree@abc', [('Read', dict(file_path='a.rs')),
                                                              hs.mf.record_call('review', 'clear')], handback=hs.CHECK_CLEAR)
    _s, nodes, _e = _nodes_edges(sim, tmp_path)
    assert nodes['code_review']['runs'] == 1 and nodes['dbg_code_gate']['runs'] == 0


def _one_plan(tmp_path, prompt, tools):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    sim.agent('plan', prompt, tools, handback='done')
    _s, nodes, _e = _nodes_edges(sim, tmp_path)
    return nodes['plan']['runs'], nodes['fix_plan']['runs']


APPEND = f"cat >> .laiath/tasks/{hs.TASK}/plan.md <<'EOF'\nRound 3\nEOF"


def test_first_plan_md_edit_is_replan(tmp_path):
    assert _one_plan(tmp_path, 'Design t.', [('Edit', dict(file_path='plan.md'))]) == (1, 0)


def test_first_plan_md_bash_append_is_replan(tmp_path):
    assert _one_plan(tmp_path, 'Design t.', [('Bash', dict(command=APPEND))]) == (1, 0)


def test_write_then_edit_plan_md_is_first_design(tmp_path):
    assert _one_plan(tmp_path, 'Design t.', [('Write', dict(file_path='plan.md')),
                                             ('Edit', dict(file_path='plan.md'))]) == (1, 0)


def test_l2rt_plan_with_append_is_not_fix_plan(tmp_path):
    _p, fix = _one_plan(tmp_path, 'L2-RT: dispose RT-DISPOSE ids', [('Bash', dict(command=APPEND))])
    assert fix == 0


def test_uncommitted_working_tree_delta_review_is_code_review(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    _debugged(sim)
    sim.agent('check', 'CHECK-MODE: review a7e1ff758 (uncommitted working-tree delta', [
        ('Read', dict(file_path='a.rs')), hs.mf.record_call('review', 'clear')], handback=hs.CHECK_CLEAR)
    _s, nodes, _e = _nodes_edges(sim, tmp_path)
    assert nodes['code_review']['runs'] == 1 and nodes['dbg_code_gate']['runs'] == 0
