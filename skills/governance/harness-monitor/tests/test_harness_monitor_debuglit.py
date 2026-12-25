# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Round 4 (D41 / D42 / D45, plan.md §K3): Debug is lit only for a debug a fix loop follows or a failure opened;
`dbg_code_gate` needs fix-loop evidence."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import flow_state  # noqa: E402
import harness_sim as hs  # noqa: E402
import server  # noqa: E402
import test_harness_monitor_position as tpos  # noqa: E402

READONLY = 'Observed: wrong output on C04\nRoot cause: read-only diagnosis\nVerdict: diagnosed'
PROMOTE = f'python .laiath/scripts/validation_status.py promote .laiath/tasks/{hs.TASK} --target C04 && git commit -m fix'


def _debug(sim, handback=READONLY, **kw):
    return sim.agent('debug', 'debug C04 failure\nObserved: wrong output on C04', [('Bash', dict(command='cargo test'))],
                     handback=handback, **kw)


def _snap(sim, tmp_path):
    _p, snap = tpos._snap(sim, tmp_path)
    nodes, edges = tpos._parts(snap)
    return snap, nodes, edges


def _base(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    sim.agent('plan', 'Level 1 design', [('Write', dict(file_path='plan.md'))], handback='plan done')
    hs._impl_phase(sim, 1)
    return sim


def test_readonly_debug_then_review_not_debug(tmp_path):
    sim = _base(tmp_path)
    _debug(sim)
    tpos._review(sim, 'abc200')
    snap, nodes, _ed = _snap(sim, tmp_path)
    assert nodes['dbg_debug']['runs'] == 0
    assert nodes['dbg_code_gate']['runs'] == 0
    assert nodes['code_review']['runs'] == 1
    assert 'debug' not in snap['flow']['active_groups']
    assert not nodes['dbg_code_gate']['current'] and not nodes['dbg_debug']['current']


def test_fix_loop_code_gate_still_debug(tmp_path):
    sim = _base(tmp_path)
    _debug(sim, hs.FIXED('C04'))
    sim.runner(f'{hs.TASKRUN} C04')
    # new order (WP1 C-GATE, was fix-verify -> promote -> review): the code gate reviews the uncommitted fix, then promote
    tpos._review(sim, 'abc200')
    sim.main_bash(PROMOTE)
    _snap_, nodes, _ed = _snap(sim, tmp_path)
    assert nodes['dbg_debug']['runs'] == 1
    assert nodes['dbg_code_gate']['runs'] == 1


def test_debug_without_fix_loop_unlit(tmp_path):
    sim = _base(tmp_path)
    _debug(sim)
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP2.md', [('Edit', dict(file_path='b.rs'))],
              handback='WP2 done')
    sim.runner(f'{hs.TASKRUN} C04')
    _snap_, nodes, _ed = _snap(sim, tmp_path)
    assert nodes['dbg_debug']['runs'] == 0


def test_fail_opened_debug_stays_lit(tmp_path):
    sim = hs.s4(tmp_path / 'w')  # implement, smoke FAIL, then a running debug with no later loop act
    snap, nodes, ed = _snap(sim, tmp_path)
    assert nodes['dbg_debug']['state'] == 'running'
    assert snap['flow']['active_groups'] == ['debug']
    assert ed[('smoke', 'dbg_debug')]['count'] == 1
    assert nodes['dbg_debug']['current']


def test_fail_source_then_implement_does_not_keep_debug(tmp_path):
    sim = _base(tmp_path)
    sim.runner(f'{hs.TASKRUN} --tier smoke', handback='smoke FAIL', results='err')
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP2.md', [('Edit', dict(file_path='b.rs'))],
              handback='WP2 done')
    _debug(sim)
    _snap_, nodes, _ed = _snap(sim, tmp_path)
    assert nodes['dbg_debug']['runs'] == 0


def test_notmine_opened_debug_stays_lit(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    sim.agent('plan', 'Level 1 design', [('Write', dict(file_path='plan.md'))], handback='plan done')
    hs._impl_phase(sim, 1)
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP-BUILD-ULT.md', [('Bash', dict(command='pytest -q'))],
              handback='WP1 done\nNOT-MINE: FAIL -> debug .laiath/tmp/raw.log')
    _debug(sim)
    _snap_, nodes, ed = _snap(sim, tmp_path)
    assert nodes['dbg_debug']['runs'] == 1
    assert ('implement', 'dbg_debug') not in ed and ed[('build_ult', 'dbg_debug')]['count'] == 1  # R8: the stage carries NOT-MINE
    assert nodes['dbg_code_gate']['runs'] == 0


def test_testset_wrong_debug_keeps_handoff_edge(tmp_path):
    sim = hs._s4_base(tmp_path / 'w')
    _debug(sim, 'Observed: criterion wrong\nVerdict: TESTSET-WRONG\nNEXT: plan C04 TESTSET-WRONG')
    sim.agent('plan', 'Fix the test set: TESTSET-WRONG C04', [('Edit', dict(file_path='validation-testset.yaml'))],
              handback='testset fixed')
    _snap_, nodes, ed = _snap(sim, tmp_path)
    assert nodes['dbg_debug']['runs'] == 1
    assert ed[('dbg_debug', 'fix_plan')]['count'] == 1


def test_readonly_debug_then_fix_brief_loop_unlit(tmp_path):
    sim = _base(tmp_path)
    _debug(sim)
    tpos._review(sim, 'abc200')
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/FIX1.md', [('Edit', dict(file_path='c.rs'))],
              handback='FIX1 done')
    sim.main_bash(f'{hs.TASKRUN} C04')
    sim.main_bash(PROMOTE)
    tpos._review(sim, 'abc300')
    _snap_, nodes, _ed = _snap(sim, tmp_path)
    assert nodes['dbg_debug']['runs'] == 0
    assert nodes['dbg_code_gate']['runs'] == 0
    assert nodes['code_review']['runs'] == 2


def test_running_debug_lit_until_finished_readonly(tmp_path):
    sim = _base(tmp_path / 'a')
    _debug(sim, handback=None, running=True)
    _snap_, nodes, _ed = _snap(sim, tmp_path / 'a')
    assert nodes['dbg_debug']['state'] == 'running'
    assert nodes['dbg_debug']['current']
    sim = _base(tmp_path / 'b')
    _debug(sim, 'Observed: wrong output on C04\nRoot cause: read-only diagnosis\nNEXT: check')
    _snap_, nodes, _ed = _snap(sim, tmp_path / 'b')
    assert nodes['dbg_debug']['runs'] == 0


def test_testset_wrong_debug_without_fail_source_kept(tmp_path):
    sim = _base(tmp_path)
    _debug(sim, 'Observed: criterion wrong\nVerdict: TESTSET-WRONG\nNEXT: plan V01 TESTSET-WRONG')
    sim.agent('plan', 'Fix the test set: TESTSET-WRONG V01', [('Edit', dict(file_path='validation-testset.yaml'))],
              handback='testset fixed')
    _snap_, nodes, ed = _snap(sim, tmp_path)
    assert nodes['dbg_debug']['runs'] == 1
    assert ed[('dbg_debug', 'fix_plan')]['count'] == 1


def test_dropped_debug_still_in_flow_acts(tmp_path):
    sim = _base(tmp_path)
    _debug(sim)
    sim.flush()
    args = server.parse_args(['--out', str(tmp_path / 'out'), '--once', *sim.args()])
    ctx = collect.load_ctx(args)
    res = flow_state.compute(ctx, json.loads((HERE.parent / 'scripts' / 'flow.json').read_text(encoding='utf-8')))
    nodes = {n['id']: n for n in res['flow']['nodes']}
    assert nodes['dbg_debug']['runs'] == 0
    assert len(ctx.cache['flow_acts']['dbg_debug']) == 1
