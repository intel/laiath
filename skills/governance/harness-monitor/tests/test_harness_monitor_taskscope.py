# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Task cut (round 4, D38 / D40): agents and MAIN Bash calls older than task.json createdTs belong to an older task."""
import json
import sys
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import harness_sim as hs  # noqa: E402
import test_harness_monitor_position as tpos  # noqa: E402

mf = hs.mf


def _set_created(sim, value):
    p = sim.td / 'task.json'
    d = json.loads(p.read_text(encoding='utf-8'))
    d['createdTs'] = value
    p.write_text(json.dumps(d), encoding='utf-8')


def _ctx(sim):
    sim.flush()
    r = sim.root
    return collect.load_ctx(Namespace(
        home=str(r / 'home'), laiath=str(r / 'laiath'), artifacts=str(r / 'artifacts'), dump=None, work=None,
        now=None, env='ptl-linux', path_map=f'/work/laiath={r / "laiath"},/work/home={r / "home"}'))


def _runs(sim, tmp_path):
    _p, snap = tpos._snap(sim, tmp_path)
    nodes, _e = tpos._parts(snap)
    return {k: v['runs'] for k, v in nodes.items()}


def _old_then_new(sim):
    """Two older implement agents and an older MAIN Bash call, then (cut) a plan, an implement and a MAIN Bash call."""
    sim.agent('implement', 'WP-BRIEF: wp/WP1.md', [('Edit', dict(file_path='old.rs'))], handback='old WP done')
    sim.agent('implement', 'WP-BRIEF: wp/WP2.md', [('Edit', dict(file_path='old.rs'))], handback='old WP done')
    sim.main_bash('git status')
    cut = sim.t + 5
    sim.t += 10
    return cut


def test_flow_ignores_older_task_agents(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    cut = _old_then_new(sim)
    sim.agent('plan', 'Design the plan for t.', [('Write', dict(file_path='plan.md'))], handback='plan done')
    sim.agent('implement', 'WP-BRIEF: wp/WP3.md', [('Edit', dict(file_path='new.rs'))], handback='WP3 done')
    sim.main_bash('git status')
    base = _runs(sim, tmp_path / 'a')
    assert base['implement'] == 3 and base['plan'] == 1  # no usable cut (2026-10-14) keeps every agent
    _set_created(sim, mf._iso(cut))
    cutr = _runs(sim, tmp_path / 'b')
    assert cutr['implement'] == 1 and cutr['plan'] == 1
    ctx = _ctx(sim)
    assert collect.task_cut(ctx) == collect._its(mf._iso(cut))


def test_flow_ignores_older_main_bash(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    sim.main_bash(f'{hs.TASKRUN} --stale --target C04')
    cut = sim.t + 5
    sim.t += 10
    sim.agent('plan', 'Design the plan for t.', [('Write', dict(file_path='plan.md'))], handback='plan done')
    sim.agent('implement', 'WP-BRIEF: wp/WP3.md', [('Edit', dict(file_path='new.rs'))], handback='WP3 done')
    assert _runs(sim, tmp_path / 'a')['dbg_rerun_stale'] == 1  # no usable cut: the older MAIN call counts
    _set_created(sim, mf._iso(cut))
    assert _runs(sim, tmp_path / 'b')['dbg_rerun_stale'] == 0


def test_subtask_binding_ignores_older_task_agents(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    sim.agent('implement', 'WP-BRIEF: wp/WP1.md\nSUBTASK: t1', [('Edit', dict(file_path='o.rs'))], handback='old done')
    old_listed = sim.agent('implement', 'WP-BRIEF: wp/WP9.md', [('Edit', dict(file_path='o.rs'))], handback='old done')
    sim.t += 10
    cut = sim.t - 5
    sim.agent('implement', 'WP-BRIEF: wp/WP1.md\nSUBTASK: t1', [('Edit', dict(file_path='n.rs'))], handback='new done')
    sim.subtask(1, status='pending', started=False, agent_ids=[])
    sim.subtask(2, status='pending', started=False, agent_ids=[old_listed])  # RT-68: own agent_calls stays a binding
    first = {r['id']: r for r in collect.subtask_rows(_ctx(sim))['rows']}
    _set_created(sim, mf._iso(cut))
    rows = {r['id']: r for r in collect.subtask_rows(_ctx(sim))['rows']}
    # t1 binds only the newer agent once the older one is cut: its start moves to the new agent's t0
    assert first['t1']['started_at'] < cut <= rows['t1']['started_at']
    # RT-68: t2's own agent_calls names an older agent: bound as before the cut
    assert rows['t2']['started_at'] == first['t2']['started_at'] < cut


def test_first_impl_from_task_agents(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    sim.agent('implement', 'WP-BRIEF: wp/WP1.md', [('Edit', dict(file_path='o.rs'))], handback='old done')
    sim.t += 10
    cut = sim.t - 5
    sim.t += 40
    created = sim.t  # registered after the older implement, before this task's first implement
    sim.t += 40
    sim.agent('implement', 'WP-BRIEF: wp/WP2.md', [('Edit', dict(file_path='n.rs'))], handback='new done')
    sim.subtask(2, status='pending', started=False, created=created)
    mid = lambda ctx: next(r for r in collect.subtask_rows(ctx)['rows'] if r['id'] == 't2')['added_mid_run']  # noqa: E731
    assert mid(_ctx(sim)) is True  # no cut: the older implement is the first implement
    _set_created(sim, mf._iso(cut))
    assert mid(_ctx(sim)) is False  # cut: the first implement is this task's


def test_future_created_ignored(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    cut = _old_then_new(sim)
    sim.agent('plan', 'Design the plan for t.', [('Write', dict(file_path='plan.md'))], handback='plan done')
    # future createdTs: ignored, every agent counts
    _set_created(sim, mf._iso(sim.now + 86400))
    ctx = _ctx(sim)
    assert collect.task_cut(ctx) is None
    assert _runs(sim, tmp_path / 'a')['implement'] == 2
    # RT-67: unparsable value: every agent counts
    _set_created(sim, 'garbage')
    assert collect.task_cut(_ctx(sim)) is None
    assert _runs(sim, tmp_path / 'b')['implement'] == 2
    # missing field and missing file: no cut
    _set_created(sim, None)
    assert collect.task_cut(_ctx(sim)) is None
    # date-only value: _its parses it (local midnight), so it is a cut; asserted as _its returns it
    _set_created(sim, '2026-10-20')
    want = collect._its('2026-10-20')
    assert want is not None and collect.task_cut(_ctx(sim)) == want
    # an agent with t0 == cut is kept (>=): cut exactly at the first implement's start
    first_t0 = min(a.t0 for a in _ctx(sim).run.agents.values() if a.type == 'implement')
    _set_created(sim, first_t0)
    assert collect.task_cut(_ctx(sim)) == first_t0
    assert _runs(sim, tmp_path / 'c')['implement'] == 2
    assert cut > first_t0


def test_preimpl_replan_is_design(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    sim.agent('implement', 'WP-BRIEF: wp/WP1.md', [('Edit', dict(file_path='old.rs'))], handback='old done')
    sim.t += 10
    cut = sim.t - 5
    sim.t += 10
    sim.agent('plan', 'Design the plan for t.', [('Write', dict(file_path='plan.md'))], handback='plan done')
    sim.agent('plan', 'Revise the plan: append a section to the existing plan.md', [('Edit', dict(file_path='plan.md'))],
              handback='revised')
    _set_created(sim, mf._iso(cut))
    r = _runs(sim, tmp_path / 'a')
    assert r['fix_plan'] == 0 and r['plan'] == 2 and r['implement'] == 0


def test_postimpl_replan_still_fix_plan(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    sim.agent('plan', 'Design the plan for t.', [('Write', dict(file_path='plan.md'))], handback='plan done')
    sim.agent('implement', 'WP-BRIEF: wp/WP1.md', [('Edit', dict(file_path='n.rs'))], handback='WP1 done')
    sim.agent('plan', 'Revise the plan: append a section to the existing plan.md', [('Edit', dict(file_path='plan.md'))],
              handback='revised')
    r = _runs(sim, tmp_path / 'a')
    assert r['plan'] == 1 and r['fix_plan'] == 1 and r['implement'] == 1
