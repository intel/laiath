# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Fix-verify must light for headless runs (build 75, issue 1662): `validation_status.py run <task> V14 --detach`.

Build 75's runner items t76 / t97 / t116 ran `run <task> <id> --detach` (CLAUDE.md "Waiting on background work") and
every dbg_fix_verify bash_re allowed only `--machine|--timeout` / `--force` around the case id, so the node stayed idle
and the runner items read `nodes: []`. Four tests, all table-driven:
- the command-form matrix (must-match / must-NOT, per agent context), incl. the debug-graph `--at-base` rule;
- each dbg_fix_verify rule alone (its own `after` act, agent and prompt);
- the sibling detectors (`--stale`, tier sweeps, probe / `--at-base`) still take their `--detach` forms;
- end-to-end flow_state replays of the runner forms after a fix (and the forms that must stay dark).
"""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
sys.path.insert(0, str(HERE))
import flow_state  # noqa: E402
import harness_sim as hs  # noqa: E402
from test_harness_monitor_debugloop import PIN, PROMOTE, _review, _smoke_fail, _snap_parts, _stage  # noqa: E402

FLOW = json.loads((HERE.parent / 'scripts' / 'flow.json').read_text(encoding='utf-8'))
NODES = {n['id']: n for n in FLOW['nodes']}
VS = 'python .laiath/scripts/validation_status.py'
T = '.laiath/tasks/10-28-issue-1662'
GRAPH_PROMPT = 'Execute debug experiment exp-1 from .laiath/tasks/10-28-issue-1662/debug-graph-4.json'
FV_PROMPT = 'FIX-VERIFY: V14'


def _hits(nid, atype, prompt, cmd, first):
    """The detectors of node `nid` that match this one Bash call of an agent of type `atype`."""
    return [d for d in NODES[nid]['detect']
            if flow_state._match(d, atype, prompt, [(5.0, cmd)], 10.0, first, dict(first)) is not None]


# (agent type, runner prompt, acts that already happened) - the three ways a fix-verify run is reached
CONTEXTS = [('runner', 'run validation', {'dbg_debug': 1.0}), ('MAIN', '', {'dbg_debug': 1.0}),
            ('runner', FV_PROMPT, {'fix_plan': 1.0})]

MUST_MATCH = [
    f'{VS} run {T} V14 --detach',                                   # D7
    f'{VS} run {T} --detach V14',                                   # D8
    f'{VS} run {T} V14 2>&1',                                       # D9
    f'{VS} run {T} V14 2>&1 | tail -5',
    f'{VS} run {T} V14 --detach 2>&1 | tail -5',
    f'{VS} run {T} --detach V14 2>&1',
    f'{VS} run {T} V01 --machine gpu --detach',
    f'cd /work/laiath && {VS} run {T} V01 --detach; {VS} wait {T} --max 540',
]
MUST_NOT = [                                                         # D10
    f'{VS} run {T} --tier tier0 --detach',
    f'{VS} run {T} --detach --tier tier1',
    f'{VS} run {T} --tier tier2 --detach',
    f'{VS} run {T} --stale --target V01,V03 --detach',
    f'{VS} run {T} --remaining --detach',
    f'{VS} run {T} --detach --remaining 2>&1 | tail',
    f'{VS} probe {T} --detach',
    f'{VS} wait {T} --max 540',
    f'{VS} run {T} V13 --at-base --detach',
]


# (id, agent, prompt, acts so far, command, must match dbg_fix_verify)
ROWS = [(f'match{i}-{c[0]}', c[0], c[1], c[2], cmd, True) for i, cmd in enumerate(MUST_MATCH) for c in CONTEXTS]
ROWS += [(f'not{i}-{c[0]}', c[0], c[1], c[2], cmd, False) for i, cmd in enumerate(MUST_NOT) for c in CONTEXTS]
ROWS += [  # the debug-graph rule keeps `--at-base` and accepts `--detach` on both sides (DA-1)
    ('graph-after', 'runner', GRAPH_PROMPT, {'dbg_debug': 1.0}, f'{VS} run {T} V13 --at-base --detach', True),
    ('graph-before', 'runner', GRAPH_PROMPT, {'dbg_debug': 1.0}, f'{VS} run {T} V13 --detach --at-base', True),
    ('graph-pipe', 'runner', GRAPH_PROMPT, {'dbg_debug': 1.0}, f'{VS} run {T} --detach V13 --at-base 2>&1 | tail -5', True),
    # K2: after a Re-plan only a runner with a FIX-VERIFY: line is a fix proof; no MAIN rule, no other runner
    ('replan-plain-runner', 'runner', 'run validation', {'fix_plan': 1.0}, f'{VS} run {T} V14 --detach', False),
    ('replan-main', 'MAIN', '', {'fix_plan': 1.0}, f'{VS} run {T} V14 --detach', False),
    ('nothing-before', 'runner', FV_PROMPT, {}, f'{VS} run {T} V14 --detach', False),
]
# RT-10: a flag BEFORE the task path. The K1 regexes read the first token after `run ` as the task (`\S+`) and need a
# case id right after it, so `--detach` there is taken as the task and `.laiath/tasks/x` is no case id: no match today.
# Locked as the current behaviour (the real runner commands put the task first), not as a wanted one.
ROWS += [(f'flag-before-task-{c[0]}', c[0], c[1], c[2], f'{VS} run --detach {T} V14', False) for c in CONTEXTS]


@pytest.mark.parametrize('atype,prompt,first,cmd,want', [r[1:] for r in ROWS], ids=[r[0] for r in ROWS])
def test_fix_verify_command_matrix(atype, prompt, first, cmd, want):
    assert bool(_hits('dbg_fix_verify', atype, prompt, cmd, first)) == want, (atype, first, cmd)


def test_fix_verify_rule_by_rule():
    """Each rule alone, with its own `after` act, agent and prompt (a rule hidden behind an earlier one in the
    first-match order would otherwise go untested)."""
    rules = NODES['dbg_fix_verify']['detect']
    assert len(rules) == 6
    assert {r['after'] for r in rules} == {'dbg_debug', 'fix_implement', 'fix_plan'}
    for r in rules:
        prompt = GRAPH_PROMPT if 'debug-graph' in (r.get('prompt_re') or '') else \
            FV_PROMPT if 'FIX-VERIFY:' in (r.get('prompt_re') or '') else ''
        first = {r['after']: 1.0}
        for cmd in (f'{VS} run {T} V14 --detach', f'{VS} run {T} --detach V14 2>&1 | tail -5'):
            assert flow_state._match(r, r['agent'], prompt, [(5.0, cmd)], 10.0, first, dict(first)) is not None, (r, cmd)
        for cmd in (f'{VS} run {T} --tier tier0 --detach', f'{VS} run {T} --remaining --detach'):
            assert flow_state._match(r, r['agent'], prompt, [(5.0, cmd)], 10.0, first, dict(first)) is None, (r, cmd)
    # exactly one fix_plan rule, a runner rule with the FIX-VERIFY: prompt condition
    fp = [r for r in rules if r['after'] == 'fix_plan']
    assert len(fp) == 1 and fp[0]['agent'] == 'runner' and fp[0].get('prompt_re') == 'FIX-VERIFY:'


SIBLINGS = [  # (node, command, extra acts the detector's `after` needs)
    ('dbg_rerun_stale', f'{VS} run {T} --stale --target V01 --detach', {}),
    ('smoke', f'{VS} run {T} --tier tier0 --detach', {}),
    ('full', f'{VS} run {T} --remaining --detach', {}),
    ('full', f'{VS} run {T} --tier tier1 --detach', {}),
    ('tier2', f'{VS} run {T} --tier tier2 --detach', {}),
    ('plan_review', f'{VS} probe {T} --detach', {'plan': 1.0}),
    ('plan_review', f'{VS} run {T} V13 --at-base --detach', {'plan': 1.0}),
    ('fix_plan_review', f'{VS} probe {T} --detach', {'fix_plan_review': 1.0}),
    ('fix_plan_review', f'{VS} run {T} V13 --at-base --detach', {'fix_plan_review': 1.0}),
]


@pytest.mark.parametrize('nid,cmd,first', SIBLINGS, ids=[f'{s[0]}-{i}' for i, s in enumerate(SIBLINGS)])
def test_sibling_detectors_accept_detach(nid, cmd, first):
    """D4-D6: no regex change was needed for the sibling detectors; they keep matching their `--detach` forms.
    The runner probe detectors read the dispatch prompt (it carries the command), the MAIN ones the Bash call."""
    for atype in ('runner', 'MAIN'):
        assert _hits(nid, atype, cmd, cmd, first), (nid, atype, cmd)


# ---- end to end: build 75's raw runner forms replayed through flow_state.compute ----

TD = f'.laiath/tasks/{hs.TASK}'
TASKRUN = hs.TASKRUN
RUN_PROMPT = 'SUBTASK: t97\nFIX-VERIFY: C04\nProve the C04 fix.'
TIER1_FAIL = 'C03 tier1 gpu FAIL 12.0 .laiath/tmp/c03.log\n'


def _after_debug(sim):
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    _smoke_fail(sim)
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))


def _after_replan(sim):
    """A contract-wrong Re-plan with no debug and no Implement Fix act before the proof run."""
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('check', 'CHECK-MODE: review abc050', [('Read', dict(file_path='a.rs'))],
              handback='FINDING HIGH contract-wrong x\nwp/FIX1.md')
    sim.agent('plan', 'contract-wrong x: re-plan', [('Edit', dict(file_path='plan.md'))],
              handback='replanned, wp/FIX1.md written')


def _runner(prep, cmd, prompt, **kw):
    def build(sim):
        prep(sim)
        return sim.runner(cmd, prompt=prompt, handback='C04 PASS', **kw)
    return build


def _replan_unstarted_stale(sim):
    """test_harness_monitor_debugloop.test_unstarted_fix_skips_fix_verify, with an earlier contract-wrong Re-plan
    act and `--detach` on the stale sweep: no FIX-VERIFY runner, so no Fix-verify."""
    _after_replan(sim)
    sim.agent('check', 'CHECK-MODE: review abc100', [('Read', dict(file_path='a.rs')), hs.mf.record_call('review', 'not_clear')],
              handback=f'FINDING MED\n{TD}/wp/FIX1.md')
    sim.agent('implement', f'WP-BRIEF: {TD}/wp/FIX1.md', [('Edit', dict(file_path='c.rs'))], handback='FIX-READY: C04')
    _stage(sim)
    sim.main_bash(PIN)
    _review(sim, 'eea920561352e865e3949c5a6809a8ebc1b024eb')
    rid = sim.runner(f'{TASKRUN} --stale --target C04 --detach', handback='sweep done')
    sim.main_bash(PROMOTE)
    return rid


def _fv_then_remaining(sim):
    """RT-2: one runner proves the fix, promotes, then starts the sweep. Credited to Fix-verify only (first matching
    detector per agent, plan.md Accepted risks): the sweep lights no tier node."""
    _after_debug(sim)
    sim.case(3, tier='tier1', outcome='FAIL', state='fresh')
    sim.runs.append(dict(case='C03', outcome='FAIL', commit='abc123', tier='tier1', machine='gpu', duration_s=12,
                         tree='t', timestamp=hs.mf._iso(sim.t + 20)))
    cmd = (f'{TASKRUN} C04 --detach\n{VS} wait {TD} --max 540\n{VS} promote {TD} --target C04\n'
           f'{TASKRUN} --remaining --detach')
    return sim.runner(cmd, prompt=RUN_PROMPT, handback='C04 PASS, promoted, sweep started', results=TIER1_FAIL)


# name -> (builder returning the runner aid, dbg_fix_verify runs wanted)
REPLAYS = {
    'debug-after': (_runner(_after_debug, f'{TASKRUN} C04 --detach\n{VS} wait {TD} --max 540', RUN_PROMPT), 1),
    'detach-before': (_runner(_after_debug, f'{VS} run {TD} --detach C04 2>&1 | tail -5', RUN_PROMPT), 1),
    'replan-only': (_runner(_after_replan, f'{TASKRUN} C04 --detach', 'FIX-VERIFY: C04'), 1),
    'sweep-not-fv': (_runner(_after_debug, f'{TASKRUN} --tier smoke --detach', RUN_PROMPT), 0),
    'replan-then-plain-run': (_runner(_after_replan, f'{TASKRUN} C04 --detach', 'run validation'), 0),  # RT-17
    'replan-unstarted-stale': (_replan_unstarted_stale, 0),                                              # RT-17
    'fv-then-remaining': (_fv_then_remaining, 1),                                                        # RT-2
}


@pytest.mark.parametrize('name', list(REPLAYS))
def test_replayed_runner_fix_verify_lights(tmp_path, name):
    build, want = REPLAYS[name]
    sim = hs.Sim(tmp_path / 'w', elapsed=8000)
    rid = build(sim)
    snap, nodes, _ed = _snap_parts(sim, tmp_path)
    assert nodes['dbg_fix_verify']['runs'] == want, name
    item = next(i for i in snap['flow']['runner_work']['items'] if i['aid'] == rid)
    assert ('dbg_fix_verify' in item['nodes']) == bool(want), (name, item['nodes'])  # the field that read [] in build 75
    if name.startswith('replan'):
        assert nodes['dbg_debug']['runs'] == 0
        if name != 'replan-unstarted-stale':
            assert nodes['fix_implement']['runs'] == 0  # lit by the Re-plan act alone (D3)
    if name == 'fv-then-remaining':
        assert nodes['full']['runs'] == 0 and nodes['tier2']['runs'] == 0
        assert 'full' not in item['nodes'] and 'tier2' not in item['nodes']
    if name == 'replan-unstarted-stale':
        assert nodes['dbg_rerun_stale']['runs'] == 1  # the stale sweep itself was detected (its `--detach` form)


def test_replan_only_credits_fix_plan_edge(tmp_path):
    """RT-6: the replan-only replay lights Fix-verify through the K2 rule; flow.json has no direct fix_plan ->
    dbg_fix_verify edge, so the act is reached over `next` edges through the stages that never ran (synthetic `bypass`
    edge) and that edge counts once."""
    build, _want = REPLAYS['replan-only']
    sim = hs.Sim(tmp_path / 'w', elapsed=8000)
    build(sim)
    _snap, nodes, ed = _snap_parts(sim, tmp_path)
    assert nodes['dbg_fix_verify']['runs'] == 1
    assert ed[('fix_plan', 'dbg_fix_verify')]['count'] == 1


def test_fix_verify_prompt_with_at_base_call_is_not_fix_verify(tmp_path):
    """RT-9: a runner whose prompt carries `FIX-VERIFY: C04` but whose call is `run <task> C04 --at-base --detach`.
    Only the debug-graph rule accepts `--at-base`, and it needs a debug-graph prompt, so Fix-verify stays dark; the
    plan-review runner rules (`--at-base` probe forms) carry `FIX-VERIFY:` in their exclude_re, so the run is credited
    to neither Plan review nor Re-plan review either (the prompt, not the call, is what they read)."""
    sim = hs.Sim(tmp_path / 'w', elapsed=8000)
    rid = _runner(_after_replan, f'{TASKRUN} C04 --at-base --detach', 'FIX-VERIFY: C04')(sim)
    snap, nodes, _ed = _snap_parts(sim, tmp_path)
    assert nodes['dbg_fix_verify']['runs'] == 0
    item = next(i for i in snap['flow']['runner_work']['items'] if i['aid'] == rid)
    assert not {'dbg_fix_verify', 'plan_review', 'fix_plan_review'} & set(item['nodes']), item['nodes']
