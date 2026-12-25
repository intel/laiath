# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Started-cases tier lighting (plan.md K5, rules K6; scope D19-D27, ledger R10-R14): a spanning sweep (`--remaining`,
`--tier all|full`) lights only the tier nodes whose cases started in its window - a non-`at_base` run record
timestamped between the call and the next `validation_status.py run` call of any agent (or now), the running case of
a non-`at_base` marker written after the call while no later run call exists, or the case of a FAIL row. A tier with no
started case gets no act (idle, no run, not in `flow.position`); only the running case's tier runs, the other lit nodes
are done. Build 75 evidence: evidence/build75-api-state-tier2.json (flow.position ['full','tier2'], tier2 running, runner
item nodes ['full','tier2'], validation.running_case V20 = a tier1 case, all 8 tier2 cases `not run`).

Fixtures are synthetic harness_sim workspaces on the tiersplit testset STD (C01 tier0, C02 tier1, C03 tier2); no process
is spawned by a fixture. `flow.position` and the runner_work item `nodes` are compared on the tier nodes (smoke / full /
tier2) only: other nodes (a debug act, the implement WP) may be newer and are not what the rule governs.
"""
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402
import test_harness_monitor_tiersplit as tsp  # noqa: E402
import test_harness_monitor_position as tpos  # noqa: E402

sys.path.insert(0, str(hs.SERVER.parent))
import collect  # noqa: E402
import server  # noqa: E402

T = hs.TASKRUN
WAIT = f'python .laiath/scripts/validation_status.py wait .laiath/tasks/{hs.TASK} --max 540'
PROMOTE = f'python .laiath/scripts/validation_status.py promote .laiath/tasks/{hs.TASK} --target C02'
STD, NODES, _base, _flow, _row = tsp.STD, tsp.NODES, tsp._base, tsp._flow, tsp._row
I, D, R = (0, 'idle'), (1, 'done'), (1, 'running')  # (runs, state)


def _iso(t):
    return hs.mf._iso(t)


def _rec(sim, case, at, **kw):
    """One run record ending at epoch `at` (validation_status.py stamps the case END). where= runs | pending | history."""
    where = kw.pop('where', 'runs')
    rec = dict(case=case, outcome='PASS', commit='abc123', machine='gpu', duration_s=10, tree='t', timestamp=_iso(at))
    rec.update(kw)
    if where == 'runs':
        sim.runs.append(rec)
    elif where == 'pending':
        sim.pending.append(rec)
    else:
        with open(sim.td / 'validation-pending-history.jsonl', 'a', encoding='utf-8', newline='') as f:
            f.write(hs.mf._jl([rec]))


def _marker(sim, case, at, **kw):
    hs.mf._wjson(sim.td / '.validation-running.json', dict(case=case, started_at=_iso(at), pid=os.getpid(),
                                                            cmd=f'echo {case}', **kw))


def _runner_row(cmd, recs=(), marker=None, running=False):
    """Builder: one runner with `cmd` (finished, or running) and records (case, seconds after its first call, kw)."""
    def build(sim):
        c0 = sim.t + 5  # a runner's first Bash call is stamped t0 + 5
        aid = sim.runner(cmd, **(dict(running=True) if running else dict(handback='exit 0')))
        for case, dt, *kw in recs:
            _rec(sim, case, c0 + dt, **(kw[0] if kw else {}))
        if marker:
            sim.marker(marker)
        return aid
    return build


def _main_row(cmd, recs=()):
    def build(sim):
        c0 = sim.t  # a MAIN call is stamped sim.t
        sim.main_bash(cmd)
        for case, dt in recs:
            _rec(sim, case, c0 + dt)
        return None
    return build


def _b_cut(sim):  # RT: a record after a later `run <task> <id>` call is not credited to the sweep
    c0 = sim.t + 5
    aid = sim.runner(f'{T} --remaining', handback='exit 0')
    _rec(sim, 'C01', c0 + 20)
    sim.main_bash(f'{T} C02')
    _rec(sim, 'C03', sim.t + 20)
    return aid


def _b_job(marker):  # RT-34: a detached sweep outlives the runner that started it (JOB-RUNNING hand-off to a `wait` runner)
    def build(sim):
        c0 = sim.t + 5
        aid = sim.runner(f'{T} --remaining --detach; {WAIT}', handback='JOB-RUNNING')
        _rec(sim, 'C02', c0 + 30)
        sim.runner(WAIT, running=True)
        if marker:
            sim.marker('C03')
        else:
            _rec(sim, 'C03', c0 + 100)  # after runner 1 ended (t0 + 60): the window is not bounded by its end
        return aid
    return build


def _b_debug_proof(sim):  # RT-35: a debug agent's `run <task> C01` closes the MAIN sweep's window
    c0 = sim.t
    sim.main_bash(f'{T} --remaining --detach')
    _rec(sim, 'C03', c0 + 8, outcome='FAIL', duration_s=5)
    d0 = sim.t + 5
    sim.agent('debug', 'debug C03 failure\nObserved: x',
              [('Edit', dict(file_path='src/x.rs')), ('Bash', dict(command=f'{T} C01'))], handback=hs.FIXED('C01'))
    _rec(sim, 'C01', d0 + 20)
    tpos._review(sim, 'abc100')
    return None


def _b_second(sim):  # RT-22: the sweep is the runner's 2nd run call; the records of its 1st run call are older
    t0 = sim.t

    def at(k):
        return t0 + 5 + 30 * k
    cmds = [f'{T} C02 --detach', WAIT, PROMOTE, f'{T} --remaining --detach', WAIT]
    aid = sim.agent('runner', 'run validation', [('Bash', dict(command=c)) for c in cmds], handback='exit 0', gap=30, dur=250)
    _rec(sim, 'C02', at(0) + 20)
    _rec(sim, 'C01', at(3) + 20)
    _rec(sim, 'C03', at(3) + 40)
    return aid


def _b_atbase(sim):  # RT-23: an `--at-base` run is no cut, and its marker lights nothing
    c0 = sim.t
    sim.main_bash(f'{T} --remaining --detach')
    _rec(sim, 'C02', c0 + 20)
    sim.t = c0 + 30  # after the sweep job ended: an `--at-base` call beside a live job is refused (RUN-ACTIVE)
    sim.main_bash(f'{T} C03 --at-base --detach')
    _marker(sim, 'C03', sim.now - 90, at_base=True)
    return None


def _b_refused(sim):  # RT-24: a call answered RUN-ACTIVE starts nothing and does not close the window
    c0 = sim.t + 5
    aid = sim.runner(f'{T} --remaining --detach', handback='exit 0')
    _rec(sim, 'C02', c0 + 20)
    d0 = sim.t + 5
    sim.agent('debug', 'debug C03\nObserved: x', [('Bash', dict(command=f'{T} --remaining --detach'))],
              results=[('err', 'Exit code 6\nRUN-ACTIVE: a run of this task is active')], handback='Observed: x')
    _rec(sim, 'C03', d0 + 30)
    return aid


def _b_stale_marker(sim):  # RT-31: a marker written before the call is a stale one
    c0 = sim.t + 5
    aid = sim.runner(f'{T} --remaining --detach', running=True)
    _marker(sim, 'C02', c0 - 100)
    return aid


def _code_gate_detected(nodes):
    assert nodes['dbg_code_gate']['runs'] == 1


FAIL3 = [('smoke', 'PASS'), ('tier1', 'PASS'), ('tier2', 'FAIL')]
REM, ALL = f'{T} --remaining', f'{T} --tier all'
# name -> (testset, builder, ((runs, state) of smoke, full, tier2), tier nodes of flow.position, tier nodes of the sweep
# runner's item (None: no runner), extra check)
ROWS = {
    'none-started': (STD, _runner_row(REM, running=True), (I, I, I), [], []),
    'tier0-only': (STD, _runner_row(REM, [('C01', 20)]), (D, I, I), ['smoke'], ['smoke']),
    'tier1-marker': (STD, _runner_row(f'{REM} --detach', marker='C02', running=True), (I, R, I), ['full'], ['full']),
    'tier1-and-tier2': (STD, _runner_row(REM, [('C02', 20), ('C03', 40)]), (I, D, D), ['tier2'], ['full', 'tier2']),
    'tier-all': (STD, _runner_row(ALL, [('C02', 20)]), (I, D, I), ['full'], ['full']),
    'detach': (STD, _runner_row(f'{REM} --detach; {WAIT}', [('C01', 20), ('C02', 40)]), (D, D, I), ['full'], ['smoke', 'full']),
    'main-detach': (STD, _main_row(f'{REM} --detach', [('C02', 20)]), (I, D, I), ['full'], None),
    'pending-record': (STD, _runner_row(REM, [('C02', 20, dict(where='pending'))]), (I, D, I), ['full'], ['full']),
    'at-base-record': (STD, _runner_row(REM, [('C02', 20, dict(at_base=True))]), (I, I, I), [], []),
    'outside-window': (STD, _runner_row(REM, [('C02', -30), ('C01', 20)]), (D, I, I), ['smoke'], ['smoke']),
    'cut-by-next-run': (STD, _b_cut, (D, I, I), ['smoke'], ['smoke']),
    'job-running-handoff': (STD, _b_job(True), (I, D, R), ['tier2'], ['full', 'tier2']),
    'job-handoff-record': (STD, _b_job(False), (I, D, D), ['tier2'], ['full', 'tier2']),
    'debug-proof-after-main-sweep': (FAIL3, _b_debug_proof, (I, I, (1, 'failed')), [], None, _code_gate_detected),
    'second-call-sweep': (STD, _b_second, (D, I, D), ['tier2'], ['smoke', 'tier2']),
    'at-base-marker': (STD, _b_atbase, (I, D, I), [], None),  # the main `--at-base` call is a plan_review act, the latest started step
    'refused-does-not-cut': (STD, _b_refused, (I, D, D), ['tier2'], ['full', 'tier2']),
    'stale-marker': (STD, _b_stale_marker, (I, I, I), [], []),
    'history-record': (STD, _runner_row(REM, [('C02', 20, dict(where='history'))]), (I, D, I), ['full'], ['full']),
    'off-testset-tier2': (STD, _runner_row(REM, [('X99', 20, dict(tier='tier2'))]), (I, I, D), ['tier2'], ['tier2']),
}


@pytest.mark.parametrize('name', [pytest.param(n, marks=pytest.mark.heavy) if n == 'pending-record' else n for n in ROWS])
def test_sweep_lights_started_tiers(tmp_path, name):  # D19, D20, D22 (+ RT-22..RT-35 rows)
    spec, build, want, pos, rw, *extra = ROWS[name]
    sim = _base(tmp_path, spec)
    aid = build(sim)
    snap, nodes, _ed = _flow(sim, tmp_path / 'a')
    got = tuple((nodes[k]['runs'], nodes[k]['state']) for k in NODES)
    assert got == want, got
    assert [p for p in snap['flow']['position'] if p in NODES] == pos
    if rw is not None:
        item = next(i for i in snap['flow']['runner_work']['items'] if i['aid'] == aid)
        assert [n for n in item['nodes'] if n in NODES] == rw
    for check in extra:
        check(nodes)


# build 75 evidence/build75-api-state-tier2.json: tier0 4 PASS, tier1 7 (4 PASS), tier2 8 not run (nodes[tier2].cases total 8)
SPEC75 = [('smoke', 'PASS')] * 4 + [('tier1', 'PASS')] * 4 + [('tier1', 'FAIL'), ('tier1', None), ('tier1', None)] + [('tier2', None)] * 8


def test_tier2_snapshot_replay(tmp_path):  # D23, RT-27
    # snapshot fields: flow.nodes[tier2] state running / runs 2 / current, flow.position ['full','tier2'], the running
    # runner `run <task> --remaining --detach` then `wait` with nodes ['full','tier2'], validation.running_case V20 (tier1)
    sim = _base(tmp_path, SPEC75)
    c1 = sim.t + 5
    a1 = sim.runner(REM, handback='remaining FAIL', results=_row('C09', 'tier1'))  # a sweep that stopped before tier2
    for k, c in enumerate(['C01', 'C02', 'C03', 'C04']):
        _rec(sim, c, c1 + 8 + 8 * k)
    for k, c in enumerate(['C05', 'C06', 'C07', 'C08']):
        _rec(sim, c, c1 + 40 + 8 * k)
    _rec(sim, 'C09', c1 + 70, outcome='FAIL')
    a2 = sim.runner(f'{T} --stale --target C09 --detach; {WAIT}', handback='exit 0')
    a3 = sim.runner(f'{REM} --detach; {WAIT}', running=True)
    sim.marker('C10')  # the running tier1 case (V20's role)
    snap, nodes, _ed = _flow(sim, tmp_path / 'a')
    assert (nodes['full']['state'], nodes['full']['current']) == ('running', True)
    assert (nodes['tier2']['runs'], nodes['tier2']['state'], nodes['tier2']['current']) == (0, 'idle', False)
    assert nodes['tier2']['cases'] == {'pass': 0, 'total': 8}  # the (p/n) box still counts the tier
    assert (nodes['smoke']['runs'], nodes['full']['runs'], nodes['full']['fails']) == (1, 2, 1)
    assert snap['flow']['position'] == ['full']
    items = {i['aid']: i for i in snap['flow']['runner_work']['items']}
    assert items[a3]['nodes'] == ['full'] and items[a1]['nodes'] == ['smoke', 'full']
    assert snap['validation']['running_case'] == 'C10'


def test_sweep_tiers_in_order(tmp_path):  # LOW-1 follow-up: a lit tier never starts at or before a lower lit tier
    # the FAIL row's tier2 record ends after another agent's run call closed the window, so tier2 is lit by the FAIL row
    # alone (its act time was the call time, before Tier 1's C02 start: Tier 1 showed as the position, Tier 2 by entry)
    sim = _base(tmp_path, FAIL3)
    t0 = sim.t
    c0 = t0 + 5
    sim.runner(REM, handback='remaining FAIL', results=_row('C03', 'tier2'), dur=100)
    _rec(sim, 'C02', c0 + 20)
    sim.t = c0 + 25
    sim.main_bash(f'{T} C01')  # MAIN's single-case run call at c0 + 25 ends the sweep's window
    _rec(sim, 'C01', c0 + 35)
    _rec(sim, 'C03', c0 + 60, outcome='FAIL')
    sim.t = t0 + 130
    snap, nodes, ed = _flow(sim, tmp_path / 'a')
    assert [p for p in snap['flow']['position'] if p in NODES] == ['tier2']
    assert (nodes['full']['state'], nodes['tier2']['state']) == ('done', 'failed')
    assert ed[('full', 'tier2')]['count'] == 1
    assert ed.get(('main_agent', 'tier2'), {}).get('count', 0) == 0


def test_other_task_run_call_does_not_cut_window(tmp_path):  # LOW-5 (review 4d5056553)
    # a `validation_status.py run` call for ANOTHER task between the sweep call and the tier1 record starts no case of this
    # task, so it must not close the sweep's window: Tier 1 stays lit
    sim = _base(tmp_path)
    aid = sim.runner(REM, handback='exit 0')
    sim.main_bash('python .laiath/scripts/validation_status.py run .laiath/tasks/other-task C09')
    _rec(sim, 'C02', sim.t + 20)
    snap, nodes, _ed = _flow(sim, tmp_path / 'a')
    assert tuple((nodes[k]['runs'], nodes[k]['state']) for k in NODES) == (I, D, I)
    assert [p for p in snap['flow']['position'] if p in NODES] == ['full']
    item = next(i for i in snap['flow']['runner_work']['items'] if i['aid'] == aid)
    assert [n for n in item['nodes'] if n in NODES] == ['full']


def test_main_detached_sweep_fail_routing(tmp_path):  # RT-28 (review 4d5056553)
    """Decision locked: a MAIN spanning sweep has no FAIL-row route (`fail_route()` is None for MAIN, the sweep-table rows are
    read only for runner calls). Its act fails only on the call's own error (`Exit code` + `<case> FAIL exit=<n>` line) and
    then the failed flag sits on the newest started tier (here Tier 1, the tier of the started FAIL record C02); a sweep
    row or a FAIL run record in an answered, error-free call does not fail the act (Tier 1 done)."""
    row = _row('C02', 'tier1')
    sim = _base(tmp_path, name='err')
    c0 = sim.t
    sim.main_bash(f'{REM} --detach', err=True, text=f'Exit code 7\n{row}\nC02 FAIL exit=7 /work/p/C02.log')
    _rec(sim, 'C02', c0 + 20, outcome='FAIL')
    snap, nodes, _ed = _flow(sim, tmp_path / 'a')
    assert tuple(nodes[k]['state'] for k in NODES) == ('idle', 'failed', 'idle')
    assert (nodes['full']['runs'], nodes['full']['fails']) == (1, 1)
    assert [p for p in snap['flow']['position'] if p in NODES] == ['full']
    sim = _base(tmp_path, name='rowonly')
    c0 = sim.t
    sim.main_bash(f'{REM} --detach', text=row)
    _rec(sim, 'C02', c0 + 20, outcome='FAIL')
    snap, nodes, _ed = _flow(sim, tmp_path / 'b')
    assert tuple(nodes[k]['state'] for k in NODES) == ('idle', 'done', 'idle')
    assert (nodes['full']['runs'], nodes['full']['fails']) == (1, 0)
    assert [p for p in snap['flow']['position'] if p in NODES] == ['full']


def test_legacy_full_tier_case_lights_tier1(tmp_path):  # LOW-3 (review 4d5056553)
    # a legacy testset case `tier: full` (not heavy) maps to tier1: its start in a `--remaining` sweep lights node `full`
    sim = _base(tmp_path, [('full', 'PASS')], name='legacy')
    c0 = sim.t + 5
    aid = sim.runner(REM, handback='exit 0')
    _rec(sim, 'C01', c0 + 20)
    snap, nodes, _ed = _flow(sim, tmp_path / 'a')
    assert tuple((nodes[k]['runs'], nodes[k]['state']) for k in NODES) == (I, D, I)
    assert [p for p in snap['flow']['position'] if p in NODES] == ['full']
    item = next(i for i in snap['flow']['runner_work']['items'] if i['aid'] == aid)
    assert [n for n in item['nodes'] if n in NODES] == ['full']


def test_tier2_running_tier1_done(tmp_path):  # D24
    sim = _base(tmp_path)
    c0 = sim.t + 5
    sim.runner(f'{REM} --detach; {WAIT}', running=True)
    _rec(sim, 'C02', c0 + 20)
    sim.marker('C03')
    snap, nodes, _ed = _flow(sim, tmp_path / 'a')
    assert (nodes['tier2']['state'], nodes['tier2']['current']) == ('running', True)
    assert (nodes['full']['state'], nodes['full']['current']) == ('done', False)
    assert nodes['smoke']['runs'] == 0
    assert snap['flow']['position'] == ['tier2']


SINGLE = {  # command -> (runs of smoke, full, tier2, runs of dbg_rerun_stale)
    'stale': (f'{T} --stale --target C02', (0, 0, 0, 1)),
    'tier1': (f'{T} --tier tier1', (0, 1, 0, 0)),
    'tier2': (f'{T} --tier tier2', (0, 0, 1, 0)),
    'tier0': (f'{T} --tier tier0', (1, 0, 0, 0)),
    'smoke': (f'{T} --tier smoke', (1, 0, 0, 0)),
}


@pytest.mark.parametrize('name', list(SINGLE))
def test_stale_and_single_tier_sweeps_unchanged(tmp_path, name):  # D21, D22
    cmd, want = SINGLE[name]
    sim = _base(tmp_path)
    c0 = sim.t + 5
    sim.runner(cmd, handback='exit 0')
    for k, c in enumerate(['C01', 'C02', 'C03']):  # started cases of every tier: a non-spanning sweep still lights its own node only
        _rec(sim, c, c0 + 20 + 20 * k)
    _snap, nodes, _ed = _flow(sim, tmp_path / 'a')
    assert tuple(nodes[k]['runs'] for k in (*NODES, 'dbg_rerun_stale')) == want


def test_prior_pr_guards(tmp_path):  # D25, D26
    # legacy (#1711): a testset `smoke` / `full` case and `--tier full`; node ids and committed_tiers unchanged
    flow = {n['id']: n for n in tsp.FLOW['nodes']}
    assert [flow[k]['committed_tiers'] for k in NODES] == [['tier0'], ['tier1'], ['tier2']]
    sim = _base(tmp_path, [('smoke', 'PASS'), ('full', 'PASS')], name='legacy')
    c0 = sim.t + 5
    sim.runner(f'{T} --tier full', handback='exit 0')
    _rec(sim, 'C01', c0 + 20)
    _snap, nodes, _ed = _flow(sim, tmp_path / 'a')
    assert tuple(nodes[k]['runs'] for k in NODES) == (1, 0, 0)
    # one-fail (#1712): one FAIL row = one failed act on the failing tier's node; the tier1 PASS stays done
    sim = _base(tmp_path, FAIL3, name='onefail')
    c0 = sim.t + 5
    sim.runner(REM, handback='remaining FAIL', results=_row('C03', 'tier2'))
    _rec(sim, 'C02', c0 + 20)
    _rec(sim, 'C03', c0 + 40, outcome='FAIL')
    _snap, nodes, _ed = _flow(sim, tmp_path / 'b')
    assert (nodes['tier2']['runs'], nodes['tier2']['fails'], nodes['tier2']['state']) == (1, 1, 'failed')
    assert (nodes['full']['runs'], nodes['full']['fails'], nodes['full']['state']) == (1, 0, 'done')
    assert nodes['smoke']['runs'] == 0
    # cases (#1712): the tier nodes carry their (pass, total)
    sim = _base(tmp_path, [('smoke', 'PASS'), ('tier1', None), ('tier2', 'PASS')], name='cases')
    _snap, nodes, _ed = _flow(sim, tmp_path / 'c')
    assert [nodes[k]['cases'] for k in NODES] == [{'pass': 1, 'total': 1}, {'pass': 0, 'total': 1}, {'pass': 1, 'total': 1}]


@pytest.mark.heavy  # collect.validation_rows may spawn git
@pytest.mark.parametrize('case,node', [('C01', 'smoke'), ('C02', 'full'), ('C03', 'tier2')])
def test_running_case_matches_validation(tmp_path, case, node):  # DA-11
    sim = _base(tmp_path)
    sim.runner(f'{REM} --detach; {WAIT}', running=True)
    sim.marker(case)
    sim.flush()
    ctx = collect.load_ctx(server.parse_args(['--once', '--out', str(sim.root / 'out'), *sim.args()]))
    nodes = {n['id']: n for n in collect.flow_section(ctx)['nodes']}
    assert [k for k in NODES if nodes[k]['state'] == 'running'] == [node]
    assert collect.validation_rows(ctx)['running_case'] == case


def test_reference_states_started_rule():  # D27
    mods = sorted((HERE.parent / 'modules').glob('*.md'))
    text = '\n\n'.join(p.read_text(encoding='utf-8') for p in [HERE.parent / 'reference.md', *mods])
    assert 'whose cases started' in text
    assert 'when the test set has a Tier 2 case' not in text
