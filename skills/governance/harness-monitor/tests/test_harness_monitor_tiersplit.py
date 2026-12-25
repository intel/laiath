# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Monitor tier split (plan.md Rev 4, C-SPLIT 1-6, V16): the combined `full` node ("Tier 1 + 2") is Tier 1 (`full`) and
Tier 2 (`tier2`). Tier 2 lights from the sequential runner (`also`), from a spanning sweep (`span`) and from `--tier tier2`;
one FAIL row of a sweep table = one failed act on the failing tier's node (`fail_route`, routed by case id), so the debug
loop and its return land on that tier.

Fixtures are synthetic harness_sim workspaces (no process is spawned). The tests assert acts only (runs, fails, a failed
state, edge counts), never the committed join (`uncommitted` vs `done` is collect's business).
"""
import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402
import test_harness_monitor_position as tpos  # noqa: E402

FLOW = json.loads((HERE.parent / 'scripts' / 'flow.json').read_text(encoding='utf-8'))
TASKRUN = hs.TASKRUN
PIN = 'git commit-tree "$(git write-tree)" -p HEAD -m pin'
PROMOTE = f'python .laiath/scripts/validation_status.py promote .laiath/tasks/{hs.TASK} --target C03 && git commit -m fix1'
STD = [('smoke', 'PASS'), ('tier1', 'PASS'), ('tier2', 'PASS')]  # C01 tier0, C02 tier1, C03 tier2
NODES = ('smoke', 'full', 'tier2')


def _cases(sim, spec):
    for i, (tier, outcome) in enumerate(spec, 1):
        sim.case(i, tier=tier, outcome=outcome, state='fresh' if outcome else 'not_run')


def _base(tmp_path, spec=STD, name='w'):
    sim = hs.Sim(tmp_path / name, elapsed=6000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    _cases(sim, spec)
    return sim


def _flow(sim, tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    _p, snap = tpos._snap(sim, tmp_path)
    nodes, ed = tpos._parts(snap)
    return snap, nodes, ed


def _heavy(sim, cid):
    """Give the testset case `cid` est_min 20 (a legacy `tier: full` case with it is heavy = tier2); sim.case has no such kw."""
    flush = sim.flush

    def patched():
        flush()
        p = sim.td / 'validation-testset.yaml'
        p.write_text(p.read_text(encoding='utf-8').replace(f'  - id: {cid}\n', f'  - id: {cid}\n    est_min: 20\n'), encoding='utf-8')
        return sim
    sim.flush = patched


def _row(cid, word):
    return f'{cid} {word} gpu FAIL 9 /work/p/{cid}.log\ngate_ready=false'


def test_split_nodes_and_edges():
    nodes = {n['id']: n for n in FLOW['nodes']}
    assert nodes['full']['label'] == 'Tier 1' and nodes['full']['committed_tiers'] == ['tier1']
    assert nodes['full']['also'] == ['tier2']
    assert nodes['tier2']['label'] == 'Tier 2' and nodes['tier2']['committed_tiers'] == ['tier2']
    assert nodes['tier2']['group'] == 'main' and nodes['tier2']['needs_testset'] and not nodes['tier2']['optional']
    assert nodes['smoke']['committed_tiers'] == ['tier0']
    assert [nodes[k]['x'] for k in ('smoke', 'full', 'tier2', 'result_review', 'finish')] == [9, 10, 11, 12, 13]
    assert 'Tier 1 + 2' not in json.dumps(FLOW)
    # detectors: Tier 1 has the tier1 pair and the spanning pair (runner + MAIN each); Tier 2 only `--tier tier2`
    full_dets = nodes['full']['detect']
    assert sorted(d['agent'] for d in full_dets) == ['MAIN', 'MAIN', 'runner', 'runner']
    spanning = [d for d in full_dets if d.get('span')]
    assert sorted(d['agent'] for d in spanning) == ['MAIN', 'runner']
    assert all(d['span'] == ['tier2'] and d['fail_route'] == ['smoke', 'full', 'tier2'] for d in spanning)
    assert all(re.search(r'--tier tier1\\b$', d['bash_re']) for d in full_dets if not d.get('span'))
    assert sorted(d['agent'] for d in nodes['tier2']['detect']) == ['MAIN', 'runner']
    assert all(d['bash_re'].endswith('--tier tier2\\b') and not d.get('span') for d in nodes['tier2']['detect'])
    assert 'tier2' in nodes['implement']['detect'][0]['unless_later']
    edges = {(e['from'], e['to']): e for e in FLOW['edges']}
    assert ('full', 'result_review') not in edges
    for k, kind in [(('smoke', 'full'), 'next'), (('full', 'tier2'), 'next'), (('tier2', 'result_review'), 'next'),
                    (('full', 'dbg_debug'), 'fail'), (('tier2', 'dbg_debug'), 'fail'),
                    (('dbg_promote_commit', 'full'), 'return'), (('dbg_promote_commit', 'tier2'), 'return')]:
        assert edges[k]['kind'] == kind, k
    assert edges[('tier2', 'dbg_debug')]['label'] == 'FAIL'
    assert edges[('dbg_promote_commit', 'full')]['note'] == 'return to Tier 1'
    assert edges[('dbg_promote_commit', 'tier2')]['note'] == 'return to Tier 2'


def test_sequential_runner_tier1_then_tier2(tmp_path):
    # one spawn, `--tier tier1` then `--tier tier2` (runner.md): one act on Tier 1 and the chained act on Tier 2
    sim = _base(tmp_path)
    sim.agent('runner', 'run tier1 then tier2', [('Bash', dict(command=f'{TASKRUN} --tier tier1')),
                                                 ('Bash', dict(command=f'{TASKRUN} --tier tier2'))], handback='exit 0')
    snap, nodes, _ed = _flow(sim, tmp_path / 'a')
    assert (nodes['full']['runs'], nodes['full']['fails']) == (1, 0)
    assert (nodes['tier2']['runs'], nodes['tier2']['fails']) == (1, 0)
    assert nodes['tier2']['state'] not in ('idle', 'failed') and nodes['full']['state'] != 'failed'
    assert nodes['smoke']['runs'] == 0
    # a tier2 FAIL row in the tier2 call's poll fails only Tier 2
    sim2 = _base(tmp_path, name='w2')
    sim2.agent('runner', 'run tier1 then tier2', [('Bash', dict(command=f'{TASKRUN} --tier tier1')),
                                                  ('Bash', dict(command=f'{TASKRUN} --tier tier2')),
                                                  ('Bash', dict(command='sleep 5; tail p.log'))],
               results=['ok', 'ok', _row('C03', 'tier2')], handback='tier2 FAIL')
    _snap2, nodes2, _ed2 = _flow(sim2, tmp_path / 'b')
    assert (nodes2['full']['runs'], nodes2['full']['fails']) == (1, 0) and nodes2['full']['state'] != 'failed'
    assert (nodes2['tier2']['runs'], nodes2['tier2']['fails'], nodes2['tier2']['state']) == (1, 1, 'failed')


def _started(sim, spec, ids, back=5):
    """K5 evidence: a run record (`validation-runs.jsonl`) for each case of `ids`, stamped `back` s before the sim clock,
    i.e. inside the window of the act just added (its call .. the next `validation_status.py run` call). The record names
    the testset id and carries the case's testset tier explicitly (RT-32)."""
    for cid in ids:
        tier = spec[int(cid[1:]) - 1][0]
        sim.runs.append(dict(case=cid, outcome='PASS', commit='abc123', tier=tier, machine='gpu', duration_s=10,
                             tree='t', timestamp=hs.mf._iso(sim.t - back)))


SWEEPS = {  # name -> (acts, testset, expected runs on (smoke, full, tier2), cases with a run record in the last act's window)
    'remaining': ([('runner', f'{TASKRUN} --remaining')], STD, (0, 1, 1), ('C02', 'C03')),
    'all': ([('runner', f'{TASKRUN} --tier all')], STD, (0, 1, 1), ('C02', 'C03')),
    'full': ([('runner', f'{TASKRUN} --tier smoke'), ('runner', f'{TASKRUN} --tier full')], STD, (1, 1, 1), ('C02', 'C03')),
    'tier1': ([('runner', f'{TASKRUN} --tier tier1')], STD, (0, 1, 0), ()),
    'tier2': ([('runner', f'{TASKRUN} --tier tier2')], STD, (0, 0, 1), ()),
    'no_tier2_case': ([('runner', f'{TASKRUN} --remaining')], STD[:2], (0, 1, 0), ('C02',)),
    'main_remaining': ([('main', f'{TASKRUN} --remaining')], STD, (0, 1, 1), ('C02', 'C03')),
    # K5: a sweep lights only the tiers whose cases started; one tier1 record, no tier2 record -> Tier 2 idle
    'remaining_tier1_only': ([('runner', f'{TASKRUN} --remaining')], STD, (0, 1, 0), ('C02',)),
}


@pytest.mark.parametrize('name', list(SWEEPS))
def test_span_sweep_lights_both(tmp_path, name):
    acts, spec, expect, started = SWEEPS[name]
    sim = _base(tmp_path, spec)
    for who, cmd in acts:
        if who == 'runner':
            sim.runner(cmd, handback='exit 0')
        else:
            sim.main_bash(cmd)
    _started(sim, spec, started)
    snap, nodes, _ed = _flow(sim, tmp_path)
    assert tuple(nodes[k]['runs'] for k in NODES) == expect
    for k in NODES:
        assert nodes[k]['fails'] == 0 and nodes[k]['state'] != 'failed', k
    if name in ('remaining', 'all', 'full'):  # a span act shares the runner agent with its primary act: both stage rows list it
        assert snap['stages']['full']['calls'] == 1 and snap['stages']['tier2']['calls'] == 1


ROUTES = {  # name -> (testset, FAIL row, expected (runs, fails) on smoke, full, tier2, cases with a run record before the FAIL)
    # the sweep ran the tier1 case C02 (PASS record) before it failed on C03: Tier 1 act + the failed Tier 2 act
    'tier2': ([('smoke', 'PASS'), ('tier1', 'PASS'), ('tier2', 'FAIL')], _row('C03', 'tier2'), ((0, 0), (1, 0), (1, 1)), ('C02',)),
    'tier1': ([('smoke', 'PASS'), ('tier1', 'FAIL'), ('tier2', 'PASS')], _row('C02', 'tier1'), ((0, 0), (1, 1), (0, 0)), ()),
    'tier0': ([('smoke', 'FAIL'), ('tier1', 'PASS'), ('tier2', 'PASS')], _row('C01', 'tier0'), ((1, 1), (0, 0), (0, 0)), ()),
    # the row says `full`, the testset says C03 is a heavy full case (est_min 20 = tier2): routed by case id, not by the word
    # (the tier1 case C02 ran and passed first, so the sweep started a Tier 1 case as well)
    'legacy_full_heavy': ([('smoke', 'PASS'), ('tier1', 'PASS'), ('full', 'FAIL')], _row('C03', 'full'),
                          ((0, 0), (1, 0), (1, 1)), ('C02',)),
    # LOW-2: the pure legacy shape, no tier1 case at all: smoke + one heavy `full` case. The FAIL row alone routes to
    # Tier 2 (failed); Tier 1 never lights (no tier1 case exists or started)
    'legacy_only_full_heavy': ([('smoke', 'PASS'), ('full', 'FAIL')], _row('C02', 'full'), ((0, 0), (0, 0), (1, 1)), ()),
}
HEAVY = {'legacy_full_heavy': 'C03', 'legacy_only_full_heavy': 'C02'}  # the testset case given est_min 20 (= tier2)


@pytest.mark.parametrize('name', list(ROUTES))
def test_span_fail_row_routes(tmp_path, name):
    spec, row, expect, started = ROUTES[name]
    if name in HEAVY:
        pytest.importorskip('yaml')  # est_min is read by the yaml parser only
    sim = _base(tmp_path, spec)
    if name in HEAVY:
        _heavy(sim, HEAVY[name])
    sim.runner(f'{TASKRUN} --remaining', handback='remaining FAIL', results=row)
    _started(sim, spec, started)
    _snap, nodes, _ed = _flow(sim, tmp_path)
    assert tuple((nodes[k]['runs'], nodes[k]['fails']) for k in NODES) == expect
    for k, (_runs, fails) in zip(NODES, expect):  # one FAIL = one failed node: the failing tier's
        assert (nodes[k]['state'] == 'failed') == bool(fails), k


def test_remaining_fail_loop_returns_to_tier2(tmp_path):
    sim_spec = [('smoke', 'PASS'), ('tier1', 'PASS'), ('tier2', 'FAIL')]
    sim = _base(tmp_path, sim_spec)
    sim.runner(f'{TASKRUN} --remaining', handback='remaining FAIL', results=_row('C03', 'tier2'))
    _started(sim, sim_spec, ('C02',))  # the failed sweep ran the tier1 case C02 (PASS) before it failed on C03
    sim.agent('debug', 'debug C03 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C03'))
    sim.main_bash(f'{TASKRUN} C03')
    sim.main_bash(PIN)
    tpos._review(sim, 'abc100')
    sim.main_bash(f'{TASKRUN} --stale --target C03')
    sim.main_bash(PROMOTE)
    sim.runner(f'{TASKRUN} --remaining', handback='remaining done', results='ok')
    _started(sim, sim_spec, ('C03',))  # the resumed sweep re-ran only the FAIL case C03; the fresh PASS case C02 was skipped
    _snap, nodes, ed = _flow(sim, tmp_path)
    assert ed[('tier2', 'dbg_debug')]['count'] == 1
    assert ed.get(('full', 'dbg_debug'), {}).get('count', 0) == 0  # the Tier 1 act of the failed sweep did not fail
    assert ed[('dbg_promote_commit', 'tier2')]['count'] == 1
    assert ed.get(('dbg_promote_commit', 'full'), {}).get('count', 0) == 0
    assert ed.get(('dbg_promote_commit', 'smoke'), {}).get('count', 0) == 0
    # one act per sweep on each node whose case started (not per FAIL row): the failed sweep ran C02 (Tier 1) and C03
    # (Tier 2); the resumed one re-ran only C03, so Tier 1 has one act (K6 class b)
    assert (nodes['full']['runs'], nodes['tier2']['runs']) == (1, 2)
    assert nodes['tier2']['fails'] == 1 and nodes['full']['fails'] == 0
