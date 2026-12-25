# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Monitor: a Bash call that never executed (permission / hook denial, user rejection, tool error, or a JSONL line
flagged as a denial) is no failed run. The detector that picks the judged call skips it (plan.md C-FLAG, C-RAN, C-ROW,
C-PICK), so a denied-then-relaunched runner never turns a node red; a call that ran and failed still does.

Fixtures are synthetic harness_sim workspaces (no process is spawned). `python <this file> --print-modules` prints the
imported flow_state / hra_lib paths (evidence that the worktree copies are under test).
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HM))
import collect  # noqa: E402
import flow_state  # noqa: E402
import hra_lib  # noqa: E402  (collect puts harness-run-analysis/scripts on sys.path)
import harness_sim as hs  # noqa: E402
import server  # noqa: E402

FLOW = json.loads((HM / 'flow.json').read_text(encoding='utf-8'))
TASKRUN = hs.TASKRUN
STD = [('smoke', 'PASS'), ('tier1', 'PASS'), ('tier2', 'PASS')]  # C01 tier0, C02 tier1, C03 tier2
PASS_TXT = 'C01 PASS exit=0 /work/p/C01.log'


def _perm(cmd):
    return f'Permission to use Bash with command {cmd} has been denied.'


def _base(tmp_path, name='w'):
    sim = hs.Sim(tmp_path / name, elapsed=6000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    for i, (tier, outcome) in enumerate(STD, 1):
        sim.case(i, tier=tier, outcome=outcome, state='fresh')
    return sim


def _debug(sim, tools=(('Bash', dict(command='cargo test')),), results='ok', gap=None):
    return sim.agent('debug', 'debug C01 failure\nObserved: wrong output on C01', list(tools), handback=hs.FIXED('C01'),
                     results=results, gap=gap)


def _compute(sim, tmp_path):
    """(ctx, {node id: node}, {node id: acts}) of flow_state.compute over the flushed sim workspace."""
    sim.flush()
    args = server.parse_args(['--out', str(tmp_path / 'out'), '--once', *sim.args()])
    ctx = collect.load_ctx(args)
    res = flow_state.compute(ctx, FLOW)
    return ctx, {n['id']: n for n in res['flow']['nodes']}, ctx.cache['flow_acts']


def _runner_agent(ctx):
    runners = [a for a in ctx.run.agents.values() if a.type == 'runner']
    assert len(runners) == 1
    return runners[0]


def _relaunch(sim, cmd, results, gap=10):
    """A runner that launches `cmd`, then launches it again; call k is `gap` seconds after call k-1."""
    return sim.agent('runner', 'run validation', [('Bash', dict(command=cmd))] * len(results), results=results,
                     handback='exit 0', gap=gap)


# ---- C-RAN / C-ROW: the row shape ------------------------------------------------------------------------------------
HOOK_TXT = '[IMPLEMENT RUN DENIED] implement may not run tests (implement-tests-gate)'
NEVER_RAN_ROWS = {  # id -> (is_error, text, tid in agent.not_run, expected ran)
    'permission': (True, _perm('python x.py'), False, False),
    'hook': (True, 'PreToolUse:Bash hook error: protected-path-gate: append-only jsonl x.jsonl', False, False),
    'user-reject': (True, "The user doesn't want to proceed with this tool use. The tool use was rejected "
                          '(eg. if it was a file edit, the new_string was NOT written to the file).', False, False),
    'tool-error': (True, '<tool_use_error>Error: No such tool available: Bash. Bash is not enabled.</tool_use_error>',
                   False, False),
    'prefixless-hook-flagged': (True, HOOK_TXT, True, False),
    'exit-code': (True, 'Exit code 1\nC01 FAIL exit=1 /work/p/C01.log', False, True),
    'exit-code-mentions-gate': (True, 'Exit code 1\nmy-test: headless-main-gate denies cargo (expected text)', False, True),
    'prefixless-hook-unflagged': (True, HOOK_TXT, False, True),  # unknown text without the flag: fail-safe, counts as ran
    'ok': (False, PASS_TXT, False, True),
}


@pytest.mark.parametrize('name', list(NEVER_RAN_ROWS))
def test_never_ran_forms(name):
    is_error, text, flagged, ran = NEVER_RAN_ROWS[name]
    cmd = 'python .laiath/scripts/validation_status.py run t --tier smoke'
    agent = SimpleNamespace(seq=[(1.0, 'Bash', {'command': cmd}, 'm1')], tu={'tid1': ('Bash', {'command': cmd})},
                            results={'tid1': (is_error, text)}, not_run={'tid1'} if flagged else set())
    rows = flow_state._bash_calls(agent)
    assert len(rows) == 1 and len(rows[0]) == 6
    t, command, err, pending, sweep_fail, got_ran = rows[0]
    assert (t, command, pending) == (1.0, cmd, False)
    assert got_ran is ran, name
    assert err is is_error  # field 2 stays the result's own is_error flag (main_bash and the runner pane read it)
    assert flow_state._write_calls(SimpleNamespace(seq=[(1.0, 'Edit', {'file_path': 'a.rs'}, 'm')]))[0][5] is True


def test_never_ran_row_has_no_sweep_fail():
    row = 'V10 tier0 gpu FAIL 363 /work/p/V10.log'
    cmd = 'run x'
    def rows(is_error, text):
        agent = SimpleNamespace(seq=[(1.0, 'Bash', {'command': cmd}, 'm1')], tu={'t': ('Bash', {})},
                                results={'t': (is_error, text)}, not_run=set())
        return flow_state._bash_calls(agent)[0]
    denied = 'Permission to use Bash with command echo\n' + row + '\nhas been denied.'  # a denial text echoes the command
    assert rows(True, denied)[4] == '' and rows(True, denied)[5] is False
    assert rows(True, 'Exit code 1\n' + row)[4] == ('V10', 'tier0')
    assert rows(False, row)[4] == ('V10', 'tier0')


# ---- C-FLAG: the hra_lib fold ----------------------------------------------------------------------------------------
def test_hra_fold_not_run_flag(tmp_path):
    mf = hs.mf
    ids = ['t1', 't2', 't3', 't4', 't5']
    recs = [mf._user(1000.0, 'go'), mf._asst(1001.0, 'm1', [mf._tu(i, 'Bash', command=f'echo {i}') for i in ids])]
    extra = {  # tool_use_id -> (is_error, text, extra top-level fields of the JSONL line)
        't1': (True, 'denied by rule', {'toolDenialKind': 'permission-rule'}),
        't2': (True, 'hook says no', {'permissionDecision': {'decision': 'reject'}}),
        't3': (True, 'Exit code 1\nfailed', {}),
        't4': (True, 'odd', {'permissionDecision': 'reject'}),  # a non-dict permissionDecision is ignored
        't5': (False, 'fine', {'toolDenialKind': 'permission-rule'}),  # a result that is no error is never flagged
    }
    for k, i in enumerate(ids):
        err, text, fields = extra[i]
        rec = mf._result(1002.0 + k, i, text, err=err)
        rec.update(fields)
        recs.append(rec)
    path = tmp_path / 'agent-aflag.jsonl'
    path.write_text(mf._jl(recs), encoding='utf-8')
    ag = hra_lib._load_agent('aflag', path, {'agentType': 'runner', 'description': 'flag'})
    assert ag.not_run == {'t1', 't2'}
    assert set(ag.results) == set(ids) and all(len(v) == 2 for v in ag.results.values())
    rows = flow_state._bash_calls(ag)
    assert [r[5] for r in rows] == [False, False, True, True, True]  # t1 / t2 by flag; t4 'odd' is no known text


# ---- C-PICK: the judged call is the first matching call that ran ----------------------------------------------------
RELAUNCH = {
    'smoke': dict(cmd=f'{TASKRUN} --tier smoke', node='smoke'),
    'dbg_rerun_stale': dict(cmd=f'{TASKRUN} --stale --target C01', node='dbg_rerun_stale', fixverify=True),
    # plan K5/K6: the executed relaunch (the only call that is a run) started a tier1 (C02) and a tier2 (C03) case
    'full': dict(cmd=f'{TASKRUN} --remaining', node='full', tier2=True, started=[('C02', 100), ('C03', 50)]),
    'dbg_fix_verify': dict(cmd=f'{TASKRUN} C01', node='dbg_fix_verify', debug=True),
}


@pytest.mark.parametrize('name', list(RELAUNCH))
def test_denied_then_relaunch_not_red(tmp_path, name):
    p = RELAUNCH[name]
    sim = _base(tmp_path)
    if p.get('debug') or p.get('fixverify'):
        _debug(sim)
    if p.get('fixverify'):
        sim.main_bash(f'{TASKRUN} C01')
    _relaunch(sim, p['cmd'], [('err', _perm(p['cmd'])), PASS_TXT])
    for case, ago in p.get('started', ()):  # run records in the relaunched sweep's window (testset ids: tier from the testset)
        sim.run_at(case, 'PASS', ago)
    _ctx, nodes, acts = _compute(sim, tmp_path)
    mine = acts[p['node']]
    assert len(mine) == 1 and mine[0]['failed'] is False, name
    assert nodes[p['node']]['state'] != 'failed' and nodes[p['node']]['fails'] == 0, name
    if p.get('tier2'):  # the spanning sweep's Tier 2 act exists only while the sweep act is not failed
        assert len(acts['tier2']) == 1 and acts['tier2'][0]['failed'] is False
        assert nodes['tier2']['state'] != 'failed' and nodes['tier2']['fails'] == 0


RAN_FAILED = {
    'exit-code': [('err', _perm('x')), ('err', 'Exit code 1\nC01 FAIL exit=1 /work/p/C01.log')],
    'fail-line': [('err', _perm('x')), 'C01 FAIL exit=1 /work/p/C01.log'],
    'sweep-row': [('err', _perm('x')), 'C01 smoke gpu FAIL 9 /work/p/C01.log\ngate_ready=false'],
}


@pytest.mark.parametrize('name', list(RAN_FAILED))
def test_ran_and_failed_still_red(tmp_path, name):
    sim = _base(tmp_path)
    _relaunch(sim, f'{TASKRUN} --tier smoke', RAN_FAILED[name])
    _ctx, nodes, acts = _compute(sim, tmp_path)
    assert len(acts['smoke']) == 1 and acts['smoke'][0]['failed'] is True, name
    assert nodes['smoke']['state'] == 'failed' and nodes['smoke']['fails'] == 1


def test_unknown_error_text_still_fails(tmp_path):
    sim = _base(tmp_path)
    _relaunch(sim, f'{TASKRUN} --tier smoke', [('err', 'boom')])
    _ctx, nodes, acts = _compute(sim, tmp_path)
    assert len(acts['smoke']) == 1 and acts['smoke'][0]['failed'] is True
    assert nodes['smoke']['state'] == 'failed'


def test_only_denied_no_failed_act(tmp_path):
    cmd = f'{TASKRUN} --tier smoke'
    sim = _base(tmp_path)
    _relaunch(sim, cmd, [('err', _perm(cmd))])
    _ctx, nodes, acts = _compute(sim, tmp_path)
    assert acts['smoke'] == []  # A1: a runner whose only matching call never ran gets no act from that detector
    assert not any(x['failed'] for x in acts['smoke'])
    assert nodes['smoke']['state'] != 'failed' and nodes['smoke']['fails'] == 0


def test_chained_stage_judged_on_ran_call(tmp_path):
    stale = f'{TASKRUN} --stale --target C01'
    sim = _base(tmp_path)
    _debug(sim)
    sim.agent('runner', 'fix-verify then regression sweep',
              [('Bash', dict(command=f'{TASKRUN} C01')), ('Bash', dict(command=stale)), ('Bash', dict(command=stale))],
              results=['C01 PASS exit=0', ('err', _perm(stale)), PASS_TXT], handback='exit 0', gap=10)
    ctx, nodes, acts = _compute(sim, tmp_path)
    rows = flow_state._bash_calls(_runner_agent(ctx))
    assert len(rows) == 3 and rows[1][2] is True and rows[1][5] is False and rows[2][5] is True
    assert len(acts['dbg_fix_verify']) == 1 and len(acts['dbg_rerun_stale']) == 1
    act = acts['dbg_rerun_stale'][0]
    assert act['t'] == rows[2][0] and act['t'] != rows[1][0]  # timed at the relaunched call
    assert act['failed'] is False and nodes['dbg_rerun_stale']['state'] != 'failed'


def test_debug_chain_judged_on_ran_call(tmp_path):
    proof = f'{TASKRUN} C01'
    sim = _base(tmp_path)
    _debug(sim, tools=[('Edit', dict(file_path='c.rs')), ('Bash', dict(command=proof)), ('Bash', dict(command=proof))],
           results=['ok', ('err', _perm(proof)), PASS_TXT], gap=10)
    ctx, nodes, acts = _compute(sim, tmp_path)
    debug = next(a for a in ctx.run.agents.values() if a.type == 'debug')
    rows = flow_state._bash_calls(debug)
    assert len(rows) == 2 and rows[0][5] is False and rows[1][5] is True
    assert len(acts['dbg_fix_verify']) == 1
    act = acts['dbg_fix_verify'][0]
    assert act['t'] == rows[1][0] and act['t'] != rows[0][0]
    assert act['failed'] is False and nodes['dbg_fix_verify']['state'] != 'failed'


def test_main_denied_no_act(tmp_path):
    cmd = f'{TASKRUN} --tier smoke'
    sim = _base(tmp_path, 'w1')
    sim.main_bash(cmd, err=True, text=_perm(cmd))
    _ctx, nodes, acts = _compute(sim, tmp_path / 'a')
    assert acts['smoke'] == [] and nodes['smoke']['fails'] == 0
    sim2 = _base(tmp_path, 'w2')  # an executed failing MAIN call still makes a failed act
    sim2.main_bash(cmd, err=True, text='Exit code 1\nC01 FAIL exit=1 /work/p/C01.log')
    _ctx2, nodes2, acts2 = _compute(sim2, tmp_path / 'b')
    assert len(acts2['smoke']) == 1 and acts2['smoke'][0]['failed'] is True
    assert nodes2['smoke']['state'] == 'failed'


def test_runner_pane_keeps_denied_call(tmp_path, monkeypatch):
    cmd = f'{TASKRUN} --tier smoke'
    captured = []
    orig = flow_state.runner_work.derive

    def spy(runners, reports, **kw):
        captured.extend(runners)
        return orig(runners, reports, **kw)
    monkeypatch.setattr(flow_state.runner_work, 'derive', spy)
    sim = _base(tmp_path)
    _relaunch(sim, cmd, [('err', _perm(cmd)), PASS_TXT])
    ctx, _nodes, _acts = _compute(sim, tmp_path)
    assert len(captured) == 1
    cmds = captured[0]['cmds']
    assert len(cmds) == len(flow_state._bash_calls(_runner_agent(ctx))) == 2  # no row dropped
    assert cmds[0][1] is True and cmds[1][1] is False  # the denied call is listed with err True


if __name__ == '__main__':
    if sys.argv[1:] == ['--print-modules']:
        print('MODULE flow_state', flow_state.__file__)
        print('MODULE hra_lib', hra_lib.__file__)
        sys.exit(0)
    print('usage: test_harness_monitor_deniedcall.py --print-modules (run the tests with pytest)')
    sys.exit(2)
