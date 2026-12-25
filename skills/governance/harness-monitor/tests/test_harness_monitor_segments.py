# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""K6 (V09): per-SUBTASK segments of a resumed agent, the other-task filter and the committed-PASS tier node.
Fixtures are harness_sim transcripts; a resumed agent is made by appending records after Sim.agent."""
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import flow_state  # noqa: E402
import harness_sim as hs  # noqa: E402
import server  # noqa: E402

mf = hs.mf
RUN = hs.TASKRUN
SMOKE_CMD = f'{RUN} --tier smoke'
FLOW = json.loads((HERE.parent / 'scripts' / 'flow.json').read_text(encoding='utf-8'))


def _append(sim, aid, recs):
    f = sim.sub / f'agent-{aid}.jsonl'
    with open(f, 'a', encoding='utf-8', newline='') as fh:
        fh.write(mf._jl(recs))
    os.utime(f, (sim.now - 60, sim.now - 60))  # a finished agent
    return f


def _turn(aid, tag, at, text, calls=(), say=None, handback=None):
    """Records of one resumed turn: the user record `text` at `at`, then an assistant record with the `say` text and
    the tool `calls` [(name, input)] at at+5 (answered at at+6+k), then a SubagentHandback at at+30."""
    recs = [mf._user(at, text, f'p-{aid}-{tag}')]
    blocks = ([{'type': 'text', 'text': say}] if say else []) + [
        mf._tu(f'{aid}_{tag}{k}', n, **i) for k, (n, i) in enumerate(calls)]
    if blocks:
        recs.append(mf._asst(at + 5, f'm_{aid}_{tag}', blocks))
        recs += [mf._result(at + 6 + k, f'{aid}_{tag}{k}', mf.tool_result_text(n, i)) for k, (n, i) in enumerate(calls)]
    if handback is not None:
        recs.append(mf._asst(at + 30, f'm_{aid}_{tag}h', [mf._tu(f'{aid}_{tag}hb', 'SubagentHandback', message=handback)]))
    return recs


def _ctx(sim, tmp_path, edit=None):
    sim.flush()
    if edit:
        edit(sim)
    return collect.load_ctx(server.parse_args(['--out', str(tmp_path / 'out'), '--once', *sim.args()]))


def _acts(ctx, aid):
    return sorted((x for al in ctx.cache['flow_acts'].values() for x in al if x['aid'] == aid), key=lambda x: x['t'])


def _node(res, nid):
    return next(n for n in res['flow']['nodes'] if n['id'] == nid)


def test_segments_split_at_subtask(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    base = int(sim.t)
    aid = sim.agent('runner', 'SUBTASK: t1\nfirst item', [('Bash', dict(command='echo one'))], handback=None)
    straddle = mf._tu(f'{aid}_str', 'Bash', command='echo straddle')
    turn = _turn(aid, 'b', base + 120, 'SUBTASK: t2\nsecond item', calls=[('Bash', dict(command='echo two'))],
                 say='text two', handback='report two')
    path = _append(sim, aid, [
        mf._asst(base + 20, f'm_{aid}_a', [{'type': 'text', 'text': 'text one'}]),
        mf._asst(base + 40, f'm_{aid}_ah', [mf._tu(f'{aid}_ahb', 'SubagentHandback', message='report one')]),
        mf._asst(base + 119, f'm_{aid}_s', [straddle]),  # started before the second SUBTASK point, answered after it
        turn[0], mf._result(base + 122, f'{aid}_str', 'ok'), *turn[1:]])
    ctx = _ctx(sim, tmp_path)
    ag = ctx.run.agents[aid]
    pts = collect.subtask_points(path)
    assert len(pts) == 2 and 'SUBTASK: t1' in pts[0][1] and 'SUBTASK: t2' in pts[1][1] and pts[0][0] < pts[1][0]
    s0, s1 = collect.agent_segments(ctx, aid, ag)
    assert (s0.t0, s0.w_end, s1.t0, s1.w_end) == (ag.t0, pts[1][0], pts[1][0], None) and s0.t0 == pts[0][0]
    assert (s0.closed, s1.closed, s0.idx, s1.idx) == (True, False, 0, 1)
    assert s0.prompt.startswith('SUBTASK: t1') and s1.prompt.startswith('SUBTASK: t2')
    cmds = lambda s: [i['command'] for _t, n, i, _m in s.seq if n == 'Bash']  # noqa: E731
    assert cmds(s0) == ['echo one', 'echo straddle'] and cmds(s1) == ['echo two']  # the straddling call stays in segment 1
    assert f'{aid}_str' in s0.tu and f'{aid}_str' in s0.results and f'{aid}_str' not in s1.tu
    assert (collect.handback(s0), collect.handback(s1)) == ('report one', 'report two')
    assert s0.t1 < s1.t0 and s1.t1 == ag.t1 and s0.aid == aid and s0.type == 'runner'
    assert collect.last_text_between(path, s0.t0, s0.w_end) == 'text one'
    assert collect.last_text_between(path, s1.t0, s1.w_end) == 'text two'
    assert flow_state.act_report(dict(hb=None, path=path, agent=s0)) == 'text one'
    assert flow_state.act_report(dict(hb=None, path=path, agent=s1)) == 'text two'
    # a closed segment is never running, even with a fresh transcript and no hand-back of its own
    now = time.time()
    os.utime(path, (now - 1, now - 1))
    assert collect.agent_running(collect.Segment(ag, 0, 'p', ag.t0, None, [], {}, {}, False), path, now) is True
    assert collect.agent_running(collect.Segment(ag, 0, 'p', ag.t0, None, [], {}, {}, True), path, now) is False


def test_single_segment_unchanged(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    calls = [('Bash', dict(command=SMOKE_CMD))]
    a_none = sim.agent('runner', 'run validation smoke', calls, handback='r0')
    a_one = sim.agent('runner', 'SUBTASK: t1\nrun validation smoke', calls, handback='r1')
    a_late = sim.agent('runner', 'plain first prompt', calls, handback='r2')
    _append(sim, a_late, _turn(a_late, 'l', int(sim.t) + 20, 'SUBTASK: t2\nlater item'))  # one point only (the later one)
    ctx = _ctx(sim, tmp_path)
    for aid in (a_none, a_one, a_late):
        segs = collect.agent_segments(ctx, aid, ctx.run.agents[aid])
        assert len(segs) == 1 and segs[0] is ctx.run.agents[aid]
    flow_state.compute(ctx, FLOW)
    for aid in (a_none, a_one, a_late):
        acts = _acts(ctx, aid)
        assert acts and all(x['agent'] is ctx.run.agents[aid] for x in acts)


def test_resumed_later_pass_clears_earlier_failure(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    base = int(sim.t)
    aid = sim.agent('check', 'SUBTASK: t1\nCHECK-MODE: review abc123', [mf.record_call('review', 'escalate')],
                    handback='FINDING F1 a.rs:1 contract-wrong\nno clear')
    _append(sim, aid, _turn(aid, 'b', base + 200, 'SUBTASK: t2\nCHECK-MODE: review abc456',
                            calls=[mf.record_call('review', 'clear', sha='abc456')], handback='GATE-REVIEW-CLEAR abc456'))
    ctx = _ctx(sim, tmp_path)
    ag = ctx.run.agents[aid]
    s0, s1 = collect.agent_segments(ctx, aid, ag)
    assert flow_state._recorded_verdict(s0) == 'escalate' and flow_state._recorded_verdict(s1) == 'clear'
    res = flow_state.compute(ctx, FLOW)
    a, b = _acts(ctx, aid)
    assert (a['failed'], b['failed']) == (True, False) and not a['noverdict'] and not b['noverdict']
    assert 'FINDING F1' in a['hb'] and 'GATE-REVIEW-CLEAR' not in a['hb']
    assert 'GATE-REVIEW-CLEAR abc456' == b['hb'] and 'FINDING' not in b['hb']
    assert flow_state.act_report(a) != flow_state.act_report(b)
    assert a['t'] < b['t'] and a['t_end'] < b['t'] and (a['agent'].idx, b['agent'].idx) == (0, 1)
    node = _node(res, 'code_review')
    assert (node['runs'], node['fails'], node['state']) == (2, 1, 'done')  # the later pass clears the earlier failure


def test_two_tasks_interleaved(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    other = 'other-task'
    (sim.td.parent / other).mkdir(parents=True)
    calls = [('Bash', dict(command=SMOKE_CMD))]
    p_x = f'SUBTASK: t1\nRun smoke for .laiath/tasks/{hs.TASK}'
    p_back = '=== .laiath' + chr(92) + 'tasks' + chr(92) + f'{hs.TASK}/prd.md ===\nSUBTASK: t2\nrun smoke'
    p_y = f'SUBTASK: t3\nRun smoke for C:/work/repo/.laiath/tasks/{other}/validation-testset.yaml'
    p_none = 'SUBTASK: t4\nRun smoke'
    a_x = sim.agent('runner', p_x, calls, handback='rx')
    a_back = sim.agent('runner', p_back, calls, handback='rb')
    a_y = sim.agent('runner', p_y, calls, handback='ry')
    a_none = sim.agent('runner', p_none, calls, handback='rn')
    a_multi = sim.agent('runner', f'SUBTASK: t5\nwork in .laiath/tasks/{other}', calls, handback='rm0')
    p_late = f'SUBTASK: t6\nwork in .laiath/tasks/{hs.TASK}'
    _append(sim, a_multi, _turn(a_multi, 'l', int(sim.t) + 20, p_late, calls=calls, handback='rm1'))
    ctx = _ctx(sim, tmp_path)
    flow_state.compute(ctx, FLOW)
    assert all(_acts(ctx, a) for a in (a_x, a_back, a_none, a_multi))
    assert _acts(ctx, a_y) == []  # cites only another task: not counted on this task
    assert {x['prompt'] for x in _acts(ctx, a_multi)} == {p_late}  # the segment of the other task is dropped
    # the cite rule: either separator, any prefix; no cite = no decision
    assert not collect.foreign_task_only(p_back, hs.TASK) and collect.foreign_task_only(p_back, other)
    assert collect.foreign_task_only(p_y, hs.TASK) and not collect.foreign_task_only(p_y, other)
    assert not collect.foreign_task_only(p_none, hs.TASK) and not collect.foreign_task_only(p_none, other)
    assert not collect.foreign_task_only('see .laiath/tasks/' + hs.TASK + ' and .laiath/tasks/' + other, hs.TASK)
    known = collect.sibling_tasks(ctx)
    assert {hs.TASK, other} <= known
    ghost = 'see .laiath/tasks/no-such-dir/x'
    assert collect.foreign_task_only(ghost, hs.TASK) and not collect.foreign_task_only(ghost, hs.TASK, known)


def _tier_states(tmp_path, cases, edit=None, name='w'):
    """smoke FAIL (its last act failed) with these testset cases [(outcome, state)] of the smoke tier."""
    sim = hs.Sim(tmp_path / name, elapsed=4000)
    for i, (outcome, state) in enumerate(cases, 1):
        sim.case(i, tier='smoke', outcome=outcome, state=state)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.runner(SMOKE_CMD, handback='smoke FAIL', results='err')
    ctx = _ctx(sim, tmp_path, edit)
    res = flow_state.compute(ctx, FLOW)
    return _node(res, 'smoke'), res


def _last_run_at(when, runs=()):
    """edit hook: stamp `last_run_at` (an ISO time) on every committed entry and append run records [(case, outcome, iso)]."""
    def edit(sim):
        p = sim.td / 'validation-status.json'
        d = json.loads(p.read_text(encoding='utf-8'))
        for e in d['taxonomy']['g']['s']:
            e['last_run_at'] = when
        p.write_text(json.dumps(d), encoding='utf-8')
        if runs:
            recs = [dict(case=c, outcome=o, commit='abc123', tier='smoke', machine='local', duration_s=10, tree='t',
                         timestamp=ts) for c, o, ts in runs]
            mf._write(sim.td / 'validation-runs.jsonl', mf._jl(recs))
    return edit


def test_committed_pass_tier_done(tmp_path):
    sim_now = time.time()  # the sim clock is `time.time()` at construction: a stamp 60 s back is after the failed act
    node, res = _tier_states(tmp_path, [('PASS', 'fresh'), ('PASS', 'fresh')],
                             edit=_last_run_at(mf._iso(sim_now - 60)))
    assert node['state'] == 'done'  # every smoke case has a committed PASS later than the failed act
    assert node['runs'] == 1 and node['fails'] == 1  # the failed act stays in `fails`
    assert res['counters']['code_review_fail'] == 0
    # twin 3: all PASS, but the committed `last_run_at` is older than the failed act (the PASS is not later)
    old, _ = _tier_states(tmp_path, [('PASS', 'fresh'), ('PASS', 'fresh')],
                          edit=_last_run_at(mf._iso(sim_now - 4000)), name='w5')
    assert old['state'] != 'done' and old['fails'] == 1
    # twin 4: all PASS and no `last_run_at` (no recency proof)
    nostamp, _ = _tier_states(tmp_path, [('PASS', 'fresh'), ('PASS', 'fresh')], name='w6')
    assert nostamp['state'] != 'done' and nostamp['fails'] == 1
    # twin 5: all PASS, last_run_at after the act, but a FAIL record of one case is newer than that stamp
    newer, _ = _tier_states(tmp_path, [('PASS', 'fresh'), ('PASS', 'fresh')], name='w7',
                            edit=_last_run_at(mf._iso(sim_now - 60), [('C01', 'FAIL', mf._iso(sim_now - 30))]))
    assert newer['state'] != 'done' and newer['fails'] == 1
    assert node['runs'] == 1 and node['fails'] == 1  # the failed act stays in `fails`
    assert res['counters']['code_review_fail'] == 0
    # twin 1: one PASS plus one case never run (an entry that never ran)
    never, _ = _tier_states(tmp_path, [('PASS', 'fresh'), (None, 'not_run')], name='w2')
    assert never['state'] != 'done' and never['fails'] == 1

    # twin 1b: one PASS plus one testset case with no status entry at all

    def drop(sim):
        p = sim.td / 'validation-status.json'
        d = json.loads(p.read_text(encoding='utf-8'))
        d['taxonomy']['g']['s'] = [e for e in d['taxonomy']['g']['s'] if e['id'] != 'C02']
        p.write_text(json.dumps(d), encoding='utf-8')
    noentry, _ = _tier_states(tmp_path, [('PASS', 'fresh'), (None, 'not_run')], edit=drop, name='w3')
    assert noentry['state'] != 'done' and noentry['fails'] == 1
    # twin 2: one PASS plus one FAIL
    bad, _ = _tier_states(tmp_path, [('PASS', 'fresh'), ('FAIL', 'fresh')], name='w4')
    assert bad['state'] != 'done' and bad['fails'] == 1


def test_display_only(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    base = int(sim.t)
    sim.case(1, tier='smoke', outcome='PASS', state='fresh')
    aid = sim.agent('check', 'SUBTASK: t1\nCHECK-MODE: review abc123', [mf.record_call('review', 'escalate')],
                    handback='FINDING F1 a.rs:1 contract-wrong')
    _append(sim, aid, _turn(aid, 'b', base + 200, 'SUBTASK: t2\nCHECK-MODE: review abc456',
                            calls=[mf.record_call('review', 'clear', sha='abc456')], handback='GATE-REVIEW-CLEAR abc456'))
    sim.runner(SMOKE_CMD, handback='smoke FAIL', results='err')
    hook = sim.root / 'laiath' / '.claude' / 'hooks' / 'gate.py'
    mf._write(hook, 'print("gate")\n', 1_700_000_000)
    mf._write(sim.root / 'laiath' / '.claude' / 'settings.json', '{}\n', 1_700_000_000)
    ctx = _ctx(sim, tmp_path)
    watched = [sim.td / 'validation-status.json', sim.td / 'task.json', hook, sim.root / 'laiath' / '.claude' / 'settings.json']
    before = hs.tree_hash(sim.root)
    mtimes = {p: p.stat().st_mtime_ns for p in watched}
    res = flow_state.compute(ctx, FLOW)
    collect.subtask_rows(ctx)
    assert _acts(ctx, aid) and res['flow']['nodes']
    assert hs.tree_hash(sim.root) == before
    assert {p: p.stat().st_mtime_ns for p in watched} == mtimes
