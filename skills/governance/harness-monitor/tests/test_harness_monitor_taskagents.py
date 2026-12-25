# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""t57: one task-scoping rule (collect.task_agents) for flow / header / runner_work / problems, plus the monitor-audit
and stale-page fixes (tail keyword cite, negated runner flags, one agent per fail
source, subtask_prompt negative cache, CPU-time back-off capped below the page STALE bound)."""
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import flow_state  # noqa: E402
import harness_sim as hs  # noqa: E402
import problems  # noqa: E402
import runner_work  # noqa: E402
import server  # noqa: E402

mf = hs.mf
FLOW = json.loads((HERE.parent / 'scripts' / 'flow.json').read_text(encoding='utf-8'))
OTHER = 'other-task'


class NS:
    def __init__(self, sim):
        r = sim.root
        self.projects_dir = str(r / 'home' / '.claude' / 'projects' / hs.PROJ)
        self.task_dir = str(sim.td)
        self.home = str(r / 'home')
        self.laiath = str(r / 'laiath')
        self.path_map = None
        self.now = None
        self.dump = None
        self.artifacts = None


def _local_ctx(sim):
    sim.flush()
    shutil.copy(sim.root / 'home' / '.claude' / 'harness_resolve' / 'subtasks_123.json', sim.td / 'subtasks.json')
    return collect.load_ctx(NS(sim))


def _acts(ctx, aid):
    return [(nid, x) for nid, al in ctx.cache['flow_acts'].items() for x in al if x['aid'] == aid]


def _resume(sim, aid, at, text, handback):
    f = sim.sub / f'agent-{aid}.jsonl'
    recs = [mf._user(at, text, f'p-{aid}-r'),
            mf._asst(at + 5, f'm_{aid}_r', [mf._tu(f'{aid}_r0', 'Bash', command='echo resumed')]),
            mf._result(at + 6, f'{aid}_r0', 'ok'),
            mf._asst(at + 30, f'm_{aid}_rh', [mf._tu(f'{aid}_rhb', 'SubagentHandback', message=handback)])]
    with open(f, 'a', encoding='utf-8', newline='') as fh:
        fh.write(mf._jl(recs))
    os.utime(f, (sim.now - 60, sim.now - 60))


def _two_task_sim(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    (sim.td.parent / OTHER).mkdir(parents=True)
    own = f'.laiath/tasks/{hs.TASK}'
    smoke = f'python .laiath/scripts/validation_status.py run {own} --tier smoke'
    ids = {}
    ids['pre'] = sim.runner(smoke, prompt=f'SUBTASK: t1\nRun smoke for {own}', handback='pre')  # before the task's ledger
    cut = sim.t + 10
    sim.t += 30
    sim.subtask(1, created=cut, owner='runner')
    ids['own'] = sim.runner(smoke, prompt=f'SUBTASK: t1\nRun smoke for {own}', handback='smoke PASS')
    sim.main_bash(f'python .laiath/scripts/validation_status.py run .laiath/tasks/{OTHER} --tier smoke')
    ids['foreign'] = sim.runner(f'python .laiath/scripts/validation_status.py run .laiath/tasks/{OTHER} --tier smoke',
                                prompt=f'SUBTASK: t2\nRun smoke for .laiath/tasks/{OTHER}', handback='other PASS')
    ids['resumed'] = sim.runner('echo x', prompt=f'SUBTASK: t3\nwork in .laiath/tasks/{OTHER}', handback='r0')
    _resume(sim, ids['resumed'], int(sim.t) + 5, 'SUBTASK: t4\nplease continue with the next step', 'r1')
    sim.t += 60
    ids['dbg_own'] = sim.agent('debug', f'SUBTASK: t5\nDebug C01 in {own}', handback='Verdict: fixed')
    ids['dbg_foreign'] = sim.agent('debug', f'SUBTASK: t6\nDebug C01 in .laiath/tasks/{OTHER}', handback='Verdict: fixed')
    return sim, ids, cut


def test_two_tasks_one_rule(tmp_path):
    sim, ids, cut = _two_task_sim(tmp_path)
    ctx = _local_ctx(sim)
    assert ctx.mode == 'local'
    assert abs(collect.task_cut(ctx) - cut) < 1.0  # the ledger's first item, later than task.json createdTs
    ta = collect.task_agents(ctx)
    assert ids['own'] in ta and ids['dbg_own'] in ta
    for k in ('pre', 'foreign', 'resumed', 'dbg_foreign'):
        assert ids[k] not in ta, k  # before the cut, or citing only the other task (a resume without a cite inherits)
    flow_state.compute(ctx, FLOW)
    assert _acts(ctx, ids['own'])
    for k in ('pre', 'foreign', 'resumed', 'dbg_foreign'):
        assert _acts(ctx, ids[k]) == [], k
    main_acts = [x for al in ctx.cache['flow_acts'].values() for x in al if x['aid'] == 'MAIN']
    assert not any(OTHER in json.dumps(x.get('cmd') or x.get('prompt') or '', default=str) for x in main_acts)
    assert collect.foreign_call(ctx, f'validation_status.py run .laiath/tasks/{OTHER} --tier smoke')
    snap = collect.build_snapshot(ctx)
    rw = snap['flow']['runner_work']
    assert rw['count'] == 1 and rw['items'][0]['aid'] == ids['own']
    assert [p for p in problems._problems(ctx)] and len(problems._problems(ctx)) == 1
    h = snap['header']
    assert h['elapsed_s'] <= ctx.now - cut + 1.0  # elapsed counts from the task's first ledger item


def test_resumed_segment_inherits_cite(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    (sim.td.parent / OTHER).mkdir(parents=True)
    a = sim.runner('echo a', prompt=f'SUBTASK: t1\nwork in .laiath/tasks/{OTHER}', handback='a0')
    _resume(sim, a, int(sim.t) + 5, 'SUBTASK: t2\nnext step', 'a1')
    b = sim.runner('echo b', prompt=f'SUBTASK: t3\nwork in .laiath/tasks/{hs.TASK}', handback='b0')
    _resume(sim, b, int(sim.t) + 5, 'SUBTASK: t4\nnext step', 'b1')
    sim.flush()
    ctx = collect.load_ctx(server.parse_args(['--out', str(tmp_path / 'out'), '--once', *sim.args()]))
    assert collect.own_segments(ctx, a, ctx.run.agents[a]) == []
    assert len(collect.own_segments(ctx, b, ctx.run.agents[b])) == 2
    assert a not in collect.task_agents(ctx) and b in collect.task_agents(ctx)


def test_plan_prompt_testset_wrong_word_is_not_replan(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('debug', 'SUBTASK: t20\nDebug C01', handback='Verdict: fixed')
    p = sim.agent('plan', 'SUBTASK: t21\nWrite the plan. Keep the rules for TESTSET-WRONG rounds.', handback='plan done')
    sim.flush()
    ctx = collect.load_ctx(server.parse_args(['--out', str(tmp_path / 'out'), '--once', *sim.args()]))
    flow_state.compute(ctx, FLOW)
    nodes = {nid for nid, _x in _acts(ctx, p)}
    assert 'fix_plan' not in nodes and 'plan' in nodes
    assert flow_state._tail_keyword('NEXT: plan C04 — TESTSET-WRONG C04 spec.md:12').group(0) == 'TESTSET-WRONG'
    assert flow_state._tail_keyword('Keep the rules for TESTSET-WRONG rounds.') is None
    assert flow_state._tail_keyword('no TESTSET-WRONG C04 here') is None


def test_runner_negated_flags():
    rx = runner_work._FLAGS['--at-base']
    assert not runner_work._flag_in(rx, 'No --at-base runs for this case.')
    assert not runner_work._flag_in(runner_work._FLAGS['--stale'], 'do not run --stale here')
    assert runner_work._flag_in(rx, 'Then run --at-base for V3.')
    assert runner_work._flag_in(rx, 'No GPU.\nrun --at-base V3')
    toks = runner_work._tokens('NEXT: runner run <task> V3 — not --stale', None)
    assert ('flag', '--stale') not in toks


def test_fail_edge_carries_one_agent(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.runner(f'{hs.TASKRUN} --tier smoke', handback='smoke FAIL', results='err')
    d1 = sim.agent('debug', 'SUBTASK: t30\nDebug C01', handback='Verdict: fixed')
    d2 = sim.agent('debug', 'SUBTASK: t31\nAudit the monitor page', handback='findings A-J')
    sim.flush()
    ctx = collect.load_ctx(server.parse_args(['--out', str(tmp_path / 'out'), '--once', *sim.args()]))
    res = flow_state.compute(ctx, FLOW)
    trig = {x['aid']: x.get('trigger') for al in ctx.cache['flow_acts'].values() for x in al if x['aid'] in (d1, d2)}
    assert trig[d1] == 'FAIL' and trig[d2] != 'FAIL'  # one failed act carries one agent; the next one is an entry
    cnt = {(e['from'], e['to'], e['kind']): e.get('count') for e in res['flow']['edges']}
    assert cnt[('smoke', 'dbg_debug', 'fail')] == 1


# ---- stale P1: subtask_prompt negative cache ----

def test_subtask_prompt_negative_cache(tmp_path, monkeypatch):
    p = tmp_path / 'agent-x.jsonl'
    mf._write(p, mf._jl([mf._user(time.time() - 100, 'plain first prompt', 'p1')]))
    collect._SP_CACHE.clear()
    assert collect.subtask_prompt(p) == collect.first_prompt(p) == 'plain first prompt'
    assert list(collect._SP_CACHE.values()) == [collect._SP_NONE]  # a transcript with no SUBTASK line is cached too
    monkeypatch.setattr(collect, 'open', lambda *a, **k: (_ for _ in ()).throw(AssertionError('re-scanned')),
                        raising=False)
    monkeypatch.setattr(collect, 'first_prompt', lambda path: 'fp-at-call-time')
    assert collect.subtask_prompt(p) == 'fp-at-call-time'  # no re-scan; the first prompt is read at call time
    monkeypatch.undo()
    with open(p, 'a', encoding='utf-8', newline='') as fh:
        fh.write(mf._jl([mf._user(time.time() - 50, 'SUBTASK: t9\nresumed', 'p2')]))
    assert collect.subtask_prompt(p).startswith('SUBTASK: t9')  # a grown file is re-read


# ---- stale P2: back-off on CPU time, capped below the page STALE bound ----

def test_backoff_cpu_median_and_cap():
    assert server.WAIT_CAP_S < 180
    assert server.next_interval(60, 100) == server.WAIT_CAP_S
    assert server.next_interval(600, 100) == 600  # an explicit larger --interval wins
    assert server.backoff_cost([]) == 0.0
    assert server.backoff_cost([40.0]) == 0.0  # the cold first collect is ignored
    assert server.backoff_cost([40.0, 2.0, 9.0, 3.0]) == 3.0  # median of the last 3
    assert server.backoff_cost([40.0, 30.0, 2.0, 3.0, 4.0]) == 3.0


def test_collect_once_uses_cpu_not_wall(tmp_path, monkeypatch):
    args = server.parse_args(['--out', str(tmp_path / 'out'), '--once'])
    monkeypatch.setattr(collect, 'load_ctx', lambda a: None)

    def slow(c):
        time.sleep(0.3)  # wall time, no CPU
        return {'generated_at': 1.0}
    monkeypatch.setattr(collect, 'build_snapshot', slow)
    st = server.State(args)
    for _ in range(3):
        snap = st.collect_once()
    assert snap['collect_ms'] >= 300 and snap['refresh_s'] == 60
    assert len(st.cpu_hist) == 3 and max(st.cpu_hist) < 0.3


def test_plan_review_fail_reads_red_team_report_file(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    (sim.td.parent / OTHER).mkdir(parents=True)
    rep = 'DEMAND default-config HIGH RT-1 | case sketch | basis: plan.md\nVERDICT: 0 BLOCK, 1 HIGH, 0 MED, 0 LOW\n'
    sim.agent('red-team', f'SUBTASK: t1\ntestset mode for .laiath/tasks/{hs.TASK}',
              [('Write', dict(file_path=f'.laiath/tasks/{hs.TASK}/testset-redteam.md', content=rep))],
              handback='summary: 0 BLOCK, 1 HIGH (see the file)')  # the hand-back only summarises the report file
    sim.agent('red-team', f'SUBTASK: t2\ntestset mode for .laiath/tasks/{OTHER}',
              [('Write', dict(file_path=f'.laiath/tasks/{OTHER}/testset-redteam.md', content=rep))],
              handback='DEMAND x HIGH RT-1 | y')  # another task's red-team is not counted
    sim.flush()
    ctx = collect.load_ctx(server.parse_args(['--out', str(tmp_path / 'out'), '--once', *sim.args()]))
    assert flow_state.compute(ctx, FLOW)['counters']['plan_review_fail'] == 1
