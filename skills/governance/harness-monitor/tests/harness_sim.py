# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Simulated LAIATH harness workspace: fabricates the files the harness monitor reads and evolves them through
harness phases (scenarios S1-S10 of WP10). Stdlib only; reuses the record helpers of the L01 fixture builder.

    sim = build_scenario('S4', root)      # -> Sim; sim.args() gives server.py CLI args
    python tests/harness_sim.py --out DIR --scenario S4

Time is real (`time.time()` at build): the collector decides "running" from transcript mtimes against its own clock.
"""
import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
mf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mf)

SID = mf.SID
TASK = '10-14-sim-task'
PROJ = mf.PROJ
SERVER = HERE.parent / 'scripts' / 'server.py'

CHECK_CLEAR = 'GATE-REVIEW-CLEAR abc1234'
RT_BLOCK = 'DEMAND C01 BLOCK RT-1 testset misses the failure path\nVERDICT: 1 BLOCK, 0 HIGH'


class Sim:
    def __init__(self, root, elapsed=4000.0, telemetry=True):
        self.root = Path(root)
        self.now = time.time()
        self.start = self.now - elapsed
        self.t = self.start + 30.0
        self.telemetry = telemetry
        self.n = 0
        self.main = [mf._user(self.start, 'start harness test', 'pm0')]
        self.events = []
        self.sub = self.root / 'home' / '.claude' / 'projects' / PROJ / SID / 'subagents'
        self.td = self.root / 'laiath' / '.laiath' / 'tasks' / TASK
        self.art = self.root / 'artifacts'
        self.items = {}
        self.cases = []
        self.runs = []
        self.pending = []
        self.has_task = True
        self.head = 'abc124'
        self.gate_clear = False
        self.issue, self.build, self.env, self.model = '123', '9', 'ptl-linux', 'claude-opus'
        self.timeout_h, self.cost_limit = '2', '50'
        self.meta = None
        self.run_config = None  # dict -> <artifacts>/run_config.json at flush (harness-run-config/v1)
        mf._wjson(self.art / 'resolve_state.json', dict(resolve_start=self.start, before_sessions=[], base_sha='base000'))
        mf._wjson(self.td / 'task.json', dict(id=TASK, title='Sim task', status='in_progress', type='FE',
                                                      createdTs='2026-10-14T00:00:00Z'))  # pre-scope-stage: scope-legacy (RT-44)
        mf._write(self.root / 'laiath' / '.laiath' / '.current-task', f'.laiath/tasks/{TASK}\n')
        self._copy_sources()

    def _copy_sources(self):
        """Copy the real LAIATH flow sources (when checked out) so flow-drift verification stays quiet."""
        src = HERE.parents[3]
        flow = json.loads((SERVER.parent / 'flow.json').read_text(encoding='utf-8'))
        rels = set(flow.get('sources') or ())

        def walk(o):  # every anchor `file` named anywhere in flow.json
            if isinstance(o, dict):
                if isinstance(o.get('file'), str):
                    rels.add(o['file'])
                for v in o.values():
                    walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
        walk({k: v for k, v in flow.items() if k != 'source_blobs'})
        for rel in sorted(rels):
            if (src / rel).is_file():
                dst = self.root / 'laiath' / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes((src / rel).read_bytes())  # bytes: the flow source hashes are CRLF-sensitive

    # ------------------------------------------------------------------ transcripts
    def agent(self, typ, prompt, tools=(), handback=None, running=False, dur=60.0, cost=0.6, results='ok',
              desc=None, gap=None, req=None, tmodel=None):
        """One subagent. tools = [(name, input)]; results 'ok' | 'err' | 'pending' (last tool unanswered).
        gap (seconds): one assistant message per tool call, call k at t0 + 5 + k * gap (distinct call times).
        req: dict merged into this agent's api_request attributes (e.g. output_tokens, duration_ms, ttft_ms, model).
        tmodel: when set, the agent's transcript assistant records carry this model (default: the fixture's model)."""
        self.n += 1
        aid = f'a{self.n:03d}{typ.replace("-", "")[:4]}'
        t0 = self.t
        pid = f'p{self.n}'
        recs = [mf._user(t0, prompt, pid)]
        am = dict(model=tmodel) if tmodel else {}
        uses = [mf._tu(f'{aid}_t{k}', nm, **inp) for k, (nm, inp) in enumerate(tools)]
        if uses:
            if gap:
                msgs = [(t0 + 5 + k * gap, f'm_{aid}_1' if k == 0 else f'm_{aid}_1_{k}', [u]) for k, u in enumerate(uses)]
            else:
                msgs = [(t0 + 5, f'm_{aid}_1', uses)]
            for tm, mid, us in msgs:
                recs.append(mf._asst(tm, mid, us, cc=1000 if mid == f'm_{aid}_1' else 0, **am))
            for k, u in enumerate(uses):
                if results == 'pending' and k == len(uses) - 1:
                    continue
                txt = results if results not in ('ok', 'err', 'pending') else None  # any other string = literal result text
                er = results == 'err'
                if isinstance(results, (list, tuple)):  # one result per tool call: 'ok' (default text), a literal text,
                    r = results[k]                         # or ('err', text) = an is_error result with that text
                    er = isinstance(r, tuple)
                    txt = None if r == 'ok' else (r[1] if er else r)
                recs.append(mf._result(t0 + 5 + k * gap + 1 if gap else t0 + 10 + k, u['id'],
                                       'boom' if results == 'err' else txt or mf.tool_result_text(*tools[k]), err=er))
        else:
            recs.append(mf._asst(t0 + 5, f'm_{aid}_1', [{'type': 'text', 'text': 'working'}], cc=1000, **am))
        end = t0 + dur
        if handback is not None:
            recs.append(mf._asst(end, f'm_{aid}_2', [mf._tu(f'{aid}_hb', 'SubagentHandback', message=handback)], **am))
        mtime = self.now - 5 if running else min(end, self.now - 60)
        f = self.sub / f'agent-{aid}.jsonl'
        mf._write(f, mf._jl(recs), mtime)
        mf._wjson(self.sub / f'agent-{aid}.meta.json',
                  dict(agentType=typ, description=(desc or prompt.splitlines()[-1])[:60]), mtime)
        self.main.append(mf._asst(t0 - 2, f'mm{self.n}', [mf._tu(f'tu_main_{aid}', 'Agent', subagent_type=typ,
                                                                 prompt=prompt)], cc=500))
        self.events.append(dict(event='api_request', attributes={
            'event.timestamp': mf._iso(t0 + 5), 'prompt.id': pid, 'cost_usd': cost, 'input_tokens': 100,
            'output_tokens': 10, 'cache_read_tokens': 0, 'cache_creation_tokens': 1000, 'model': 'claude-opus',
            'duration_ms': 1500, 'session.id': SID, 'query_source': 'agent:custom', **(req or {})}))
        self.events.append(dict(event='api_response_body', attributes={
            'event.timestamp': mf._iso(t0 + 5), 'prompt.id': pid, 'message.id': f'm_{aid}_1'}))
        self.t = t0 + (dur if not running else 20.0) + 15.0
        return aid

    def runner(self, cmd, **kw):
        return self.agent('runner', kw.pop('prompt', 'run validation'), [('Bash', dict(command=cmd))], **kw)

    def main_bash(self, cmd, err=False, pending=False, text=None):
        self.n += 1
        tid = f'tu_main_bash{self.n}'
        self.main.append(mf._asst(self.t, f'mmb{self.n}', [mf._tu(tid, 'Bash', command=cmd)], cc=300))
        if not pending:
            self.main.append(mf._result(self.t + 3, tid, text or ('fail' if err else 'ok'), err=err))
        self.t += 10.0

    # ------------------------------------------------------------------ task files
    def subtask(self, n, title=None, status='completed', owner='implement', created=None, agent_ids=None,
                started=True, brief=None):
        iid = f't{n}'
        c = self.start + 10 if created is None else created
        done = status in ('completed', 'done')
        self.items[iid] = dict(
            id=iid, title=title or f'WP{n}', parent=None, depends_on=[], owner=owner, kind='wp', status=status,
            inputs=[], outputs=[], pass_criteria=[], evidence=None, note=None, brief=brief or f'wp/WP{n}.md', est_calls=10,
            actual_calls=8 if done else None, agent_calls={a: 5 for a in (agent_ids or [])}, split_from=None,
            created_at=mf._iso(c), started_at=mf._iso(c + 5) if (done or status == 'in_progress') and started else None,
            ended_at=mf._iso(c + 60) if done else None, updated_at=mf._iso(c + 60))

    def case(self, n, title=None, tier='smoke', pid='ci/t1-unit', new=False, outcome=None, state='fresh', wp=None):
        self.cases.append(dict(id=f'C{n:02d}', title=title or f'case {n}', tier=tier, pid=pid, new=new,
                               outcome=outcome, state=state, wp=wp))

    def run_rec(self, case, outcome, k=0):
        self.runs.append(dict(case=case, outcome=outcome, commit='abc123', tier='smoke', machine='local',
                              duration_s=10, tree='t', timestamp=mf._iso(self.start + 500 + 60 * k)))

    def pend(self, case, outcome, reason=None):
        rec = dict(case=case, outcome=outcome, commit='abc125', timestamp=mf._iso(self.t))
        if reason is not None:
            rec['pending_reason'] = reason
        self.pending.append(rec)

    def graph(self, experiments, bug='C04 wrong output', write=True, name='debug-graph.json', problem_ids=None):
        if write:
            d = dict(bug=bug, experiments=experiments)
            if problem_ids is not None:
                d['problem_ids'] = problem_ids
            mf._wjson(self.td / name, d)

    def marker(self, case, age=90):
        mf._wjson(self.td / '.validation-running.json',
                  dict(case=case, started_at=mf._iso(self.now - age), pid=os.getpid(), cmd=f'echo {case}'))

    def infra(self, **fields):
        """<task>/infra.json (plan C2' keys + recover_total); `since` / `updated` / last_recover `ts` are seconds
        ago (numbers) and become ISO UTC."""
        d = dict(state='target-down', kind='container-exited', detail='sim', host_uptime_s=None, since=0, updated=0,
                 consecutive_failures=1, recover_attempts=0, recover_max=2, recover_total=0, last_recover=None,
                 log='infra-recover.log', abort_reason=None)
        d.update(fields)
        for k in ('since', 'updated'):
            d[k] = mf._iso(self.now - d[k])
        if d['last_recover']:
            d['last_recover'] = dict(d['last_recover'], ts=mf._iso(self.now - d['last_recover']['ts']))
        mf._wjson(self.td / 'infra.json', d)

    def run_at(self, case, outcome, ago):
        self.runs.append(dict(case=case, outcome=outcome, commit='abc123', tier='smoke', machine='gpu',
                              duration_s=10, tree='t', timestamp=mf._iso(self.now - ago)))

    def finish_meta(self, **kw):
        self.meta = dict(session_id=SID, base_sha='base000', returncode=0)
        self.meta.update(kw)

    def set_run_config(self, auto_compact_window, model=None, **extra):
        self.run_config = {'schema': 'harness-run-config/v1', 'auto_compact_window': auto_compact_window,
                           'model': model or self.model, 'written_at': mf._iso(self.start), **extra}

    # ------------------------------------------------------------------ write
    def flush(self):
        if self.cases:
            mf._write(self.td / 'validation-testset.yaml', 'schema: validation-testset/v1\ncases:\n' + ''.join(
                f'  - id: {c["id"]}\n    title: {json.dumps(c["title"], ensure_ascii=False)}\n    tier: {c["tier"]}\n'
                f'    new: {str(c["new"]).lower()}\n'
                + (f'    wp: [{", ".join(c["wp"])}]\n' if c.get('wp') else '')
                + f'    run:\n      cmd: echo {c["id"]}\n' for c in self.cases))
            ents = [dict(id=c['id'], state=c['state'], last_outcome=c['outcome'], smoke=c['tier'] == 'smoke',
                         pid=c['pid']) for c in self.cases]
            mf._wjson(self.td / 'validation-status.json', dict(
                schema='validation-status/v1', head_commit=self.head,
                taxonomy={'g': {'s': ents}},
                summary=dict(total_cases=len(ents), gate_ready=False, gate_clear=self.gate_clear)))
        if self.runs:
            mf._write(self.td / 'validation-runs.jsonl', mf._jl(self.runs))
        if self.pending is not None and (self.pending or (self.td / 'validation-pending.jsonl').exists()):
            mf._write(self.td / 'validation-pending.jsonl', mf._jl(self.pending))
        if self.items:
            mf._wjson(self.root / 'home' / '.claude' / 'harness_resolve' / 'subtasks_123.json',
                      dict(schema='laiath.subtasks/v1', next_id=len(self.items) + 1, items=self.items))
        if self.telemetry:
            mf._write(self.root / 'home' / '.claude' / 'telemetry_local' / 'events.ndjson',
                      ''.join(json.dumps(e, sort_keys=True) + '\n' for e in self.events))
        if self.run_config is not None:
            mf._wjson(self.art / 'run_config.json', self.run_config, self.start)
        if self.meta is not None:
            mf._wjson(self.art / 'resolve_meta.json', self.meta, self.now)
        end = self.now if self.meta is None else self.now - 30
        self.main.append(mf._user(self.t, 'end'))
        mf._write(self.root / 'home' / '.claude' / 'projects' / PROJ / f'{SID}.jsonl', mf._jl(self.main), end)
        return self

    def args(self, *extra):
        r = self.root
        return ['--home', str(r / 'home'), '--laiath', str(r / 'laiath'), '--artifacts', str(r / 'artifacts'),
                '--issue', self.issue, '--build', self.build, '--run-url', 'http://j/9', '--env', self.env,
                '--model', self.model, '--timeout-h', self.timeout_h, '--cost-limit', self.cost_limit,
                '--path-map', f'/work/laiath={r / "laiath"},/work/home={r / "home"}', *extra]


# ---------------------------------------------------------------------- phases (cumulative building blocks)

def _cases(sim, outcomes, new=()):
    pids = ['ci/t1-unit', 'suite/linux-perf', 'ci/gpu-smoke']
    for i in range(1, 7):
        sim.case(i, tier='smoke' if i <= 4 else 'full', pid=pids[(i - 1) % 3], new=i in new,
                 outcome=outcomes.get(i), state='fresh' if outcomes.get(i) else 'not_run')


def _plan_phase(sim, block=True):
    sim.agent('plan', 'Level 1 design for sim-task', [('Write', dict(file_path='plan.md'))], handback='plan done')
    sim.agent('red-team', 'Red-team the testset (testset mode)', [('Read', dict(file_path='ts.yaml'))],
              handback=RT_BLOCK if block else 'VERDICT: 0 BLOCK, 0 HIGH')
    sim.agent('plan', 'L2-RT dispose RT-DISPOSE C01', [('Edit', dict(file_path='plan.md'))], handback='disposed')


def _impl_phase(sim, n=3, running_last=False):
    for k in range(1, n + 1):
        last = running_last and k == n
        sim.agent('implement', f'SUBTASK: t{k}\nWP-BRIEF: .laiath/tasks/{TASK}/wp/WP{k}.md',
                  [('Edit', dict(file_path=f'f{k}.rs'))], handback=None if last else f'WP{k} done', running=last,
                  cost=1.0 + k)


def _review_ok(sim):
    sim.agent('check', 'CHECK-MODE: review abc123', [('Read', dict(file_path='a.rs')), mf.record_call('review', 'clear')],
              handback=CHECK_CLEAR)


def _debug_graph(sim, n=3):
    exps = [dict(id=f'e{i}', command=f'run C04 #{i}', status='done' if i < n else 'running',
                 hypothesis='off-by-one' if i % 2 else 'stale cache') for i in range(1, n + 1)]
    sim.graph(exps)


def FIXED(c):
    return (f'Observed: wrong output on {c}\nRoot cause: off-by-one in loop\n### Fix Applied\n- fixed index\n'
            f'Verdict: fixed\nNEXT: run {c}')
TASKRUN = f'python .laiath/scripts/validation_status.py run .laiath/tasks/{TASK}'


def s1(root):
    sim = Sim(root, elapsed=120)
    sim.agent('plan', 'Level 1 design for sim-task', [('Read', dict(file_path='prd.md'))], running=True)
    return sim


def s2(root):
    sim = Sim(root, elapsed=1500)
    _plan_phase(sim)
    sim.agent('implement', f'SUBTASK: t1\nWP-BRIEF: .laiath/tasks/{TASK}/wp/WP1.md',
              [('Edit', dict(file_path='a.rs'))], handback='WP1 done', cost=2.0)
    first = sim.t - 40
    sim.agent('implement', f'SUBTASK: t2\nWP-BRIEF: .laiath/tasks/{TASK}/wp/WP2.md',
              [('Edit', dict(file_path='b.rs'))], running=True)
    for k in (1, 2, 3, 4):
        sim.subtask(k, status='completed' if k == 1 else ('in_progress' if k == 2 else 'pending'))
    sim.subtask(5, 'extra WP added mid-run', status='pending', created=first + 120)
    sim.items['t3']['started_at'] = sim.items['t4']['started_at'] = None
    return sim


def s3(root):
    sim = Sim(root, elapsed=2600)
    _plan_phase(sim)
    _impl_phase(sim, 3)
    _review_ok(sim)
    _cases(sim, {1: 'PASS', 2: 'PASS', 3: 'PASS'})
    sim.runner(f'{TASKRUN} --tier smoke', running=True, results='pending')
    sim.marker('C04')
    for k in (1, 2, 3):
        sim.subtask(k)
    return sim


def _s4_base(root, elapsed=3000):
    sim = Sim(root, elapsed=elapsed)
    _plan_phase(sim)
    _impl_phase(sim, 3)
    _review_ok(sim)
    sim.runner(f'{TASKRUN} --tier smoke', handback='smoke exit 1: C04 FAIL', results='err')
    for k in (1, 2, 3):
        sim.subtask(k)
    sim.subtask(4, 'FIX brief WP', status='pending', created=sim.start + 2000, brief='wp/FIX1.md')
    _cases(sim, {1: 'PASS', 2: 'PASS', 3: 'PASS', 4: 'FAIL', 5: 'PASS'}, new=(3, 5))
    for k, oc in enumerate(('PASS', 'FAIL', 'FAIL', 'PASS')):
        sim.run_rec('C04', oc, k)
    sim.run_rec('C01', 'PASS', 9)
    return sim


def s4(root):
    sim = _s4_base(root)
    sim.agent('debug', 'SUBTASK: t5\ndebug C04 failure\nObserved: wrong output on C04',
              [('Bash', dict(command='cargo test')), ('Write', dict(file_path=f'.laiath/tasks/{TASK}/debug-graph.json'))],
              running=True)
    sim.subtask(5, 'debug C04 failure', status='in_progress', owner='debug', created=sim.start + 2100)
    sim.pend('C04', 'PASS')
    sim.pend('C09', 'PASS')
    sim.case(9, 'brand new case', tier='smoke', new=True, outcome=None, state='not_run')
    _debug_graph(sim)
    sim.marker('C04')
    return sim


def s5(root):
    sim = _s4_base(root, 3600)
    sim.agent('debug', 'debug C04 failure\nObserved: wrong output on C04', [('Bash', dict(command='cargo test'))],
              handback='Observed: contract mismatch\nRoot cause: plan contract wrong\nVerdict: contract-wrong\n'
                       'NEXT: plan')
    sim.agent('check', 'CHECK-MODE: review abc200', [('Read', dict(file_path='a.rs')), mf.record_call('review', 'escalate')],
              handback='FINDING F1 plan.md:10 contract-wrong\nno clear')
    sim.agent('plan', 'Re-plan: contract-wrong for F1', [('Edit', dict(file_path='plan.md'))], handback='replanned')
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{TASK}/wp/FIX1.md', [('Edit', dict(file_path='a.rs'))],
              running=True)
    sim.pend('C04', 'FAIL')
    _debug_graph(sim)
    return sim


def s14_replan_review(root):
    """S5 route plus the fix-loop re-plan review and Main hands-on source reads (during in / after)."""
    sim = _s4_base(root, 3600)
    sim.agent('debug', 'debug C04 failure\nObserved: wrong output on C04', [('Bash', dict(command='cargo test'))],
              handback='Observed: contract mismatch\nRoot cause: plan contract wrong\nVerdict: contract-wrong\n'
                       'NEXT: plan')
    sim.agent('check', 'CHECK-MODE: review abc200', [('Read', dict(file_path='a.rs')), mf.record_call('review', 'escalate')],
              handback='FINDING F1 plan.md:10 contract-wrong\nno clear')
    sim.agent('plan', 'Re-plan: contract-wrong for F1', [('Edit', dict(file_path='plan.md'))], handback='replanned')
    sim.agent('red-team', 'Red-team the re-plan (testset mode)', [('Read', dict(file_path='ts.yaml'))],
              handback='VERDICT: 0 BLOCK, 0 HIGH')
    sim.agent('plan', 'L2-RT dispose RT-DISPOSE for the re-plan', [('Edit', dict(file_path='plan.md'))],
              handback='disposed')
    sim.main_bash('cat crates/a.rs')
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{TASK}/wp/FIX1.md', [('Edit', dict(file_path='a.rs'))],
              running=True)
    sim.main_bash('cat crates/b.rs')
    sim.pend('C04', 'FAIL')
    _debug_graph(sim)
    return sim


def s15_debug_experiments(root):
    """external run #60 route (prompts / commands copied from its transcripts): the WP-V base runner FAILs at base -> debug
    (driver fix, WAITING ON EXPERIMENT) -> runner debug-graph experiments `run <id> --at-base` -> debug closes -> smoke
    + check review -> a re-probe-then-smoke runner. The experiments are fix-verify runs, the re-probe is smoke: no
    act after the debug lands on Plan review."""
    sim = Sim(root, elapsed=3600)
    _plan_phase(sim, block=False)
    _impl_phase(sim, 3)
    td = f'.laiath/tasks/{TASK}'
    vs = 'python .laiath/scripts/validation_status.py'
    sim.agent('runner', f'SUBTASK: t30\nFrom /work/laiath run, in order:\n1. `{vs} probe {td}`\n2. Only if the probe '
              f'succeeded: `{vs} run {td} C05 --at-base` and then the same for C06 (new:false perf baselines).',
              [('Bash', dict(command=f'mkdir -p .laiath/tmp/t30 && {vs} probe {td} > .laiath/tmp/t30/probe.log 2>&1; echo "exit=$?"')),
               ('Bash', dict(command=f'{vs} run {td} C05 --at-base > .laiath/tmp/t30/C05.log 2>&1; echo "exit=$?"'))],
              handback='probe exit=0\nC05 FAIL exit=1 (server died)')
    dbg = (f'SUBTASK: t31\nTask {td}. `validation_status.py run <task> C05 --at-base` FAILED (exit=1, 0s).')
    sim.agent('debug', dbg, [('Bash', dict(command='bash scenarios/run_perf_case.sh --selftest'))],
              handback=f'WAITING ON EXPERIMENT exp-1 — /work/laiath/{td}/debug-graph.json\n'
                       f'NEXT: runner exp-1 (`cd /work/laiath && {vs} run {td} C05 --at-base`), fill the entry, then '
                       f'resume-debug /work/laiath/{td}/debug-graph.json')
    sim.agent('runner', f'SUBTASK: t32\nDebug-graph experiment exp-1 — graph: /work/laiath/{td}/debug-graph.json. '
              f'Command: `cd /work/laiath && {vs} run {td} C05 --at-base`. Do not use --force.',
              [('Bash', dict(command=f'nohup {vs} run {td} C05 --at-base > .laiath/tmp/exp1.log 2>&1 &\necho started; date'))],
              handback='exp-1 exit=1: base server died at load')
    sim.agent('debug', f'SUBTASK: t31\nresume-debug /work/laiath/{td}/debug-graph.json. exp-1 is done.',
              [('Bash', dict(command='bash scenarios/run_perf_case.sh --selftest'))],
              handback=f'WAITING ON EXPERIMENT exp-2 — /work/laiath/{td}/debug-graph.json\n'
                       f'NEXT: resume-debug /work/laiath/{td}/debug-graph.json — read the exp-2 log')
    sim.agent('runner', f'SUBTASK: t33\nDebug-graph experiment exp-2 — graph: /work/laiath/{td}/debug-graph.json. '
              f'Command exactly: `cd /work/laiath && {vs} run {td} C05 --at-base && {vs} run {td} C06 --at-base`.',
              [('Bash', dict(command=f"date +%s > .laiath/tmp/exp2.start && nohup sh -c '{vs} run {td} C05 --at-base && "
                                     f"{vs} run {td} C06 --at-base; echo EXIT_CODE=$?' > .laiath/tmp/exp2.log 2>&1 &"))],
              handback='C05 PASS, C06 PASS at base; BASELINE_WRITTEN')
    sim.agent('debug', f'SUBTASK: t31\nresume-debug /work/laiath/{td}/debug-graph.json. exp-2 done.',
              [('Bash', dict(command='python -c "print(1)"'))],
              handback=f'NEXT: main proceeds with the normal flow: the smoke sweep (`{vs} run {td} --tier smoke`) via '
                       '`runner`, in parallel with `check` (`CHECK-MODE: review <HEAD>`).')
    sim.agent('runner', f'SUBTASK: t34\nRun the smoke sweep at HEAD abc124. Command exactly: `cd /work/laiath && {vs} '
              f'run {td} --tier smoke`.', [('Bash', dict(command=f'{vs} run {td} --tier smoke > .laiath/tmp/smoke.log 2>&1'))],
              handback='smoke stopped at C04: REFUSED (probe stale)')
    sim.agent('check', 'SUBTASK: t35\nCHECK-MODE: review abc124\nPlan-targeted review of the full change',
              [('Read', dict(file_path='a.rs'))], running=True, results='pending')
    sim.agent('runner', f'SUBTASK: t34\nStep 1: `cd /work/laiath && {vs} probe {td}` (report output). Step 2, only if '
              f'probe OK: run under nohup writing .laiath/tmp/smoke2.log: `cd /work/laiath && {vs} run {td} --tier smoke`.',
              [('Bash', dict(command=f'{vs} probe {td} 2>&1 | tail -40')),
               ('Bash', dict(command=f'nohup {vs} run {td} --tier smoke > .laiath/tmp/smoke2.log 2>&1 &\nsleep 240; '
                                     'tail -5 .laiath/tmp/smoke2.log'))], running=True, results='pending')
    _cases(sim, {1: 'PASS', 2: 'PASS', 3: 'PASS', 5: 'PASS', 6: 'PASS'})
    return sim


def s16_smoke_parallel_review(root):
    """external run #60 hand-over to validation (commands / result rows copied from its transcripts): debug closes with
    "smoke + check review in parallel" -> Main dispatches the smoke runner and the check review in one turn (smoke 1 s
    first) -> smoke stops REFUSED(6) -> a re-probe runner launches smoke under nohup and its `sleep; tail` poll shows
    the sweep table's `C04 smoke gpu FAIL ...` row -> debug "Smoke sweep ... C04 FAIL". The page must read
    Implement -> Code review -> Smoke -> Debug, not grey edges plus Main entries."""
    sim = Sim(root, elapsed=3600)
    _plan_phase(sim, block=False)
    _impl_phase(sim, 3)
    td = f'.laiath/tasks/{TASK}'
    vs = 'python .laiath/scripts/validation_status.py'
    sim.agent('debug', f'SUBTASK: t31\nresume-debug /work/laiath/{td}/debug-graph.json. exp-2 done.',
              [('Bash', dict(command='python -c "print(1)"'))],
              handback=f'NEXT: main proceeds with the normal flow: the smoke sweep (`{vs} run {td} --tier smoke`) via '
                       '`runner`, in parallel with `check` (`CHECK-MODE: review <HEAD>`).')
    t = sim.t
    sim.agent('runner', f'SUBTASK: t34\nRun the smoke sweep at HEAD abc124. Command exactly: `cd /work/laiath && {vs} '
              f'run {td} --tier smoke`.',
              [('Bash', dict(command=f"nohup sh -c 'cd /work/laiath && {vs} run {td} --tier smoke; echo EXIT=$?' "
                                     '> .laiath/tmp/smoke.log 2>&1 &\nsleep 5; tail -5 .laiath/tmp/smoke.log')),
               ('Bash', dict(command='sleep 240; tail -5 .laiath/tmp/smoke.log'))],
              results=['ok', 'C04 smoke gpu REFUSED(6) - -\nC05 smoke gpu SKIPPED - -\ngate_ready=false (view: committed)'
                             '\nEXIT=7'],
              handback='smoke stopped at C04: REFUSED(6) (probe stale), EXIT=7')
    sim.t = t + 1  # the check review went out in the same MAIN turn, 1 s after the smoke runner
    sim.agent('check', 'SUBTASK: t35\nCHECK-MODE: review abc124\nPlan-targeted review of the full change. Smoke runs '
              'in parallel; do not run GPU cases yourself.',
              [('Read', dict(file_path='a.rs')), mf.record_call('review', 'clear')], dur=900, handback=CHECK_CLEAR)
    sim.t = t + 300
    sim.agent('runner', f'SUBTASK: t34\nStep 1: `cd /work/laiath && {vs} probe {td}` (report output). Step 2, only if '
              f'probe OK: run under nohup writing .laiath/tmp/smoke2.log, polling with `sleep 240; tail -5 .laiath/tmp/smoke2.log` '
              f'until done: `cd /work/laiath && {vs} run {td} --tier smoke`.',
              [('Bash', dict(command=f'{vs} probe {td} 2>&1 | tail -40; echo "exit=${{PIPESTATUS[0]}}"')),
               ('Bash', dict(command=f'nohup {vs} run {td} --tier smoke > .laiath/tmp/smoke2.log 2>&1 &\nsleep 240; '
                                     'tail -5 .laiath/tmp/smoke2.log')),
               ('Bash', dict(command='sleep 240; tail -5 .laiath/tmp/smoke2.log; pgrep -f "validation_status.py run" | head'))],
              results=['probe: OK key=d2e1431aad66\nexit=0', '(Bash completed with no output)',
                       f'C03 smoke local FRESH - -\nC04 smoke gpu FAIL 363 /work/laiath/{td}/runs/C04-20261016T121427Z.log'
                       '\nC05 smoke gpu SKIPPED - -\ngate_ready=false (view: committed)\n113286'],
              dur=540, handback=f'smoke: C04 FAIL (363 s), log /work/laiath/{td}/runs/C04-20261016T121427Z.log')
    sim.agent('debug', f'SUBTASK: t36\nSmoke sweep at HEAD abc124: C04 smoke gpu FAIL (363 s). Raw log '
              f'/work/laiath/{td}/runs/C04-20261016T121427Z.log', [('Bash', dict(command='tail -80 .laiath/tmp/C04.log'))],
              running=True, results='pending')
    _cases(sim, {1: 'PASS', 2: 'PASS', 3: 'PASS', 4: 'FAIL'})
    return sim


def s17_offroute(root):
    """WP45: the S4 fix loop, then a debug that asks for a runner (no plan), then a `plan` spawn that nobody requested."""
    sim = _s4_base(root, 3600)
    sim.agent('debug', 'debug C04 failure'+chr(10)+'Observed: wrong output on C04', [('Bash', dict(command='cargo test'))],
              handback=FIXED('C04'))
    sim.agent('plan', 'Re-think the cache layout from scratch', [('Edit', dict(file_path='plan.md'))], running=True)
    return sim


def s19_driver_edited(root):
    """Uncommitted-table reasons: C01 driver edited, C02 testset + code edited, C03 legacy record (code edited)."""
    sim = Sim(root, elapsed=3600)
    _plan_phase(sim, block=False)
    _impl_phase(sim, 3)
    _cases(sim, {1: 'PASS', 2: 'PASS', 3: 'PASS'})
    sim.pend('C01', 'PASS', reason=['driver'])
    sim.pend('C02', 'PASS', reason=['code', 'def'])
    sim.pend('C03', 'PASS')
    return sim


def _fixed(sim):
    sim.agent('debug', 'debug C04 failure\nObserved: wrong output on C04', [('Bash', dict(command='cargo test'))],
              handback=FIXED('C04'))
    sim.runner(f'{TASKRUN} C04', handback='C04 PASS')
    # new order (WP1 C-GATE): fix-verify -> code gate on the uncommitted fix -> regression sweep -> promote + commit
    sim.agent('check', 'CHECK-MODE: review abc300', [('Read', dict(file_path='a.rs')), mf.record_call('review', 'clear')],
              handback=CHECK_CLEAR)
    sim.runner(f'{TASKRUN} --stale --target C04', handback='stale ok')
    sim.main_bash(f'python .laiath/scripts/validation_status.py promote .laiath/tasks/{TASK} --target C04 '
                  '&& git commit -m fix')


def s6(root):
    sim = _s4_base(root, 4000)
    _fixed(sim)
    sim.cases[3].update(outcome='PASS')
    _debug_graph(sim)
    sim.graph([dict(id='e1', command='run C04', status='done'), dict(id='e2', command='run C04', status='done')])
    return sim


def s7(root, ended=True):
    sim = _s4_base(root, 5000)
    _fixed(sim)
    for c in sim.cases:
        c.update(outcome='PASS', state='fresh')
    sim.gate_clear = True
    sim.graph([dict(id='e1', command='run C04', status='done')])
    t_rem = sim.t  # C06 (testset tier full -> tier1) is not_run in _s4_base: the sweep really runs it (K6 record)
    sim.runner(f'{TASKRUN} --remaining', handback='remaining exit 0')
    sim.runs.append(dict(case='C06', outcome='PASS', commit='abc123', tier='tier1', machine='local',
                         duration_s=10, tree='t', timestamp=mf._iso(t_rem + 20)))
    sim.agent('check', 'CHECK-MODE: gate', [('Read', dict(file_path='status.json')), mf.record_call('gate', 'clear')],
              handback='gate-results: abc300\nVALIDATION_FINISH')
    sim.main_bash('python .laiath/scripts/task.py finish')
    if ended:
        sim.finish_meta(stop_reason='completed')
    return sim


def _s8(root, **meta):
    tel = meta.pop('telemetry', True)
    sim = _s4_base(root, 4200)
    sim.telemetry = tel
    sim.agent('debug', 'debug C04 failure\nObserved: wrong output on C04', [('Bash', dict(command='ls'))],
              handback=None, dur=20)
    sim.finish_meta(**meta)
    return sim


def s8_cost_limit(root):
    sim = _s8(root, cost_limit_exceeded=True)
    sim.cost_limit = '5'
    return sim


def s8_timeout(root):
    return _s8(root, timed_out=True, returncode=124)


def s8_cancelled(root):
    return _s8(root, result_subtype='cancelled', returncode=-15)


def s8_no_telemetry(root):
    return _s8(root, stop_reason='completed', telemetry=False)


def s9_empty(root):
    r = Path(root)
    for d in ('home/.claude/projects', 'laiath/.laiath/tasks', 'artifacts'):
        (r / d).mkdir(parents=True, exist_ok=True)
    sim = Sim.__new__(Sim)
    sim.root, sim.issue, sim.build, sim.env, sim.model = r, '1', '1', 'e', 'm'
    sim.timeout_h = sim.cost_limit = '0'
    sim.flush = lambda: sim
    return sim


def s9_corrupt(root):
    sim = s4(root)
    sim.flush()
    td = sim.td
    (td / 'validation-status.json').write_text('{"schema": "validation-status/v1", "taxonomy": {"g": {"s": [{"id"', encoding='utf-8')
    (td / 'debug-graph.json').write_text('{not json at all', encoding='utf-8')
    (td / '.validation-running.json').write_text('{"case": ', encoding='utf-8')
    sf = sim.root / 'home' / '.claude' / 'harness_resolve' / 'subtasks_123.json'
    sf.write_text('{"items": {"t1": {"id": "t1", "ti', encoding='utf-8')
    with open(sim.root / 'home' / '.claude' / 'telemetry_local' / 'events.ndjson', 'a', encoding='utf-8') as f:
        f.write('{"event": "api_request", "attributes": {"cost_us')
    with open(sim.root / 'home' / '.claude' / 'projects' / PROJ / f'{SID}.jsonl', 'a', encoding='utf-8') as f:
        f.write('{"type": "assistant", "message": {"con')
    (td / 'validation-pending.jsonl').write_text('{"case": "C04", "outcome"\n\x00\x00garbage\n', encoding='utf-8')
    sim.flush = lambda: sim
    return sim


def s9_big(root):
    sim = Sim(root, elapsed=6000)
    _plan_phase(sim)
    for k in range(1, 31):
        sim.agent('implement', f'SUBTASK: t{k}\nWP-BRIEF: .laiath/tasks/{TASK}/wp/WP{k}.md',
                  [('Edit', dict(file_path=f'f{k}.rs'))], handback=f'WP{k} done', cost=0.5, dur=20)
        sim.subtask(k, status='completed', title=f'WP{k} ' + 'very long subtask title ' * (k % 4 + 1),
                    created=sim.start + 10 + (400 if k > 26 else 0))
    pids = ['ci/t1-unit', 'suite/linux-perf', 'ci/gpu-smoke']
    for i in range(1, 46):
        sim.case(i, title=f'case {i} ' + 'x' * (i % 5) * 10, tier='smoke' if i % 3 else 'full', pid=pids[i % 3],
                 new=i % 7 == 0, outcome=('PASS', 'FAIL', None)[i % 3], state='fresh' if i % 3 != 2 else 'not_run')
    for i in range(1, 46, 4):
        sim.pend(f'C{i:02d}', 'PASS')
    sim.agent('debug', 'debug C02 failure\nObserved: wrong', [('Bash', dict(command='ls'))], running=True)
    sim.graph([dict(id=f'e{i}', command=f'run C{i % 40:02d}', status=('done', 'running', 'pending')[i % 3],
                    layer=f'layer {i % 12}', hypothesis=f'hypothesis {i}') for i in range(1, 501)],
              bug='huge graph bug')
    return sim


def s9_unicode(root):
    sim = Sim(root, elapsed=3000)
    _plan_phase(sim)
    sim.agent('implement', f'SUBTASK: t1\nWP-BRIEF: .laiath/tasks/{TASK}/wp/WP1.md', [('Edit', dict(file_path='a.rs'))],
              handback='完成', cost=1.0)
    sim.subtask(1, title='實作 — 日本語のタイトル ✓ émoji 🚀 ' + 'ロング' * 30)
    sim.case(1, title='案例一 — тест ünïcode ' + 'ñ' * 120, outcome='PASS')
    sim.case(2, title='<script>alert(1)</script> & "quotes"', outcome='FAIL')
    sim.agent('debug', 'debug C02 failure\nObserved: 輸出錯誤 <b>bold</b>', [('Bash', dict(command='ls'))],
              handback='Observed: 輸出錯誤 <b>bold</b>\nRoot cause: ' + 'longcause_' * 40 + '\n### Fix Applied\n- '
                       + 'fix ' * 60 + '\nVerdict: fixed')
    sim.graph([dict(id='e1', command='run C02', status='done', hypothesis='假說 ' * 30)], bug='錯誤 ' * 40)
    return sim


def s9_minimal(root):
    """Only the main transcript: no task dir files, no ledger, no telemetry, no artifacts state."""
    sim = Sim(root, elapsed=300, telemetry=False)
    sim.agent('plan', 'Level 1 design', [('Read', dict(file_path='prd.md'))], running=True)
    import shutil
    shutil.rmtree(sim.td)
    return sim


def s13_zero_exp(root):
    """Debug graph holding only the bug (written before the first experiment)."""
    sim = _s4_base(root, 3000)
    sim.agent('debug', 'debug C04 failure\nObserved: wrong output on C04', [('Bash', dict(command='ls'))], running=True)
    sim.graph([])
    return sim


def s11(root):
    """Two debug problems: C02 fixed (own graph), C04 being fixed live (own graph)."""
    sim = _s4_base(root, 3500)
    sim.agent('debug', 'SUBTASK: t5\ndebug C02 failure'+chr(10)+'Observed: crash on C02',
              [('Bash', dict(command='cargo test')), ('Write', dict(file_path=f'.laiath/tasks/{TASK}/debug-graph.json'))],
              handback=FIXED('C02'))
    sim.agent('debug', 'SUBTASK: t6\ndebug C04 failure'+chr(10)+'Observed: wrong output on C04',
              [('Bash', dict(command='cargo test')), ('Write', dict(file_path=f'.laiath/tasks/{TASK}/debug-graph-2.json'))],
              running=True)
    sim.subtask(5, 'debug C02 failure', status='completed', owner='debug', created=sim.start + 2100)
    sim.subtask(6, 'debug C04 failure', status='in_progress', owner='debug', created=sim.start + 2200)
    sim.graph([dict(id='a1', command='run C02', status='done', hypothesis='off-by-one', technique='bisect',
                    layer='host', conclusion='CONFIRMED off-by-one in loop bound'),
               dict(id='a2', command='run C02 --fixed', status='done', hypothesis='off-by-one', technique='rerun',
                    layer='host', conclusion='CONFIRMED passes after fix')],
              bug='C02 crash', name='debug-graph.json', problem_ids=['C02'])
    sim.graph([dict(id='b1', command='run C04 --cold-cache', status='done', hypothesis='stale cache',
                    title='T-SENTINEL try cold cache',
                    technique='hash tap', layer='kernel', conclusion='refuted: cache is cold'),
               dict(id='b2', command='run C04 --no-cache', status='done', hypothesis='stale cache',
                    technique='rerun', layer='kernel', conclusion='looks fine, needs more data'),
               dict(id='b3', command='run C04 --tile 16', status='running', hypothesis='wrong tile size',
                    technique='sweep', layer='kernel')],
              bug='C04 wrong output', name='debug-graph-2.json', problem_ids=['C04'])
    sim.marker('C04')
    return sim


def s12_parallel(root):
    """Two implement WPs running in parallel + a runner 900 s into one unanswered Bash (transcript quiet)."""
    sim = Sim(root, elapsed=1800)
    _plan_phase(sim)
    for k in (1, 2):
        sim.agent('implement', f'SUBTASK: t{k}\nWP-BRIEF: .laiath/tasks/{TASK}/wp/WP{k}.md',
                  [('Edit', dict(file_path=f'f{k}.rs'))], running=True)
    rid = sim.runner(f'{TASKRUN} --tier smoke', prompt='SUBTASK: t3\nrun validation smoke', results='pending')
    old = sim.now - 900
    os.utime(sim.sub / f'agent-{rid}.jsonl', (old, old))
    for k in (1, 2, 3):
        sim.subtask(k, status='in_progress', owner='runner' if k == 3 else 'implement')
    return sim


_VS = 'python .laiath/scripts/validation_status.py'
_TD = f'.laiath/tasks/{TASK}'
_ISO_SINCE = lambda ago: mf._iso(time.time() - ago)  # noqa: E731


def _gpu_phase(sim):
    _plan_phase(sim, block=False)
    _impl_phase(sim, 3)
    _review_ok(sim)


def s17a_target_recovering(root):
    """Target lost, inline recover running (plan A10): a probe runner whose output so far ends with the recovering
    line; infra.json `recovering`, updated 20 s ago (fresh, so not red)."""
    sim = Sim(root, elapsed=3600)
    _gpu_phase(sim)
    sim.run_at('C01', 'PASS', 3000)
    sim.infra(state='recovering', kind='container-exited', since=700, updated=20, consecutive_failures=2,
              recover_attempts=1, recover_total=1)
    out = (f'INFRA recovering kind=container-exited attempt=1/2 log={_TD}/infra-recover.log')
    sim.runner(f'{_VS} probe {_TD}', prompt=f'SUBTASK: t40\nRun `{_VS} probe {_TD}` and report.', running=True,
               results=out)
    _cases(sim, {1: 'PASS'})
    return sim


def s17b_target_recovered(root):
    """Lost and recovered in one call (plan A10 / RT-S2): C02 INCONCLUSIVE(target-down), recover started, C02 PASS
    re-run after last_recover.ts, C03 PASS; no --remaining call; infra.json back to ok."""
    sim = Sim(root, elapsed=3600)
    _gpu_phase(sim)
    sim.run_at('C01', 'PASS', 3000)
    sim.run_at('C02', 'INCONCLUSIVE', 700)
    sim.infra(state='ok', kind=None, since=700, updated=100, consecutive_failures=0, recover_attempts=0,
              recover_total=1, last_recover=dict(ts=500, rc=0, action='started', log='infra-recover.log'))
    sim.run_at('C02', 'PASS', 400)
    sim.run_at('C03', 'PASS', 300)
    out = ('INFRA target-down kind=container-exited since=%s failures=1 recover=0/2 log=%s/infra-recover.log\n'
           'INFRA recovering kind=container-exited attempt=1/2 log=%s/infra-recover.log\n'
           'INFRA recovered kind=container-exited action=started attempt=1/2\nC03 PASS' % (_ISO_SINCE(700), _TD, _TD))
    sim.runner(f'{_VS} run {_TD} --tier smoke', prompt=f'SUBTASK: t40\nRun `{_VS} run {_TD} --tier smoke`.',
               handback='smoke exit 0; INFRA recovered action=started', results=out)
    _cases(sim, {1: 'PASS', 2: 'PASS', 3: 'PASS'})
    return sim


def s18a_target_down_stalled(root):
    """external run #60 shape: target down 50 min, 22 failures, host rebooted ~50 min ago; a runner sleep-polls `probe`
    (fresh transcript) while no progress event happened for ~60 min; a stale .validation-running.json marker (A5)."""
    sim = Sim(root, elapsed=4000)
    _gpu_phase(sim)
    sim.run_at('C01', 'PASS', 3500)
    sim.marker('C02', age=3000)
    sim.infra(state='target-down', kind='container-exited', host_uptime_s=3000, since=3000, updated=40,
              consecutive_failures=22, recover_attempts=2, recover_total=2)
    sim.runner(f'{_VS} probe {_TD}; sleep 240; tail -5 .laiath/tmp/probe.log',
               prompt=f'SUBTASK: t41\nStep 1: `cd /work/laiath && {_VS} probe {_TD}`. If it fails, poll again.',
               running=True, results='pending')
    _cases(sim, {1: 'PASS'})
    return sim


def s18b_target_down_aborted(root):
    sim = s18a_target_down_stalled(root)
    sim.infra(state='abort', kind='container-exited', host_uptime_s=3000, since=3000, updated=40,
              consecutive_failures=22, recover_attempts=2, recover_total=2,
              abort_reason='target container-exited for 50 min, recover exhausted')
    sim.finish_meta(infra_abort=dict(reason='target container-exited for 50 min, recover exhausted', source='session',
                                     state='abort', kind='container-exited', since=_ISO_SINCE(3000),
                                     consecutive_failures=22, task=TASK))
    return sim


_BOOT_OLD = '3f2a9c1e-5b7d-4e08-9a41-0c6d2b8e7f10'
_BOOT_NEW = '9d41b7a2-6c3e-4f55-8e12-7a0b4c9d3e21'
_REBOOT_BY = dict(user='usr', **{'from': '<ip-6>'}, at='2026-10-18T01:47:07Z', tty='pts/3',
                  command='sudo systemctl reboot', basis='journal+last')
_REBOOT_DETAIL = f'boot {_BOOT_OLD[:8]} -> {_BOOT_NEW[:8]}'


def s21a_host_rebooted_live(root):
    """external run #61 shape: remote GPU box rebooted by another user; infra.json abort/host-rebooted with full evidence
    while the session is still running (a runner probing)."""
    sim = Sim(root, elapsed=4000)
    _gpu_phase(sim)
    sim.run_at('C01', 'PASS', 3500)
    sim.infra(state='abort', kind='host-rebooted', detail=_REBOOT_DETAIL, host_uptime_s=65, since=60, updated=30,
              consecutive_failures=1, recover_attempts=0, recover_total=0, abort_reason='host-rebooted',
              boot_id=_BOOT_NEW, boot_id_baseline=_BOOT_OLD, reboot_by=dict(_REBOOT_BY),
              detected_at='2026-10-18T01:48:10Z')
    sim.runner(f'{_VS} run {_TD} --remaining', prompt=f'SUBTASK: t41\nRun `{_VS} run {_TD} --remaining`.',
               running=True, results='pending')
    _cases(sim, {1: 'PASS'})
    return sim


def s21b_host_rebooted_final(root):
    sim = s21a_host_rebooted_live(root)
    sim.finish_meta(infra_abort=dict(
        reason=f'host-rebooted: {_REBOOT_DETAIL}; reboot by usr from <ip-6> at 2026-10-18T01:47:07Z',
        reboot_by=dict(_REBOOT_BY), boot_id=_BOOT_NEW, boot_id_baseline=_BOOT_OLD, host_uptime_s=65,
        source='session', state='abort', kind='host-rebooted', since=_ISO_SINCE(60), consecutive_failures=1,
        task=TASK))
    return sim


def s20_scope_stage(root):
    """A scope spawn (usage via the agent transcript) before plan, plus <task>/scope/scope.json (WP15 stages table)."""
    sim = Sim(root, elapsed=600)
    sim.agent('scope', 'Scope the issue for sim-task', [('Write', dict(file_path='scope/scope.json'))], handback='scope done')
    mf._wjson(sim.td / 'scope' / 'scope.json', dict(
        schema='laiath.scope/v1', revision=2,
        components=[dict(id='c1', decision='include', ref_research=dict(status='done')), dict(id='c2', decision='needs-user')],
        open_questions=[dict(id='q1', assumed=True)]))
    sim.agent('plan', 'Level 1 design for sim-task', [('Read', dict(file_path='prd.md'))], running=True)
    return sim


# LLM backend runs (plan C-SIM). Names below are fixtures only; the monitor code names no model, host or port (R6).
_LLM_REQS = [('plan', dict(output_tokens=200, duration_ms=4000, ttft_ms=1000)),
             ('plan', dict(output_tokens=300, duration_ms=5000, ttft_ms=500)),
             ('runner', dict(output_tokens=50, duration_ms=1500, ttft_ms=300)),
             ('runner', dict(output_tokens=120, duration_ms=3000, ttft_ms=800))]


def _llm_run(root, model, **run_cfg):
    sim = Sim(root, elapsed=600)
    sim.set_run_config(100000, **run_cfg)
    for typ, req in _LLM_REQS:
        sim.agent(typ, f'LLM {typ} request', [('Read', dict(file_path='prd.md'))], req=dict(req, model=model))
    return sim


def llm_local(root, base_url):
    """Local backend run: run_config llm_backend 'local' with a local_server block; requests carry the served model."""
    return _llm_run(root, 'Served-Model-X', llm_backend='local', local_model='m-key',
                    local_server=dict(base_url=base_url, model='Served-Model-X', context_tokens=65536))


def llm_turns(root, base_url):
    """llm_local plus R8 request rows (expected main/sub/other/outside turns 3/4/1/2): 3 main-agent requests (same pid
    `pmain`, one api_response_body per pair at the same timestamp, message.id = the main transcript ids mm1..mm3), 1 in-run
    request on `pmain` whose message id is in no transcript (other), 2 report-step requests on pid `preport` with another
    session.id and no response body (outside the run cut)."""
    sim = llm_local(root, base_url)
    t0 = sim.t

    def req(t, pid, mid, sid):
        sim.events.append(dict(event='api_request', attributes={
            'event.timestamp': mf._iso(t), 'prompt.id': pid, 'cost_usd': 0.1, 'input_tokens': 7, 'output_tokens': 20,
            'cache_read_tokens': 300, 'cache_creation_tokens': 0, 'model': 'Served-Model-X', 'duration_ms': 1000,
            'session.id': sid, 'query_source': 'repl_main_thread'}))
        if mid:
            sim.events.append(dict(event='api_response_body', attributes={
                'event.timestamp': mf._iso(t), 'prompt.id': pid, 'message.id': mid}))

    for k in range(3):
        req(t0 + k, 'pmain', f'mm{k + 1}', SID)
    req(t0 + 3, 'pmain', 'm_unknown_in_run', SID)
    for k in range(2):
        req(t0 + 4 + k, 'preport', None, 'report-session')
    return sim


def llm_cloud(root):
    """Cloud backend run: run_config llm_backend 'cloud', the same requests under a claude model name."""
    return _llm_run(root, 'claude-sonnet-sim', llm_backend='cloud')


def llm_hybrid(root, base_url, transcript_models=False, cloud_cost=None):
    """Hybrid run: cloud alias + local_server block; per-request models (plan C-HYB-SIM, RT-1): runner x5 on the served
    local model (the most common model overall), plan x3 claude-opus-sim, research x1 and runner x1 claude-sonnet-sim.
    Expected split: cloud 5 / local 5, cloud_model claude-opus-sim, table rows 4 (runner shows one row per side).
    transcript_models: each agent's transcript records carry its request model (estimate-path tests).
    cloud_cost: when set, every non-local request carries this cost_usd (local requests keep the 0.6 default)."""
    sim = Sim(root, elapsed=600)
    sim.set_run_config(100000, model='cloud-alias-sim', llm_backend='hybrid', local_model='m-key',
                       local_agent_types=['runner'],
                       local_server=dict(base_url=base_url, model='Served-Model-X', context_tokens=65536))
    mix = [('runner', 'Served-Model-X', 5), ('plan', 'claude-opus-sim', 3),
           ('research', 'claude-sonnet-sim', 1), ('runner', 'claude-sonnet-sim', 1)]
    for typ, model, n in mix:
        for k in range(n):
            req = dict(output_tokens=100 + 10 * k, duration_ms=3000, ttft_ms=500)
            kw = {} if cloud_cost is None or model == 'Served-Model-X' else dict(cost=cloud_cost)
            sim.agent(typ, f'LLM {typ} request', [('Read', dict(file_path='prd.md'))], req=dict(req, model=model),
                      tmodel=model if transcript_models else None, **kw)
    return sim


def llm_legacy(root):
    """Older run: run_config without llm_backend (today's two-field dict), claude model requests."""
    return _llm_run(root, 'claude-sonnet-sim')


SCENARIOS = {
    'S1': s1, 'S2': s2, 'S3': s3, 'S4': s4, 'S5': s5, 'S6': s6, 'S7': s7,
    'S8a': s8_cost_limit, 'S8b': s8_timeout, 'S8c': s8_cancelled, 'S8d': s8_no_telemetry,
    'S9a': s9_empty, 'S9b': s9_corrupt, 'S9c': s9_big, 'S9d': s9_unicode, 'S9e': s9_minimal, 'S11': s11, 'S12': s12_parallel, 'S13': s13_zero_exp, 'S14': s14_replan_review,
    'S15': s15_debug_experiments, 'S16': s16_smoke_parallel_review, 'S17': s17_offroute,
    'S17a': s17a_target_recovering, 'S17b': s17b_target_recovered, 'S18a': s18a_target_down_stalled,
    'S18b': s18b_target_down_aborted,
    'S21a': s21a_host_rebooted_live, 'S21b': s21b_host_rebooted_final,
    'S19': s19_driver_edited, 'S20': s20_scope_stage,
}


def build_scenario(name, root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    return SCENARIOS[name](root).flush()


def tree_hash(root):
    """{relative path: (size, sha1)} of every file under root (read-only check helper)."""
    import hashlib
    out = {}
    for p in sorted(Path(root).rglob('*')):
        if p.is_file():
            out[str(p.relative_to(root))] = (p.stat().st_size, hashlib.sha1(p.read_bytes()).hexdigest())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--scenario', required=True, choices=sorted(SCENARIOS))
    a = ap.parse_args()
    sim = build_scenario(a.scenario, a.out)
    print(json.dumps(sim.args()))


if __name__ == '__main__':
    sys.exit(main())


# ---------------------------------------------------------------------- browser helpers (real Chrome)
CHROME = Path('C:/Program Files/Google/Chrome/Application/chrome.exe')

PROBE_JS = r"""
<script>
(function(){
function txt(e){return (e.textContent||'').replace(/\s+/g,' ').trim();}
function rwProbe(o){
  o.rwEdges=[];o.rwEdgeHits=[];o.rwCross=0;o.rwGutters=[].map.call(document.querySelectorAll('#flowwrap svg path.edge.bypass'),function(p){var m=/Q\S+ \S+ (\S+) \S+ L/.exec(p.getAttribute('d'));return m?+m[1]:null;}).filter(function(x){return x!==null;});
  var svg=document.querySelector('#flowwrap svg');if(!svg)return;
  var rws=[].slice.call(svg.querySelectorAll('path.rwedge'));
  function pts(p,st){var L=p.getTotalLength(),a=[];for(var s=0;s<=L;s+=st){var q=p.getPointAtLength(s);a.push([q.x,q.y]);}
    var e=p.getPointAtLength(L);a.push([e.x,e.y]);return a;}
  function dseg(px,py,a,b){var dx=b[0]-a[0],dy=b[1]-a[1],l=dx*dx+dy*dy,t=l?((px-a[0])*dx+(py-a[1])*dy)/l:0;t=Math.max(0,Math.min(1,t));
    var x=a[0]+t*dx-px,y=a[1]+t*dy-py;return Math.sqrt(x*x+y*y);}
  function cr(a,b,c,d){function o(p,q,r){return (q[0]-p[0])*(r[1]-p[1])-(q[1]-p[1])*(r[0]-p[0]);}
    return o(a,b,c)*o(a,b,d)<0&&o(c,d,a)*o(c,d,b)<0;}
  function crosses(A,B){for(var i=0;i<A.length-1;i++)for(var j=0;j<B.length-1;j++)if(cr(A[i],A[i+1],B[j],B[j+1]))return true;return false;}
  var nodes=[].map.call(svg.querySelectorAll('g[data-id]'),function(g){var m=g.transform.baseVal.consolidate().matrix,r=g.querySelector('rect');
    return {id:g.getAttribute('data-id'),runner:g.classList.contains('runnerbox'),x0:m.e,y0:m.f,x1:m.e+(+r.getAttribute('width')),y1:m.f+(+r.getAttribute('height'))};});
  var caps=[].map.call(svg.querySelectorAll('.glabel'),function(t){var b=t.getBBox();return {t:txt(t),x0:b.x,y0:b.y,x1:b.x+b.width,y1:b.y+b.height};});
  var lbls=[].filter.call(svg.querySelectorAll('.elbg'),function(r){return !r.classList.contains('rwlbl');}).map(function(r){var b=r.getBBox();return {x0:b.x,y0:b.y,x1:b.x+b.width,y1:b.y+b.height};});
  var flow=[].filter.call(svg.querySelectorAll('.edge'),function(e){return !e.classList.contains('rwedge');}).map(function(e){
    return {el:e,p:pts(e,2),line:e.tagName==='line',entry:e.classList.contains('entry'),arc:e.tagName==='path'&&!e.classList.contains('entry')};});
  var seen={};
  function hit(from,kind,what){var k=from+'|'+kind+'|'+what;if(!seen[k]){seen[k]=1;o.rwEdgeHits.push({from:from,kind:kind,what:what});}}
  rws.forEach(function(p){
    var from=p.getAttribute('data-from'),P=pts(p,2);
    o.rwEdges.push({from:from,cls:p.getAttribute('class'),d:p.getAttribute('d')});
    P.forEach(function(q){
      nodes.forEach(function(n){if(n.id===from||n.runner)return;if(q[0]>n.x0+1&&q[0]<n.x1-1&&q[1]>n.y0+1&&q[1]<n.y1-1)hit(from,'node',n.id);});
      caps.forEach(function(c){if(q[0]>c.x0&&q[0]<c.x1&&q[1]>c.y0&&q[1]<c.y1)hit(from,'caption',c.t);});
      lbls.forEach(function(c,i){if(q[0]>c.x0&&q[0]<c.x1&&q[1]>c.y0&&q[1]<c.y1)hit(from,'label','elbg#'+i);});
    });
    flow.forEach(function(f){
      var run=0,best=0;
      P.forEach(function(q){var m=1e9;for(var i=0;i<f.p.length-1;i++){m=Math.min(m,dseg(q[0],q[1],f.p[i],f.p[i+1]));if(m<3)break;}
        if(m<3){run++;best=Math.max(best,run);}else run=0;});
      var w=f.el.getAttribute('class').replace('edge ','');
      if((best-1)*2>=6)hit(from,'collinear',f.el.tagName+' '+w);
      if(crosses(P,f.p)){if(f.arc)hit(from,'arc',f.el.tagName+' '+w);else o.rwCross++;if(!f.arc||f.entry)hit(from,'cross',f.el.tagName+' '+w);}
    });
  });
  o.rwRoute={};rws.forEach(function(p){o.rwRoute[p.getAttribute('data-from')]=p.getAttribute('data-route');});
  var marks=[].slice.call(svg.querySelectorAll('g.rwmark'));
  marks.forEach(function(g){o.rwRoute[g.getAttribute('data-from')]='mark';});
  o.rwMarks=marks.map(function(g){return {from:g.getAttribute('data-from'),text:txt(g.querySelector('text')),tl:g.querySelector('text').getComputedTextLength(),w:+g.querySelector('rect').getAttribute('width')};});
  var rbx=svg.querySelector('g.runnerbox');var rn=rbx&&rbx.getAttribute('data-rw-none');o.rwNone=rn?rn.split(','):[];
  function rectHit(from,kind,b,self){
    nodes.forEach(function(n){if(b.x0<n.x1&&b.x1>n.x0&&b.y0<n.y1&&b.y1>n.y0)hit(from,kind,'node '+n.id);});
    caps.forEach(function(c){if(b.x0<c.x1&&b.x1>c.x0&&b.y0<c.y1&&b.y1>c.y0)hit(from,kind,'caption '+c.t);});
    lbls.forEach(function(c,i){if(b.x0<c.x1&&b.x1>c.x0&&b.y0<c.y1&&b.y1>c.y0)hit(from,kind,'label elbg#'+i);});
    flow.forEach(function(f,i){if(f.p.some(function(q){return q[0]>b.x0&&q[0]<b.x1&&q[1]>b.y0&&q[1]<b.y1;}))hit(from,kind,'flow '+i);});
  }
  var rl=[].slice.call(svg.querySelectorAll('.rwlbl')),rwid=0;
  rl.forEach(function(r){var bb=r.getBBox();rectHit('count#'+(rwid++),'count',{x0:bb.x,y0:bb.y,x1:bb.x+bb.width,y1:bb.y+bb.height});});
  marks.forEach(function(g){var bb=g.querySelector('rect').getBBox(),from=g.getAttribute('data-from'),b={x0:bb.x,y0:bb.y,x1:bb.x+bb.width,y1:bb.y+bb.height};
    var me=nodes.filter(function(n){return n.id===from;})[0];
    if(me){if(b.x0<me.x0+1||b.x1>me.x1-1||b.y0<me.y0+1||b.y1>me.y1-1)hit(from,'mark','outside own box');
      [].forEach.call(svg.querySelectorAll('g[data-id="'+from+'"] text,g[data-id="'+from+'"] .hbadge'),function(e){var t=e.getBBox(),x0=me.x0+t.x,y0=me.y0+t.y;
        if(b.x0<x0+t.width&&b.x1>x0&&b.y0<y0+t.height&&b.y1>y0)hit(from,'mark','own text');});}
    nodes.forEach(function(n){if(n.id!==from&&b.x0<n.x1&&b.x1>n.x0&&b.y0<n.y1&&b.y1>n.y0)hit(from,'mark','node '+n.id);});
    caps.forEach(function(c){if(b.x0<c.x1&&b.x1>c.x0&&b.y0<c.y1&&b.y1>c.y0)hit(from,'mark','caption '+c.t);});
    lbls.forEach(function(c,i){if(b.x0<c.x1&&b.x1>c.x0&&b.y0<c.y1&&b.y1>c.y0)hit(from,'mark','label elbg#'+i);});
    flow.forEach(function(f,i){if(f.p.some(function(q){return q[0]>b.x0&&q[0]<b.x1&&q[1]>b.y0&&q[1]<b.y1;}))hit(from,'mark','flow '+i);});});
}
function collect(){
  var ck=%CLICK%,rr=document.querySelectorAll('#t-prob tbody tr');if(ck>=0&&rr[ck])rr[ck].click();
  var o={errors:window.__errs||[]};
  o.flow={};[].forEach.call(document.querySelectorAll('#flowwrap svg g[class^=n-]'),function(g){
    o.flow[g.querySelector('title').textContent.split(' ')[0]]=g.getAttribute('class').slice(2);});
  o.gframes=[].map.call(document.querySelectorAll('#flowwrap .gframe'),function(r){return r.getAttribute('class');});
  o.header=txt(document.getElementById('hdr'));
  o.cards={};[].forEach.call(document.querySelectorAll('#hdr .card'),function(c){o.cards[txt(c.querySelector('.cl'))]=txt(c);});
  o.cardcols={};[].forEach.call(document.querySelectorAll('#hdr .card .trio'),function(t){var cl=t.parentNode.querySelector('.cl');if(!cl)return;
    var m=o.cardcols[txt(cl)]={};[].forEach.call(t.children,function(d){var l=d.querySelector('.cl'),v=d.querySelector('.cv');if(l&&v)m[txt(l)]=txt(v);});});
  o.tables={};
  ['t-sub','t-vc','t-vp','t-prob','t-ag','t-st'].forEach(function(id){
    var t=document.getElementById(id);o.tables[id]=[].map.call(t.querySelectorAll('tbody tr'),function(r){
      return {cls:r.className,cells:[].map.call(r.children,function(c){return txt(c);})};});
    var w=t.querySelector('.tw');o.tables[id+'_scroll']=w?{sh:w.scrollHeight,ch:w.clientHeight,oy:getComputedStyle(w).overflowY}:null;
    o.tables[id+'_text']=txt(t);});
  var dgs=document.getElementById('dg-snap');o.dgSnap=dgs?{cls:dgs.className,text:txt(dgs)}:null;
  var dg=document.getElementById('dg');o.dg={cls:dg.className,text:txt(dg),svg:!!dg.querySelector('svg'),
    maxH:dg.style.maxHeight,svgTop:!dg.querySelector('svg')?null:Math.round(dg.querySelector('svg').getBoundingClientRect().top-dg.getBoundingClientRect().top+dg.scrollTop),
    bugTop:(function(){var b=dg.querySelector('svg g.n-bug'),v=dg.querySelector('svg');return b?Math.round(b.getBoundingClientRect().top-v.getBoundingClientRect().top):null;})(),
    nodes:dg.querySelectorAll('svg g.n-bug,svg g.n-hyp,svg g.n-exp').length,
    kinds:[].map.call(dg.querySelectorAll('svg g[class^=n-]'),function(g){return g.getAttribute('class').split(' ')[0];})};
  o.banner=[].map.call(document.querySelectorAll('.banner'),txt);
  o.bannerLines=document.querySelectorAll('#drift .dline').length;
  o.cardCls={};[].forEach.call(document.querySelectorAll('#hdr .card'),function(c){o.cardCls[txt(c.querySelector('.cl'))]=c.className;});
  o.dgTitled=dg.querySelectorAll('svg text title').length;
  o.dgExpSub=[].map.call(dg.querySelectorAll('svg g.n-exp text.dgsub'),function(t){return t.firstChild?t.firstChild.nodeValue:'';});
  o.bodyH=document.body.scrollHeight;
  var rb=document.querySelector('#flowwrap svg g.runnerbox');
  o.runnerBox=rb?txt(rb):null;o.runnerTitle=rb?rb.querySelector('title').textContent:null;
  o.runnerActive=rb?rb.querySelector('rect').getAttribute('class')==='rw-active':false;
  o.infraDom={banner:[].map.call(document.querySelectorAll('#hdr .banner.infra'),function(b){return {text:txt(b),cls:b.className,fits:b.scrollWidth<=b.clientWidth+1&&b.getBoundingClientRect().right<=document.documentElement.clientWidth};}),
    rwInfra:!!document.querySelector('#flowwrap svg g.runnerbox rect.rw-infra'),
    nodeInfra:[].map.call(document.querySelectorAll('#flowwrap svg g.n-infra'),function(g){return {id:g.getAttribute('data-id'),title:g.querySelector('title').textContent};}),
    prog:[].map.call(document.querySelectorAll('#hdr .item.prog-stall,#hdr .item.prog-warn'),function(i){var r=i.getBoundingClientRect(),p=i.parentNode.getBoundingClientRect();return {cls:i.className,text:txt(i),title:i.title,inside:r.left>=p.left-1&&r.right<=p.right+1};})};
  o.runnerRows=[].map.call(document.querySelectorAll('#runnerwork tr'),function(r){return [].map.call(r.querySelectorAll('td'),txt);}).filter(function(c){return c.length;});
  o.runnerOverlap=[];
  if(rb){var br=rb.getBoundingClientRect();
    [].forEach.call(document.querySelectorAll('#flowwrap svg g[class^=n-],#flowwrap svg .elbg'),function(e){if(e===rb)return;var r=e.getBoundingClientRect();
      if(r.left<br.right&&r.right>br.left&&r.top<br.bottom&&r.bottom>br.top)o.runnerOverlap.push(e.getAttribute('class')+' '+txt(e));});
    var d=document.getElementById('runnerwork'),was=d.open;rb.dispatchEvent(new MouseEvent('click'));o.runnerClickToggled=d.open!==was;}
  o.stTiles=txt(document.getElementById('st-tiles'));
  o.legend=txt(document.querySelector('#flowwrap .legend')||document.body);
  var vp=document.getElementById('vpies');o.pies={present:!!vp,sibling:vp&&vp.nextElementSibling?vp.nextElementSibling.tagName+':'+txt(vp.nextElementSibling):null,prev:vp&&vp.previousElementSibling?vp.previousElementSibling.tagName+':'+txt(vp.previousElementSibling):null};
  var sct=document.querySelector('#scopechg table'),scf=document.getElementById('scopechg-fold');
  if(!sct)o.scopechg=null;else{var scw=0,scr=sct.querySelector('tbody tr'),sctw=sct.getBoundingClientRect().width;
    [].forEach.call(scr.querySelectorAll('td.sclong'),function(c){scw+=c.getBoundingClientRect().width;});
    o.scopechg={share:sctw?scw/sctw:0,tableW:sctw,docScrollW:document.documentElement.scrollWidth,vw:window.innerWidth,open:!!(scf&&scf.open),
      lh:parseFloat(getComputedStyle(scr.querySelector('td.sclong')).lineHeight)||parseFloat(getComputedStyle(scr.querySelector('td.sclong')).fontSize)*1.2,
      rowH:[].map.call(sct.querySelectorAll('tbody tr'),function(r){return r.getBoundingClientRect().height;})};}
  if(vp)[].forEach.call(vp.querySelectorAll('.pie'),function(b){var sl=[].map.call(b.querySelectorAll('path'),function(p){return {fill:p.getAttribute('fill'),title:p.querySelector('title').textContent};}),c=b.querySelector('circle');
    o.pies[b.getAttribute('data-pie')]={grey:b.dataset.grey==='1',caption:txt(b.querySelector('.pie-cap')),title:b.querySelector('svg>title').textContent,slices:sl,disc:c?c.getAttribute('fill'):null,svgCount:b.querySelectorAll('svg').length,svgW:b.querySelector('svg').getAttribute('width'),nums:[].map.call(b.querySelectorAll('text.pie-n'),function(t){var q=t.getBBox(),h=b.querySelector('.pie-hole'),hc=h?{x:+h.getAttribute('cx'),y:+h.getAttribute('cy'),r:+h.getAttribute('r')}:null;return {cls:t.getAttribute('class').replace('pie-n ',''),text:t.firstChild.textContent,fill:getComputedStyle(t).fill,inside:!!hc&&[[q.x,q.y],[q.x+q.width,q.y],[q.x,q.y+q.height],[q.x+q.width,q.y+q.height]].every(function(c){return Math.hypot(c[0]-hc.x,c[1]-hc.y)<=hc.r;})};})};});
  o.vlegend=txt(document.getElementById('leg-vc'));
  var fw=document.getElementById('flowwrap'),fs=fw&&fw.querySelector('svg');
  o.flowFit=fs?{svgW:fs.getBoundingClientRect().width,clientW:fw.clientWidth,scrollW:fw.scrollWidth,docScrollW:document.documentElement.scrollWidth,vw:window.innerWidth}:null;
  var st=document.getElementById('t-sub');o.subSeqH=[].map.call(st.querySelectorAll('tbody td:nth-child(1),tbody td:nth-child(2)'),function(c){var rg=document.createRange();rg.selectNodeContents(c);return {t:txt(c),h:rg.getBoundingClientRect().height,lh:parseFloat(getComputedStyle(c).lineHeight)||0,fs:parseFloat(getComputedStyle(c).fontSize)};});
  o.nowTags=[].map.call(document.querySelectorAll('#flowwrap svg text.curtag'),function(t){var b=t.getBBox(),g=t.parentNode,m=g.transform.baseVal.consolidate().matrix;
    return {t:txt(t),x0:b.x+m.e,y0:b.y+m.f,x1:b.x+b.width+m.e,y1:b.y+b.height+m.f};});
  o.edgeEnds=[].map.call(document.querySelectorAll('#flowwrap svg .edge'),function(e){var L=e.getTotalLength?e.getTotalLength():0,q=e.getPointAtLength(L),pp=[];for(var s=0;s<=L;s+=3){var u=e.getPointAtLength(s);pp.push([u.x,u.y]);}return {end:[q.x,q.y],edgePts:pp};});
  o.origLabels=[].map.call(document.querySelectorAll('#flowwrap svg g[data-id]'),function(g){var t=g.querySelector('text.orig'),r=g.querySelector('rect');if(!t)return null;
    var m=g.transform.baseVal.consolidate().matrix,b=t.getBBox(),rb=r.getBBox();return {id:g.getAttribute('data-id'),t:txt(t),off:g.getAttribute('data-off-route')==='1',x0:b.x+m.e,y0:b.y+m.f,x1:b.x+b.width+m.e,y1:b.y+b.height+m.f,
      bx0:rb.x+m.e,by0:rb.y+m.f,bx1:rb.x+rb.width+m.e,by1:rb.y+rb.height+m.f,title:txt(g.querySelector('title'))};}).filter(Boolean);
  var bb=function(e){var r=e.getBoundingClientRect();return {x0:r.left,y0:r.top,x1:r.right,y1:r.bottom};};  // client coordinates (one space for text and pills)
  o.origObst=[].map.call(document.querySelectorAll('#flowwrap svg .hbadge,#flowwrap svg text.curtag,#flowwrap svg g.rwmark'),function(e){var b=bb(e);b.c=e.getAttribute('class');return b;});
  o.origBoxes=o.origLabels.map(function(a){var b=bb(document.querySelector('#flowwrap svg g[data-id="'+a.id+'"] text.orig'));b.id=a.id;return b;});
  var lsec=document.getElementById('s-llm'),lbox=document.getElementById('llm');
  o.llm=lsec?{shown:getComputedStyle(lsec).display!='none'&&lsec.offsetHeight>0,top:Math.round(lsec.getBoundingClientRect().top+window.scrollY),
    id:txt(document.querySelector('#llm .llmid')||document.createElement('i')),
    cards:(function(){var m={};[].forEach.call(document.querySelectorAll('#llm .card.sm'),function(c){var l=c.querySelector('.cl'),v=c.querySelector('.cv');m[l?txt(l):'']=v?txt(v):'';});return m;})(),
    panes:[].map.call(document.querySelectorAll('#llm .llmpane'),function(p){var r=p.getBoundingClientRect(),m={},hd=p.querySelector('.llmid');
      [].forEach.call(p.querySelectorAll('.card.sm'),function(c){var l=c.querySelector('.cl'),v=c.querySelector('.cv');
        if(v){v=v.cloneNode(true);[].forEach.call(v.querySelectorAll('small'),function(s){s.remove();});}  /* card value without its sub-line */
        m[l?txt(l):'']=v?txt(v):'';});
      return {head:hd?txt(hd):'',top:Math.round(r.top+window.scrollY),left:Math.round(r.left),w:Math.round(r.width),h:Math.round(r.height),cards:m};}),
    th:[].map.call(document.querySelectorAll('#llm th'),txt),
    chips:document.querySelectorAll('#llm tbody .llmchip').length,
    trows:[].map.call(document.querySelectorAll('#llm tbody tr'),function(tr){var td=tr.querySelectorAll('td'),ch=td[1]&&td[1].querySelector('.llmchip'),
      mt=td[1]?txt(td[1]):'';if(ch){mt=mt.slice(txt(ch).length).trim();}
      return [td[0]?txt(td[0]):'',(ch?ch.className.replace('llmchip','').trim():'')+' '+mt,td[2]?txt(td[2]):''];}),
    rows:document.querySelectorAll('#llm tbody tr').length,
    note:txt(document.querySelector('#llm .empty')||document.createElement('i'))}:null;
  rwProbe(o);
  return o;}
setTimeout(function(){fetch('http://127.0.0.1:%PORT%/r',{method:'POST',mode:'no-cors',body:JSON.stringify(collect())});},300);
})();
</script>
"""


# Opt-in: env LAIATH_HEADLESS_SHOT = dir of a headless-screenshot helper (shot.py, local_state_seed.json); unset -> its
# tests skip. The Chrome seed is HM_CHROME_SEED, else that dir's seed, else a scratch file under the checkout tmp.
_SHOT_DIR = os.environ.get('LAIATH_HEADLESS_SHOT')
CHROME_SEED = Path(os.environ.get('HM_CHROME_SEED') or (Path(_SHOT_DIR) / 'local_state_seed.json' if _SHOT_DIR else
                   Path(__file__).resolve().parents[4] / '.laiath' / 'tmp' / 'chrome_seed' / 'local_state_seed.json'))


def _seed_chrome_profile(prof):
    """Write the cached password_manager section into prof/Local State so Chrome skips its blank-Windows-password
    LogonUser check (each check is a Security 4625 failed logon). Returns True when seeded. No usable seed: on Windows
    returns False and the caller must not launch Chrome (HG-050); elsewhere returns True (no logon check exists)."""
    seeds = [CHROME_SEED]
    if sys.platform == 'win32':
        seeds.append(Path.home() / '.claude' / 'skills' / 'chrome-headless-shot' / 'local_state_seed.json')
    for seed in seeds:
        try:
            pm = json.loads(seed.read_text(encoding='utf-8')).get('password_manager')
            if isinstance(pm, dict) and 'os_password_blank' in pm:
                os.makedirs(prof, exist_ok=True)
                Path(prof, 'Local State').write_text(json.dumps({'password_manager': pm}), encoding='utf-8')
                return True
        except (OSError, ValueError, AttributeError):
            pass
    print(f'dom_probe: no Chrome seed at {CHROME_SEED}; not launching Chrome unseeded', file=sys.stderr)
    return sys.platform != 'win32'


def _save_chrome_seed(prof):
    """Copy the profile's password_manager section back into the seed when it has os_password_blank and differs."""
    try:
        pm = json.loads(Path(prof, 'Local State').read_text(encoding='utf-8')).get('password_manager')
        if not (isinstance(pm, dict) and 'os_password_blank' in pm):
            return
        try:
            old = json.loads(CHROME_SEED.read_text(encoding='utf-8')).get('password_manager')
        except (OSError, ValueError, AttributeError):
            old = None
        if old != pm:
            CHROME_SEED.parent.mkdir(parents=True, exist_ok=True)
            tmp = CHROME_SEED.with_name(CHROME_SEED.name + f'.{os.getpid()}.tmp')
            tmp.write_text(json.dumps({'password_manager': pm}), encoding='utf-8')
            os.replace(tmp, CHROME_SEED)  # atomic: a reader never sees a half-written seed
    except (OSError, ValueError, AttributeError):
        pass


def dom_probe(snapshot, workdir, width=1600, timeout=90, click_row=-1, page_edit=None):
    """Render the page with the snapshot embedded in real Chrome (--headless=new, fresh profile) and return the
    DOM facts PROBE_JS posts back (flow node classes, table rows, scroll metrics, ...)."""
    import subprocess
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    workdir = Path(workdir).resolve()  # Chrome renders nothing for a relative --user-data-dir / --screenshot
    workdir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SERVER.parent))
    import render_static
    page = render_static.render_snapshot(snapshot)
    if page_edit:
        page = page_edit(page)
    got = {}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            got['r'] = json.loads(self.rfile.read(int(self.headers.get('Content-Length') or 0)).decode('utf-8'))
            self.send_response(200)
            self.end_headers()

    srv = HTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    errs_js = '<script>window.__errs=[];window.onerror=function(m){window.__errs.push(String(m));};</script>'
    page = page.replace('<head>', '<head>' + errs_js, 1) if '<head>' in page else errs_js + page
    html = page.replace('</body>', PROBE_JS.replace('%PORT%', str(srv.server_address[1])).replace('%CLICK%', str(int(click_row))) + '</body>')
    f = workdir / 'probe.html'
    f.write_text(html, encoding='utf-8')
    try:
        for attempt in range(2):  # Chrome sometimes never POSTs: retry once with a fresh profile
            prof = os.path.normpath(str(workdir / f'prof_{int(time.time() * 1000)}_{attempt}'))
            if not _seed_chrome_profile(prof):  # HG-050: never launch Chrome unseeded on Windows
                break
            proc = subprocess.Popen([str(CHROME), '--headless=new', '--disable-gpu', '--no-sandbox', f'--user-data-dir={prof}',
                                     f'--window-size={width},2400', '--virtual-time-budget=8000',
                                     '--screenshot=' + os.path.normpath(str(workdir / 'probe.png')), f.resolve().as_uri()],
                                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                proc.communicate(timeout=timeout)
            except subprocess.TimeoutExpired:  # kill the whole Chrome tree, then retry with a fresh profile
                subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)], capture_output=True)
                proc.communicate()
            finally:
                _save_chrome_seed(prof)
            for _ in range(20):
                if 'r' in got:
                    break
                time.sleep(0.5)
            shutil.rmtree(prof, ignore_errors=True)
            if 'r' in got:
                break
    finally:
        srv.shutdown()
    return got.get('r')
