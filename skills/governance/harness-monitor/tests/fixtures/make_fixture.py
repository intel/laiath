"""Deterministic fake harness-test workspace for harness-monitor tests (stdlib only).

build(out, scenario, now) -> dict of written paths. CLI: --out D --scenario debugging|finished [--now EPOCH].
Record shapes copied from LAIATH skills/governance/harness-run-analysis/tests/fixture_dump.py.
"""
import argparse
import datetime
import json
import os
import re
import time
from pathlib import Path

SID = '11111111-2222-3333-4444-555555555555'
TASK = '09-99-demo'
PROJ = '-work-laiath'


def _iso(t):
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.000Z')


def _asst(t, mid, content, inp=100, cr=0, cc=0, model='claude-opus'):
    return {'type': 'assistant', 'timestamp': _iso(t),
            'message': {'id': mid, 'model': model, 'content': content,
                        'usage': {'input_tokens': inp, 'cache_read_input_tokens': cr,
                                  'cache_creation_input_tokens': cc}}}


def _user(t, text, pid=None):
    r = {'type': 'user', 'timestamp': _iso(t), 'message': {'content': [{'type': 'text', 'text': text}]}}
    if pid:
        r['promptId'] = pid
    return r


def _result(t, tid, text, err=False):
    return {'type': 'user', 'timestamp': _iso(t),
            'message': {'content': [{'type': 'tool_result', 'tool_use_id': tid, 'content': text,
                                     'is_error': err}]}}


def record_call(mode, verdict, sha='abc1234def5678'):
    """A check_verdict.py record Bash tool call (name, input) for a check agent's tool list."""
    return ('Bash', dict(command=f'python .laiath/scripts/check_verdict.py record .laiath/tasks/09-99-demo '
                                 f'--mode {mode} --sha {sha} --verdict {verdict}'))


def tool_result_text(name, inp):
    """What the CLI prints for a record call (plan C2), 'ok' for any other tool."""
    cmd = (inp or {}).get('command', '') if name == 'Bash' else ''
    m = re.search(r'check_verdict\.py record.*--mode (\S+) --sha (\S+) --verdict (\S+)', cmd)
    return f'VERDICT-RECORDED {m.group(1)} {m.group(2)[:12]} {m.group(3)}' if m else 'ok'


def _tu(tid, name, **inp):
    return {'type': 'tool_use', 'id': tid, 'name': name, 'input': inp}


def _jl(recs):
    return ''.join(json.dumps(r, sort_keys=True) + '\n' for r in recs)


def _write(p, text, mtime=None):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding='utf-8', newline='')
    if mtime is not None:
        os.utime(p, (mtime, mtime))


def _wjson(p, obj, mtime=None):
    _write(p, json.dumps(obj, sort_keys=True, indent=1) + '\n', mtime)


def _agents(scenario):
    """List of (aid, type, prompt, tool_uses, handback_text or None, ended?)."""
    A = []
    A.append(('aplan1', 'plan', 'Level 1 design for 09-99-demo', [('Write', dict(file_path='plan.md'))],
              'plan done'))
    A.append(('arteam1', 'red-team', 'Red-team the testset', [('Read', dict(file_path='validation-testset.yaml'))],
              'RT-DISPOSE C01'))
    A.append(('aplan2', 'plan', 'L2-RT dispose findings', [('Edit', dict(file_path='plan.md'))], 'disposed'))
    A.append(('ares1', 'research', 'Level-2 fact card 1', [('Grep', dict(pattern='foo'))], 'card 1'))
    A.append(('ares2', 'research', 'Level-2 fact card 2', [('Grep', dict(pattern='bar'))], 'card 2'))
    A.append(('aplan3', 'plan', 'Level-2 plan: fold facts', [('Edit', dict(file_path='plan.md'))], 'folded'))
    A.append(('aimpl1', 'implement', 'SUBTASK: t3\nWP-BRIEF: .laiath/tasks/09-99-demo/wp/WP1.md',
              [('Read', dict(file_path='a.rs')), ('Edit', dict(file_path='a.rs'))], 'WP1 done'))
    A.append(('aimpl2', 'implement', 'WP-BRIEF: .laiath/tasks/09-99-demo/wp/WP2.md',
              [('Edit', dict(file_path='b.rs'))], 'WP2 done'))
    A.append(('achk1', 'check', 'CHECK-MODE: review abc123',
              [('Read', dict(file_path='a.rs')), record_call('review', 'not_clear')], 'FINDING: see wp/FIX1.md'))
    A.append(('aimpl3', 'implement', 'WP-BRIEF: .laiath/tasks/09-99-demo/wp/FIX1.md',
              [('Edit', dict(file_path='a.rs'))], 'FIX1 done'))
    A.append(('achk2', 'check', 'CHECK-MODE: review abc124',
              [('Read', dict(file_path='a.rs')), record_call('review', 'clear')], 'GATE-REVIEW-CLEAR abc1240'))
    A.append(('arun1', 'runner', 'run smoke',
              [('Bash', dict(command='python validation_status.py run .laiath/tasks/09-99-demo --tier smoke'))],
              'smoke ok'))
    A.append(('adbg1', 'debug', 'debug C02 failure',
              [('Bash', dict(command='cargo test'))],
              'Observed: wrong output\nRoot cause: off-by-one in loop\n### Fix Applied\n- fixed index\n'
              'Verdict: fixed\nNEXT: run C02'))
    if scenario == 'debugging':
        A.append(('adbg2', 'debug', 'debug C04 failure',
                  [('Bash', dict(command='ls')), ('Write', dict(file_path='.laiath/tasks/09-99-demo/debug-graph.json'))],
                  None))
    else:
        A.append(('achk3', 'check', 'CHECK-MODE: gate', [('Read', dict(file_path='status.json')), record_call('gate', 'clear')],
                  'VALIDATION_FINISH'))
    return A


def seed_committed_pass(task_dir):
    """C-COMMIT: make every committed case a fresh PASS, so Smoke / Full backed by it stay `done`."""
    p = Path(task_dir) / 'validation-status.json'
    st = json.loads(p.read_text(encoding='utf-8'))
    for e in st['taxonomy']['g']['s']:
        e['state'], e['last_outcome'] = 'fresh', 'PASS'
    p.write_text(json.dumps(st), encoding='utf-8')


def build(out, scenario, now):
    out = Path(out)
    now = float(now)
    start = now - 3600.0
    paths = {}
    proj = out / 'home' / '.claude' / 'projects' / PROJ
    sub = proj / SID / 'subagents'

    # ---- agents: 120 s apart, each lasting 100 s
    ags = _agents(scenario)
    main = [_user(start, 'start harness test', 'pm0')]
    events = []
    first_impl_start = None
    for i, (aid, typ, prompt, tools, handback) in enumerate(ags):
        t0 = start + 60 + 120 * i
        if typ == 'implement' and first_impl_start is None:
            first_impl_start = t0
        pid = f'p{i + 1}'
        recs = [_user(t0, prompt, pid)]
        uses = [_tu(f'{aid}_t{n}', nm, **inp) for n, (nm, inp) in enumerate(tools)]
        recs.append(_asst(t0 + 10, f'm_{aid}_1', uses, cc=1000))
        for n, u in enumerate(uses):
            recs.append(_result(t0 + 20 + n, u['id'], tool_result_text(tools[n][0], tools[n][1])))
        end = t0 + 100
        if handback is not None:
            recs.append(_asst(end, f'm_{aid}_2',
                              [_tu(f'{aid}_hb', 'SubagentHandback', message=handback)]))
            mtime = end
        else:
            mtime = now
        f = sub / f'agent-{aid}.jsonl'
        _write(f, _jl(recs), mtime)
        _wjson(sub / f'agent-{aid}.meta.json', {'agentType': typ, 'description': prompt.splitlines()[-1][:60]},
               mtime)
        paths[f'agent_{aid}'] = f
        main.append(_asst(t0 - 5, f'mm{i}', [_tu(f'tu_main_{aid}', 'Agent', subagent_type=typ,
                                                  prompt=prompt)], cc=500))
        events.append(dict(event='api_request', attributes={
            'event.timestamp': _iso(t0 + 10), 'prompt.id': pid, 'cost_usd': round(0.5 + 0.25 * (i % 4), 2),
            'input_tokens': 100, 'output_tokens': 10, 'cache_read_tokens': 0, 'cache_creation_tokens': 1000,
            'model': 'claude-opus', 'duration_ms': 1500, 'session.id': SID, 'query_source': 'agent:custom'}))
        events.append(dict(event='api_response_body', attributes={
            'event.timestamp': _iso(t0 + 10), 'prompt.id': pid, 'message.id': f'm_{aid}_1'}))
    if scenario == 'finished':  # MAIN closes the task (flow `finish` node detector)
        main.append(_asst(start + 50 + 120 * len(ags), 'mm_fin',
                          [_tu('tu_main_fin', 'Bash', command='python .laiath/scripts/task.py finish')]))
    main.append(_user(start + 60 + 120 * len(ags), 'end'))
    mainf = proj / f'{SID}.jsonl'
    _write(mainf, _jl(main), now if scenario == 'debugging' else start + 60 + 120 * len(ags))
    paths['main'] = mainf

    for n, qs in enumerate(('generate_session_title', 'quota', 'haiku_summary')):
        events.append(dict(event='api_request', attributes={
            'event.timestamp': _iso(start + 30 + n), 'prompt.id': f'aux{n}', 'cost_usd': 0.01,
            'input_tokens': 10, 'output_tokens': 5, 'cache_read_tokens': 0, 'cache_creation_tokens': 0,
            'model': 'claude-haiku', 'duration_ms': 300, 'session.id': SID, 'query_source': qs}))
    evf = out / 'home' / '.claude' / 'telemetry_local' / 'events.ndjson'
    _write(evf, ''.join(json.dumps(e, sort_keys=True) + '\n' for e in events))
    paths['events'] = evf

    # ---- subtasks ledger (>=12 items; one mid-run; 3 agent_calls key forms)
    items = {}
    for n in range(1, 14):
        created = start + 10 if n != 9 else first_impl_start + 30
        it = dict(id=f't{n}', title=f'subtask {n}', parent=None, depends_on=[], owner='implement',
                  kind='wp', status='completed' if n < 12 else 'pending', inputs=[], outputs=[],
                  pass_criteria=[], evidence=None, note=None, brief=f'wp/WP{n}.md', est_calls=10,
                  actual_calls=8 if n < 12 else None, agent_calls={}, split_from=None,
                  created_at=_iso(created), started_at=_iso(created + 5) if n < 12 else None,
                  ended_at=_iso(created + 60) if n < 12 else None, updated_at=_iso(created + 60))
        items[f't{n}'] = it
    items['t3']['agent_calls'] = {'aimpl1': 8}
    items['t4']['agent_calls'] = {'agent-aimpl2': 6}
    items['t5']['agent_calls'] = {'agent-aimpl3.jsonl': 4}
    if scenario == 'debugging':  # one subtask still running (t11: started, not ended)
        items['t11'].update(status='in_progress', ended_at=None, actual_calls=None)
    sf = out / 'home' / '.claude' / 'harness_resolve' / 'subtasks_123.json'
    _wjson(sf, dict(schema='laiath.subtasks/v1', next_id=14, items=items))
    paths['subtasks'] = sf

    # ---- task dir
    td = out / 'laiath' / '.laiath' / 'tasks' / TASK
    _write(out / 'laiath' / '.laiath' / '.current-task', f'.laiath/tasks/{TASK}\n')
    _wjson(td / 'task.json', dict(id=TASK, title='Demo task', status='in_progress', type='FE',
                                        createdTs='2026-10-14T00:00:00Z'))  # pre-scope-stage task: scope-legacy (RT-44)
    cases = []
    for n in range(1, 7):
        c = dict(id=f'C0{n}', title=f'case {n}', kind=('ult', 'bench', 'e2e')[(n - 1) % 3],
                 tier='smoke' if n <= 3 else 'full', machine='local' if n <= 2 else 'gpu',
                 new=n in (3, 5), run=dict(cmd=f'echo case {n}'))
        cases.append(c)
    _write(td / 'validation-testset.yaml',
           'schema: validation-testset/v1\ncases:\n' + ''.join(
               f'  - id: {c["id"]}\n    title: {c["title"]}\n    kind: {c["kind"]}\n    tier: {c["tier"]}\n'
               f'    machine: {c["machine"]}\n    new: {str(c["new"]).lower()}\n    run:\n'
               f'      cmd: {c["run"]["cmd"]}\n' for c in cases))
    outcomes = ['PASS', 'FAIL', 'PASS', 'INCONCLUSIVE', 'PASS', 'PASS']
    _wjson(td / 'validation-status.json', dict(
        schema='validation-status/v1', head_commit='abc124',
        taxonomy={'g': {'s': [dict(id=c['id'], state='fresh', last_outcome=outcomes[k], smoke=c['tier'] == 'smoke',
                                   machine_required=c['machine']) for k, c in enumerate(cases)]}},
        summary=dict(total_cases=6, gate_ready=False, gate_clear=(scenario == 'finished'))))
    runs = []
    seq = ['FAIL', 'PASS', 'INCONCLUSIVE', 'FAIL', 'PASS']
    for k, oc in enumerate(seq):
        runs.append(dict(case='C02', outcome=oc, commit='abc123', tier='smoke', machine='local',
                         duration_s=10 + k, tree='t', timestamp=_iso(start + 500 + 60 * k)))
    runs.append(dict(case='C02', outcome='PASS', commit='base000', tier='smoke', machine='local', duration_s=9,
                     tree='t', at_base=True, timestamp=_iso(start + 400)))
    runs.insert(0, dict(case='C01', outcome='PASS', commit='abc123', tier='smoke', machine='local',
                        duration_s=5, tree='t', timestamp=_iso(start + 300)))
    _write(td / 'validation-runs.jsonl', _jl(runs))
    _write(td / 'validation-pending.jsonl', _jl([
        dict(case='C03', outcome='PASS', commit='abc125', timestamp=_iso(start + 900)),
        dict(case='C04', outcome='FAIL', commit='abc125', timestamp=_iso(start + 950))]))
    _wjson(td / 'validation-status.verify.json', dict(schema='validation-status/v1', head_commit='abc125',
                                                      taxonomy={}, summary=dict(total_cases=6)))
    _wjson(td / 'debug-graph.json', dict(experiments=[
        dict(id='e1', command='run C02', status='done', raw_data_path='raw/e1.txt'),
        dict(id='e2', command='run C04', status='running'),
        dict(id='e3', command='run C05', status='pending')]))
    _write(td / 'check-findings.md', 'Scope: abc123\n\nFINDING F1: demo finding (see wp/FIX1.md)\n')
    if scenario == 'debugging':
        _wjson(td / '.validation-running.json', dict(case='C04', started_at=_iso(now - 120), pid=os.getpid(),
                                                     cmd='echo case 4'))
    paths['task_dir'] = td

    # ---- artifacts
    art = out / 'artifacts'
    _wjson(art / 'resolve_state.json', dict(resolve_start=start, before_sessions=[], base_sha='base000'))
    if scenario == 'finished':
        _wjson(art / 'resolve_meta.json', dict(stop_reason='completed', session_id=SID, base_sha='base000',
                                               returncode=0))
    paths['artifacts'] = art
    return {k: str(v) for k, v in sorted(paths.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--scenario', choices=('debugging', 'finished'), required=True)
    ap.add_argument('--now', type=float, default=None)
    a = ap.parse_args()
    p = build(Path(a.out), a.scenario, a.now if a.now is not None else time.time())
    print(json.dumps(p, indent=1))


if __name__ == '__main__':
    main()
