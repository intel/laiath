# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""L02/L03/L04/L06/L07/L15/L16: regression tests for the task-done-audit gaps (FIX1)."""
import importlib.util
import json
import os
import re
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NOW = 1_800_000_000.0
HM = ROOT / 'scripts'
REAL_DUMP = Path(os.environ.get('LAIATH_HARNESS_DUMP') or '.laiath/tmp/no-real-dump-set')

sys.path.insert(0, str(HM))
import collect  # noqa: E402
import flow_state  # noqa: E402

spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)


def _args(root, **kw):
    d = dict(home=root / 'home', laiath=root / 'laiath', artifacts=root / 'artifacts', dump=None, work=None,
             path_map=f'/work/laiath={root / "laiath"},/work/home={root / "home"}', now=NOW, issue=123, build=9,
             run_url='http://j/9', env='e', model='m', timeout_h='2', cost_limit='50')
    d.update(kw)
    return Namespace(**d)


def _ctx(root, scenario='debugging'):
    if not (root / 'home').exists():
        mf.build(root, scenario, NOW)
    return collect.load_ctx(_args(root))


def _flow():
    return json.loads((HM / 'flow.json').read_text(encoding='utf-8'))


def _append(path, recs):
    with open(path, 'a', encoding='utf-8') as f:
        for r in recs:
            f.write(json.dumps(r) + '\n')
    os.utime(path, (NOW, NOW))


def _ledger(root):
    p = root / 'home/.claude/harness_resolve/subtasks_123.json'
    return p, json.loads(p.read_text(encoding='utf-8'))


# ---- gap 1: added_mid_run with null started_at
def test_mid_run_falls_back_when_started_at_null(tmp_path):
    _ctx(tmp_path)
    p, d = _ledger(tmp_path)
    for it in d['items'].values():
        it['started_at'] = None
    p.write_text(json.dumps(d), encoding='utf-8')
    rows = collect.subtask_rows(collect.load_ctx(_args(tmp_path)))['rows']
    assert [r['id'] for r in rows if r['added_mid_run']] == ['t9']  # created after t1..t8 ended
    # no ended_at either -> falls back to earliest created_at / first implement agent, never raises
    for it in d['items'].values():
        it['ended_at'] = None
    p.write_text(json.dumps(d), encoding='utf-8')
    rows = collect.subtask_rows(collect.load_ctx(_args(tmp_path)))['rows']
    assert [r['id'] for r in rows if r['added_mid_run']] == ['t9']
    # WPs registered together (created_at 1 s apart, real ledgers) before any WP ended: not mid-run
    t1c = collect._its(d['items']['t1']['created_at'])
    for k in ('t2', 't3'):
        d['items'][k]['created_at'] = mf._iso(t1c + 1)
    p.write_text(json.dumps(d), encoding='utf-8')
    rows = collect.subtask_rows(collect.load_ctx(_args(tmp_path)))['rows']
    assert not {'t2', 't3'} & {r['id'] for r in rows if r['added_mid_run']}


# ---- gap 2: running agents join to subtask rows
def test_running_agent_marks_subtask_row_running(tmp_path):
    _ctx(tmp_path)
    p, d = _ledger(tmp_path)
    d['items']['t13']['owner'] = 'debug'  # C-OWNER: only a debug agent binds
    d['items']['t13']['agent_calls'] = {'adbg2': 1}  # adbg2 has no handback and a fresh mtime
    d['items']['t12']['status'] = 'pending'
    p.write_text(json.dumps(d), encoding='utf-8')
    rows = {r['id']: r for r in collect.subtask_rows(collect.load_ctx(_args(tmp_path)))['rows']}
    assert rows['t13']['running'] is True and rows['t13']['status'] == 'running'
    assert rows['t12']['running'] is False and rows['t12']['status'] == 'pending'
    assert rows['t3']['running'] is False and rows['t3']['status'] == 'completed'  # agent handed back


# ---- gap 3: an unanswered MAIN Bash call is running
def test_unanswered_main_bash_is_running(tmp_path):
    ctx = _ctx(tmp_path)
    fin = 'python .laiath/scripts/validation_status.py run .laiath/tasks/t --remaining'
    assert {n['id']: n['state'] for n in flow_state.compute(ctx, _flow())['flow']['nodes']}['full'] == 'idle'
    _append(ctx.layout['main_jsonl'], [mf._asst(NOW - 30, 'mm_fin', [mf._tu('tu_fin', 'Bash', command=fin)])])
    # K5: the sweep lights a tier only through a started case: the sweep's own marker (C04, a tier1 case, written after
    # the call) while it runs, a run record in its window once it has ended (the fixture marker predates the call)
    marker = ctx.task_dir / '.validation-running.json'
    marker.write_text(json.dumps(dict(case='C04', started_at=mf._iso(NOW - 25), pid=os.getpid(), cmd='echo case 4')),
                      encoding='utf-8')
    res = flow_state.compute(collect.load_ctx(_args(tmp_path)), _flow())
    assert {n['id']: n['state'] for n in res['flow']['nodes']}['full'] == 'running'
    assert 'main' in res['flow']['active_groups']
    _append(ctx.layout['main_jsonl'], [mf._result(NOW - 20, 'tu_fin', 'ok')])
    marker.unlink()
    _append(ctx.task_dir / 'validation-runs.jsonl', [dict(case='C04', outcome='PASS', commit='abc123', tier='full',
                                                          machine='gpu', duration_s=10, tree='t',
                                                          timestamp=mf._iso(NOW - 22))])
    mf.seed_committed_pass(ctx.task_dir)
    res = flow_state.compute(collect.load_ctx(_args(tmp_path)), _flow())
    assert {n['id']: n['state'] for n in res['flow']['nodes']}['full'] == 'done'


# ---- Finish is mechanical (CLAUDE.md): a MAIN `gh pr create` / `task.py finish` before any result gate is not Finish
def test_finish_needs_result_gate(tmp_path):
    ctx = _ctx(tmp_path)  # debugging: no result_review act
    cmds = ['git push -u origin b 2>&1 | tail -1 && gh pr create --base main --title "x" --body "y"',
            'python .laiath/scripts/task.py finish', 'echo "next: python .laiath/scripts/task.py finish"']
    _append(ctx.layout['main_jsonl'], [mf._asst(NOW - 40 + i, 'mm_f%d' % i, [mf._tu('tu_f%d' % i, 'Bash', command=c)])
                                       for i, c in enumerate(cmds)] + [mf._result(NOW - 30, 'tu_f%d' % i, 'ok') for i in range(3)])
    res = flow_state.compute(collect.load_ctx(_args(tmp_path)), _flow())
    st = {n['id']: (n['state'], n['runs']) for n in res['flow']['nodes']}
    assert st['result_review'] == ('idle', 0) and st['finish'] == ('idle', 0)


# ---- gap 4: header cost scoped to the main session id
def test_header_cost_ignores_other_sessions(tmp_path):
    ctx = _ctx(tmp_path)
    base = collect.header(ctx)
    ev = ctx.layout['events']
    other = dict(event='api_request', attributes={
        'event.timestamp': mf._iso(NOW - 100), 'prompt.id': 'zz', 'cost_usd': 7.5, 'input_tokens': 1,
        'output_tokens': 1, 'cache_read_tokens': 0, 'cache_creation_tokens': 0, 'model': 'x', 'duration_ms': 1,
        'session.id': '99999999-2222-3333-4444-555555555555', 'query_source': 'agent:custom'})
    with open(ev, 'a', encoding='utf-8') as f:
        f.write(json.dumps(other) + '\n')
    h = collect.header(collect.load_ctx(_args(tmp_path)))
    assert h['cost_usd'] == base['cost_usd'] and h['cost_usd_incl_aux'] == base['cost_usd_incl_aux']


# ---- gap 5: plan_review_fail
def _replace_in(path, a, b):
    t = Path(path).read_text(encoding='utf-8')
    assert a in t
    Path(path).write_text(t.replace(a, b), encoding='utf-8', newline='')
    os.utime(path, (NOW, NOW))


def test_plan_review_fail_counts_block_high_and_contract_wrong(tmp_path):
    ctx = _ctx(tmp_path)
    assert flow_state.compute(ctx, _flow())['counters']['plan_review_fail'] == 0  # L2-RT spawns are not failures
    _replace_in(mf_path(ctx, 'arteam1'), 'RT-DISPOSE C01', 'DEMAND e2e BLOCK RT-1 | x | basis: y')
    assert flow_state.compute(collect.load_ctx(_args(tmp_path)), _flow())['counters']['plan_review_fail'] == 1
    # MED-only red-team handback is not a failure
    _replace_in(mf_path(ctx, 'arteam1'), 'DEMAND e2e BLOCK RT-1', 'DEMAND e2e MED RT-1')
    assert flow_state.compute(collect.load_ctx(_args(tmp_path)), _flow())['counters']['plan_review_fail'] == 0
    # check agent with a recorded `escalate` verdict, then a plan re-spawn after it
    _replace_in(mf_path(ctx, 'achk1'), 'not_clear', 'escalate')
    assert flow_state.compute(collect.load_ctx(_args(tmp_path)), _flow())['counters']['plan_review_fail'] == 0
    sub = Path(ctx.layout['subagent_dir'])
    t0 = NOW - 600
    (sub / 'agent-aplan4.meta.json').write_text(json.dumps({'agentType': 'plan', 'description': 'replan'}),
                                                encoding='utf-8')
    (sub / 'agent-aplan4.jsonl').write_text(mf._jl([mf._user(t0, 'Re-plan contract', 'pz'),
                                                    mf._asst(t0 + 10, 'm_pl4', [mf._tu('pl4', 'Read', file_path='x')])]),
                                            encoding='utf-8')
    assert flow_state.compute(collect.load_ctx(_args(tmp_path)), _flow())['counters']['plan_review_fail'] == 1
    # a not_clear verdict, or prose mentioning contract-wrong, is not an escalation
    _replace_in(mf_path(ctx, 'achk1'), 'escalate', 'not_clear')
    _replace_in(mf_path(ctx, 'achk1'), 'FINDING: see wp/FIX1.md', 'FINDING HIGH a.rs:1 contract-wrong plan.md:3')
    assert flow_state.compute(collect.load_ctx(_args(tmp_path)), _flow())['counters']['plan_review_fail'] == 0
    # red-team handback that only reports the VERDICT counts line
    _replace_in(mf_path(ctx, 'arteam1'), 'DEMAND e2e MED RT-1', 'VERDICT: 0 BLOCK, 2 HIGH, 1 MED, 0 LOW')
    assert flow_state.compute(collect.load_ctx(_args(tmp_path)), _flow())['counters']['plan_review_fail'] == 1


def mf_path(ctx, aid):
    return collect.agent_path(ctx, aid)


# ---- gap 7: stale / dead validation-running marker
def test_running_marker_ignored_when_dead_or_old(tmp_path):
    ctx = _ctx(tmp_path)
    td = ctx.task_dir
    marker = td / '.validation-running.json'
    assert collect.validation_rows(ctx)['running_case'] == 'C04'  # fixture pid = this live process
    done = subprocess.Popen([sys.executable, '-c', 'pass'])
    done.wait()
    marker.write_text(json.dumps(dict(case='C04', started_at=mf._iso(NOW - 120), pid=done.pid)), encoding='utf-8')
    # external-run mode: the pid is in claude's container namespace, not the monitor's -> never probed
    assert collect.validation_rows(ctx)['running_case'] == 'C04'
    ctx.mode = 'local'
    assert collect.validation_rows(ctx)['running_case'] is None  # local mode: pid dead
    ctx.mode = 'live'
    ctx.layout['resolve_meta'] = td / 'resolve_meta.json'  # resolve finished -> marker left by a killed run
    assert collect.validation_rows(ctx)['running_case'] is None
    ctx.layout['resolve_meta'] = None
    marker.write_text(json.dumps(dict(case='C04', started_at=mf._iso(NOW - 7 * 3600), pid=os.getpid())),
                      encoding='utf-8')
    assert collect.validation_rows(ctx)['running_case'] is None  # older than 6 h
    marker.write_text(json.dumps(dict(case='C04', started_at=mf._iso(NOW - 3600), pid=os.getpid())),
                      encoding='utf-8')
    assert collect.validation_rows(ctx)['running_case'] == 'C04'


# ---- FIX4 gap A: bash_re anchored to a real validation_status.py invocation; heredoc bodies / quoted text ignored
def _bash_dets():
    out = []
    for n in _flow()['nodes']:
        for d in n.get('detect', []) if isinstance(n.get('detect'), list) else [n.get('detect') or {}]:
            if d.get('bash_re') and 'validation_status' in d['bash_re']:
                out.append(dict(d, node=n['id']))
    return out


VS = '.laiath/scripts/validation_status.py'


def _hits(cmd):
    return {d['node'] for d in _bash_dets()
            if flow_state._search(d['bash_re'], flow_state._cmd_text(cmd), flow_state.re.M)}


def test_flow_bash_re_ignores_heredoc_mentions():
    dets = _bash_dets()
    assert dets
    bad = ["cat > FIX1.md <<'EOF'\nrun validation_status.py run t --remaining\nEOF",
           f"cat > FIX1.md <<'EOF'\npython {VS} run t --stale --target C1\npython {VS} run t --remaining\nEOF",
           "echo 'validation_status.py run t --tier full'",
           "cat > x.md <<'EOF'\n--stale\nEOF",
           f'git commit -m "fix\npython {VS} run t --remaining\nmore"',
           f'git commit -m "$(cat <<\'EOF\'\nmsg\npython {VS} run t --tier full\nEOF\n)"',
           f'grep -n "validation_status.py run.*--remaining" {VS}',
           f'# python {VS} run t --tier smoke']
    promote = {d['node'] for d in dets if 'promote' in d['bash_re']}  # also matches `git commit` by design
    for c in bad:
        assert not (_hits(c) - promote), c
    full, smoke, stale = (next(d['node'] for d in dets if k in d['bash_re']) for k in ('--remaining', '--tier (?:tier0',
                                                                                         '--stale'))
    tier2 = next(d['node'] for d in dets if d['node'] == 'tier2')
    good = {f'python {VS} run .laiath/tasks/t --tier full': full,
            'python validation_status.py run t --remaining': full,
            f'cd /g/laiath/LAIATH_3 && python {VS} run t --remaining 2>&1 | tail -5': full,
            f'PYTHONIOENCODING=utf-8 python -u {VS} run t --tier full': full,
            f'uv run python {VS} run t --remaining': full,
            f'/c/Python312/python.exe {VS} run t --tier full': full,
            f'cd /g/laiath/LAIATH_3\npython {VS} run t --remaining': full,
            f'python {VS} run .laiath/tasks/t \\n  --tier full': full,
            f'(cd x; python {VS} run t --tier smoke --machine local)': smoke,
            f'timeout 600 python {VS} run t --stale --target C1': stale,
            f'python {VS} run t --tier tier0': smoke, f'python {VS} run t --tier tier1': full,
            f'python {VS} run t --tier tier2': tier2}
    for c, nid in good.items():
        assert nid in _hits(c), (c, _hits(c))
    fv = next(d['node'] for d in dets if 'dbg_fix_verify' == d['node'])
    for c in (f'python {VS} run T K11 > .laiath/tmp/k11.log 2>&1; echo $?', f'python {VS} run T C02 2>&1 | tail',
              f'python {VS} run T C02', f'python {VS} run T C02 --machine gpu',
              f'python {VS} run T --timeout 900 C02 2>&1 | tail'):
        assert fv in _hits(c), (c, _hits(c))
    for c in (f'python {VS} run T --tier smoke', f'python {VS} run T --tier smoke > .laiath/tmp/x.log 2>&1',
              f'python {VS} run T --remaining 2>&1 | tail', f'python {VS} run T --stale --target C01,C02'):
        assert fv not in _hits(c), (c, _hits(c))
    m = flow_state._match(dets[0] | {'agent': 'main'}, 'main', '', [(0, bad[1], False, False)], 1, {})
    assert m is None


# ---- FIX4 gap B: debug agent without SubagentHandback falls back to its last assistant text
def test_problem_falls_back_to_last_text(tmp_path):
    ctx = _ctx(tmp_path)
    import problems
    path = collect.agent_path(ctx, 'adbg2')
    text = 'Observed: C02 wrong\nRoot cause: bad regex\nVerdict: fixed in X'
    _append(path, [mf._asst(NOW - 2, 'mm_txt', [{'type': 'text', 'text': text}])])
    os.utime(path, (NOW - 100000, NOW - 100000))
    ctx = collect.load_ctx(_args(tmp_path))
    a = ctx.run.agents['adbg2']
    assert collect.handback(a) is None
    p = problems._problem(ctx, 'adbg2', a, set())
    assert p['verdict'] == 'fixed' and p['state'] == 'fixed' and p['root_cause'] == 'bad regex'


# ---- FIX4 gap C: no telemetry -> estimated cost + warning
def test_cost_estimated_without_telemetry(tmp_path):
    ctx = _ctx(tmp_path)
    ctx.layout['events'] = None
    ctx.warnings.clear()
    h = collect.header(ctx)
    assert h['cost_source'] == 'estimate' and h['cost_usd'] > 0 and h['cost_usd_incl_aux'] == h['cost_usd']
    assert 'cost: telemetry absent; estimated from transcript usage x price table' in ctx.warnings


@pytest.mark.skipif(sys.version_info < (3, 12) or not REAL_DUMP.exists(), reason='real dump absent / py<3.12')
def test_problem_rows_real_dump_fallback(tmp_path):
    ctx = collect.load_ctx(Namespace(dump=str(REAL_DUMP), work=str(tmp_path / 'w'), now=None, path_map=None))
    probs = collect.build_snapshot(ctx)['problems']
    assert len(probs) == 2 and all(p['state'] == 'fixed' for p in probs), probs
    for p in probs:
        assert p['root_cause'] and p['solution'], p
        assert not p['solution'].lstrip().startswith(('-', '+')) and '; -' not in p['solution'], p
        assert '*' not in p['verdict'] and '`' not in p['verdict'], p


# ---- FIX5 gap 1: stop_reason derived from launcher meta fields
def test_stop_reason_derivation():
    sr = collect._stop_reason
    assert sr(dict(timed_out=True, cost_limit_exceeded=True)) == 'timeout'
    assert sr(dict(cost_limit_exceeded=True, returncode=143)) == 'cost_limit'
    assert sr(dict(result_subtype='error_max_turns', returncode=1)) == 'error_max_turns'
    assert sr(dict(returncode=2)) == 'rc=2'
    assert sr(dict(returncode=0)) is None and sr({}) is None


@pytest.mark.skipif(sys.version_info < (3, 12) or not REAL_DUMP.exists(), reason='real dump absent / py<3.12')
def test_stop_reason_real_dump(tmp_path):
    ctx = collect.load_ctx(Namespace(dump=str(REAL_DUMP), work=str(tmp_path / 'w'), now=None, path_map=None))
    assert collect.header(ctx)['stop_reason'] == 'cost_limit'


# ---- FIX5 gap 2: running case only for `run <task> <id>`; sweeps raise sweep_running
def test_running_case_vs_sweep(tmp_path):
    ctx = _ctx(tmp_path)
    (ctx.task_dir / '.validation-running.json').unlink()
    cases = [('python .laiath/scripts/validation_status.py run T --tier smoke', None, True),
             ('python .laiath/scripts/validation_status.py run T --remaining 2>&1 | tail', None, True),
             ('python .laiath/scripts/validation_status.py run T --stale --target C01', None, True),
             ('python .laiath/scripts/validation_status.py run T C05 > f.log 2>&1', 'C05', False),
             ('python .laiath/scripts/validation_status.py run T C06 2>&1 | tail', 'C06', False),
             ('python .laiath/scripts/validation_status.py run T --tier=full', None, True),
             ('python .laiath/scripts/validation_status.py run T --stale --target a,b', None, True),
             ('python .laiath/scripts/validation_status.py run T C02 --machine gpu', 'C02', False),
             ('python .laiath/scripts/validation_status.py run T --timeout 900 C03', 'C03', False),
             ('cd /g/x && python ".laiath/scripts/validation_status.py" run "T" "C04"', 'C04', False),
             ('python .laiath/scripts/validation_status.py run T \\\n  C07', 'C07', False),
             ('python .laiath/scripts/validation_status.py run T 2>&1 | tail', None, False)]
    for i, (cmd, case, sweep) in enumerate(cases):
        r = tmp_path / f'r{i}'
        mf.build(r, 'debugging', NOW)
        c = collect.load_ctx(_args(r))
        (c.task_dir / '.validation-running.json').unlink()
        _append(c.layout['main_jsonl'], [mf._asst(NOW - 30, f'mm{i}', [mf._tu(f'tu{i}', 'Bash', command=cmd)])])
        val = collect.validation_rows(collect.load_ctx(_args(r)))
        assert val['running_case'] == case and val['sweep_running'] is sweep, (cmd, val['running_case'])
    assert 'sweep running' in (HM / 'static' / 'index.html').read_text(encoding='utf-8')


# ---- FIX5 gap 5: relative --task resolves against --repo, not cwd
def test_local_relative_task_against_repo(tmp_path, monkeypatch, capsys):
    import local_monitor as lm
    repo = tmp_path / 'repo'
    (repo / '.laiath' / 'tasks' / 'tk').mkdir(parents=True)
    other = tmp_path / 'other'
    other.mkdir()
    monkeypatch.chdir(other)
    ns = Namespace(repo=str(repo), home=str(tmp_path / 'h'), state_dir=None, port=0, task='.laiath/tasks/tk')
    (tmp_path / 'h' / '.claude' / 'projects' / lm.project_slug(repo)).mkdir(parents=True)
    argv = lm.build_argv(ns)
    assert Path(argv[argv.index('--task-dir') + 1]) == repo.resolve() / '.laiath' / 'tasks' / 'tk'
    ns.task = '.laiath/tasks/missing'
    argv = lm.build_argv(ns)
    assert 'task dir does not exist' in capsys.readouterr().err
    ctx = collect.load_ctx(Namespace(home=str(tmp_path / 'h'), laiath=str(repo), projects_dir=str(
        tmp_path / 'h' / '.claude' / 'projects' / lm.project_slug(repo)), task_dir=argv[argv.index('--task-dir') + 1],
        path_map=None, now=NOW))
    assert any('task dir does not exist' in w for w in ctx.warnings), ctx.warnings


# ---- FIX6 gap 1: no running case/sweep after the resolve ended
def test_finished_resolve_ignores_unanswered_bash(tmp_path):
    ctx = _ctx(tmp_path)
    (ctx.task_dir / '.validation-running.json').unlink()
    cmds = ['python .laiath/scripts/validation_status.py run T C05 > f.log 2>&1',
            'python .laiath/scripts/validation_status.py run T --remaining']
    _append(ctx.layout['main_jsonl'], [mf._asst(NOW - 30 + i, f'mmf{i}', [mf._tu(f'tuf{i}', 'Bash', command=c)])
                                       for i, c in enumerate(cmds)])
    live = collect.validation_rows(collect.load_ctx(_args(tmp_path)))
    assert live['sweep_running'] is True
    c2 = collect.load_ctx(_args(tmp_path))
    c2.layout['resolve_meta'] = c2.task_dir / 'resolve_meta.json'
    val = collect.validation_rows(c2)
    assert val['running_case'] is None and val['sweep_running'] is False
    assert not any(r.get('running') for r in val['committed']['rows'])


# ---- FIX6 gap 2: dump header takes limits from resolve_meta when flags are absent
@pytest.mark.skipif(sys.version_info < (3, 12) or not REAL_DUMP.exists(), reason='real dump absent / py<3.12')
def test_dump_header_from_resolve_meta(tmp_path):
    ctx = collect.load_ctx(Namespace(dump=str(REAL_DUMP), work=str(tmp_path / 'w'), now=None, path_map=None))
    meta = json.loads(Path(ctx.layout['resolve_meta']).read_text(encoding='utf-8'))
    h = collect.header(ctx)
    assert h['cost_limit_usd'] == meta.get('cost_limit_usd')
    assert h['timeout_h'] == meta.get('timeout_hours')
    assert h['issue'] == meta.get('issue') and h['model'] == meta.get('model')


# ---- WP5b (D36/D37): implement phase label across a Prep sweep; D38: fix-verify "not needed"
_TD = '.laiath/tasks/09-99-demo'
_VS = 'python .laiath/scripts/validation_status.py'
_PH_PLAN = ('aplan1', 'plan', 'Level 1 design', [('Write', dict(file_path='plan.md'))], 'done')
_PH_IMPL1 = ('aimpl1', 'implement', f'WP-BRIEF: {_TD}/wp/WP1.md', [('Edit', dict(file_path='a.rs'))], 'WP1 done')
_PH_PREP = ('arun1', 'runner', f'Run: {_VS} run {_TD} --tier prep',
            [('Bash', dict(command=f'{_VS} run {_TD} --tier prep'))], 'prep ok')
_PH_IMPL2 = ('aimpl2', 'implement', f'WP-BRIEF: {_TD}/wp/WP2.md', [('Edit', dict(file_path='b.rs'))], 'WP2 done')


def _phase_ctx(root, monkeypatch, agents, extra_items=()):
    """A 'debugging' fixture with `agents` as its agent list, a committed-PASS prep case P01 in the test set and
    `extra_items` = later-phase WP items registered pending in the subtask ledger."""
    root.mkdir()
    monkeypatch.setattr(mf, '_agents', lambda scenario: agents)
    ctx = _ctx(root)
    td = ctx.task_dir
    mf.seed_committed_pass(td)
    with open(td / 'validation-testset.yaml', 'a', encoding='utf-8') as f:
        f.write('  - id: P01\n    title: prep case\n    kind: ult\n    tier: prep\n    machine: local\n    new: false\n'
                '    run:\n      cmd: echo prep\n')
    sp = td / 'validation-status.json'
    st = json.loads(sp.read_text(encoding='utf-8'))
    st['taxonomy']['g']['s'].append(dict(id='P01', state='fresh', last_outcome='PASS', machine_required='local'))
    sp.write_text(json.dumps(st), encoding='utf-8')
    if extra_items:
        p, d = _ledger(root)
        for k, brief in enumerate(extra_items):
            it = dict(d['items']['t1'], id=f't{20 + k}', title=f'phase-2 {brief}', status='pending', brief=brief,
                      started_at=None, ended_at=None, actual_calls=None, agent_calls={})
            d['items'][it['id']] = it
        p.write_text(json.dumps(d), encoding='utf-8')
    return collect.load_ctx(_args(root))


def _node(res, nid):
    return {n['id']: n for n in res['flow']['nodes']}[nid]


def test_prep_phase_label(tmp_path, monkeypatch):
    # no Prep act: the label is the plain stage name
    r0 = flow_state.compute(_phase_ctx(tmp_path / 'a', monkeypatch, [_PH_PLAN, _PH_IMPL1]), _flow())
    assert _node(r0, 'implement')['label'] == 'Implement' and _node(r0, 'implement').get('note') == '10/13 WPs'
    # one Prep sweep after the phase-1 implement: phase 1, no earlier phase to name yet
    r1 = flow_state.compute(_phase_ctx(tmp_path / 'b', monkeypatch, [_PH_PLAN, _PH_IMPL1, _PH_PREP]), _flow())
    assert _node(r1, 'implement')['label'] == 'Implement (phase 1)'
    assert _node(r1, 'prep')['runs'] == 1
    # a WP-brief implement dispatch after that Prep sweep opens phase 2
    r2 = flow_state.compute(_phase_ctx(tmp_path / 'c', monkeypatch, [_PH_PLAN, _PH_IMPL1, _PH_PREP, _PH_IMPL2]), _flow())
    n2 = _node(r2, 'implement')
    assert 'phase 2' in n2['label'] and n2['runs'] == 2 and n2['note'] == '10/13 WPs; phase 1 done'
    # two Prep acts in a row are one boundary, not two
    prep_b = ('arun2', 'runner', f'Run: {_VS} run {_TD} --tier prep',
              [('Bash', dict(command=f'{_VS} run {_TD} --tier prep'))], 'prep ok')
    r3 = flow_state.compute(_phase_ctx(tmp_path / 'd', monkeypatch, [_PH_PLAN, _PH_IMPL1, _PH_PREP, prep_b, _PH_IMPL2]), _flow())
    assert _node(r3, 'implement')['label'] == 'Implement (phase 2)'


def test_prep_phase_lettered_wp(tmp_path, monkeypatch):
    # lettered plan WP ids (WP1a, WP2b) are plan WP briefs: phase 1 -> passed Prep -> phase 2
    impl1 = ('aimpl1', 'implement', f'WP-BRIEF: {_TD}/wp/WP1a.md', [('Edit', dict(file_path='a.rs'))], 'WP1a done')
    impl2 = ('aimpl2', 'implement', f'WP-BRIEF: {_TD}/wp/WP2b.md', [('Edit', dict(file_path='b.rs'))], 'WP2b done')
    r = flow_state.compute(_phase_ctx(tmp_path / 'a', monkeypatch, [_PH_PLAN, impl1, _PH_PREP, impl2]), _flow())
    n = _node(r, 'implement')
    assert n['label'] == 'Implement (phase 2)' and n['note'] == '10/13 WPs; phase 1 done'


def test_prep_phase_fix_and_stage_not_phase(tmp_path, monkeypatch):
    # after the passed Prep act a FIX brief and a Build+ULT stage brief dispatch are not plan WP dispatches
    fix = ('afix1', 'implement', f'WP-BRIEF: {_TD}/wp/FIX1.md', [('Edit', dict(file_path='c.rs'))], 'FIX1 done')
    stage = ('astage2', 'implement', f'WP-BRIEF: {_TD}/wp/WP-BUILD-ULT-2.md', [('Bash', dict(command='echo u1'))], 'stage done')
    r = flow_state.compute(_phase_ctx(tmp_path / 'a', monkeypatch, [_PH_PLAN, _PH_IMPL1, _PH_PREP, fix, stage]), _flow())
    assert _node(r, 'implement')['label'] == 'Implement (phase 1)'
    # a plan WP dispatch after them still opens phase 2
    r2 = flow_state.compute(_phase_ctx(tmp_path / 'b', monkeypatch, [_PH_PLAN, _PH_IMPL1, _PH_PREP, fix, stage, _PH_IMPL2]), _flow())
    assert _node(r2, 'implement')['label'] == 'Implement (phase 2)'


def test_prep_phase_no_regression(tmp_path, monkeypatch):
    base = flow_state.compute(_phase_ctx(tmp_path / 'a', monkeypatch, [_PH_PLAN, _PH_IMPL1, _PH_PREP]), _flow())
    # phase-2 WP items registered pending, then the phase-2 implement dispatched, after the passed Prep sweep
    after = flow_state.compute(_phase_ctx(tmp_path / 'b', monkeypatch, [_PH_PLAN, _PH_IMPL1, _PH_PREP, _PH_IMPL2],
                                          extra_items=('wp/WP2.md', 'wp/WP3.md')), _flow())
    assert _node(base, 'prep')['state'] == 'done'
    assert _node(after, 'prep')['state'] == 'done'  # not uncommitted, not failed: the one-shot PASS still backs it
    assert _node(after, 'prep')['runs'] == 1 and _node(after, 'prep')['fails'] == 0
    assert after['flow']['stale'] is False
    for nid in ('plan', 'prep', 'smoke', 'full', 'code_review'):  # earlier stages keep their state
        assert _node(after, nid)['state'] == _node(base, nid)['state'], nid
    assert _node(after, 'implement')['state'] == 'partial'  # C-HM1: pending phase-2 WP rows


def test_fixverify_not_needed_unstarted(tmp_path, monkeypatch):
    ctx = _phase_ctx(tmp_path / 'a', monkeypatch, [_PH_PLAN, _PH_IMPL1])
    assert _node(flow_state.compute(ctx, _flow()), 'dbg_fix_verify')['state'] == 'idle'
    cmd = f'{_VS} impact {_TD} --target V09,V10'
    out = ('IMPACT {"targeted": ["V09", "V10"], "to_run": [], "unstarted": ["V09"], "wp_pending": {"V10": ["WP5c"]}}\n'
           'UNSTARTED V09 (no record yet: no fix-verify, runs in its tier sweep)\n'
           'UNSTARTED-WP V10 WP5c (WP not implemented: no fix-verify, not required by promote)\n')
    _append(ctx.layout['main_jsonl'], [mf._asst(NOW - 30, 'mm_imp1', [mf._tu('tu_imp1', 'Bash', command=cmd)]),
                                       mf._result(NOW - 25, 'tu_imp1', out)])
    nd = _node(flow_state.compute(collect.load_ctx(_args(tmp_path / 'a')), _flow()), 'dbg_fix_verify')
    assert nd['state'] == 'skipped' and nd['note'] == 'not needed: every target UNSTARTED (V09, V10)'
    # a newer impact output whose `run:` line names a target (V09) clears the note
    out2 = ('IMPACT {"targeted": ["V09"], "to_run": ["V09"]}\n'
            f'run: {_VS} run {_TD} V09\n')
    _append(ctx.layout['main_jsonl'], [mf._asst(NOW - 20, 'mm_imp2', [mf._tu('tu_imp2', 'Bash', command=f'{_VS} impact {_TD} --target V09')]),
                                       mf._result(NOW - 15, 'tu_imp2', out2)])
    nd = _node(flow_state.compute(collect.load_ctx(_args(tmp_path / 'a')), _flow()), 'dbg_fix_verify')
    assert nd['state'] == 'idle' and 'note' not in nd


def test_fixverify_not_needed_affected_case(tmp_path, monkeypatch):
    ctx = _phase_ctx(tmp_path / 'a', monkeypatch, [_PH_PLAN, _PH_IMPL1])
    cmd = f'{_VS} impact {_TD} --target V09'
    out = ('IMPACT {"targeted": ["V09"], "affected": ["V03"], "to_run": ["V03"], "unstarted": ["V09"]}\n'
           'UNSTARTED V09 (no record yet: no fix-verify, runs in its tier sweep)\n'
           f'run: {_VS} run {_TD} V03\n')
    _append(ctx.layout['main_jsonl'], [mf._asst(NOW - 30, 'mm_imp1', [mf._tu('tu_imp1', 'Bash', command=cmd)]),
                                       mf._result(NOW - 25, 'tu_imp1', out)])
    nd = _node(flow_state.compute(collect.load_ctx(_args(tmp_path / 'a')), _flow()), 'dbg_fix_verify')
    # the `run:` line names an affected non-target case (V03): the regression sweep's, not a fix-verify run
    assert nd['state'] == 'skipped' and nd['note'] == 'not needed: every target UNSTARTED (V09)'


# ---- plan 11-03-hm-phased-implement-flow 6.1 (V01): the phase rule on harness_sim fixtures, read through the snapshot
_PH_ROW = 'C01 prep gpu FAIL 9 /work/p/C01.log\ngate_ready=false'


def _hs():
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import harness_sim
    return harness_sim


def _ph_sim(tmp_path, name, cases):
    """Plan block + prep cases `[(n, wp list)]` (ids C<nn>, written to the test set with their `wp:` lists)."""
    hs = _hs()
    sim = hs.Sim(tmp_path / name, elapsed=8000)
    hs._plan_phase(sim)
    for n, wp in cases:
        sim.case(n, tier='prep', wp=wp, state='not_run')
    return sim


def _ph_wp(sim, *ids, sub=''):
    hs = _hs()
    for w in ids:
        sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/{sub}{w}.md', [('Edit', dict(file_path=f'{w}.rs'))],
                  handback=f'{w} done')


def _ph_sweep(sim, ok=True):
    hs = _hs()
    if ok:
        sim.runner(f'{hs.TASKRUN} --tier prep', handback='exit 0')
    else:
        sim.runner(f'{hs.TASKRUN} --tier prep', handback='prep FAIL', results=_PH_ROW)


def _ph_named(sim, case, outcome='PASS'):
    """A named single-case runner run (span act) and its prep-tier record, dated inside the run's window."""
    hs = _hs()
    sim.runner(f'{hs.TASKRUN} {case}', handback='exit 0')
    sim.runs.append(dict(case=case, outcome=outcome, commit='abc123', tier='prep', machine='gpu', duration_s=10, tree='t',
                         timestamp=hs.mf._iso(sim.t - 5)))


def _ph_debug_fix(sim, fix='FIX1'):
    hs = _hs()
    sim.agent('debug', 'debug C01 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C01'))
    _ph_wp(sim, fix)


def _ph_promote(sim):
    hs = _hs()
    sim.main_bash(f'python .laiath/scripts/validation_status.py promote .laiath/tasks/{hs.TASK} --target C01 && git commit -m fix')


def _ph_replan(sim, *ids):
    """A `plan` agent that starts after the first implement dispatch and writes the briefs `ids`."""
    hs = _hs()
    sim.agent('plan', 'Re-plan: write the extra WP briefs',
              [('Write', dict(file_path=f'.laiath/tasks/{hs.TASK}/wp/{w}.md')) for w in ids], handback='replanned')


def _ph_read(sim, tmp_path, name):
    """(phase number in the implement label, `prep -> implement` edge count); asserts label == count + 1 (D9)."""
    import test_harness_monitor_position as tpos
    d = tmp_path / name
    d.mkdir(parents=True, exist_ok=True)
    _p, snap = tpos._snap(sim, d)
    nodes = {n['id']: n for n in snap['flow']['nodes']}
    edges = {(e['from'], e['to']): e for e in snap['flow']['edges']}
    ph = int(re.search(r'phase (\d+)', nodes['implement']['label']).group(1))
    cnt = edges[('prep', 'implement')]['count']
    assert ph == cnt + 1, (nodes['implement']['label'], cnt)
    return ph, cnt


def test_phase82_fixloop_replan_no_bump(tmp_path):
    # the #82 shape: a prep fix loop dispatches FIX1 and re-plan WPs (WP3b, WP-T1) before the prep cases pass
    sim = _ph_sim(tmp_path, 'w', [(1, ['WP1', 'WP2']), (2, ['WP1', 'WP4'])])
    _ph_wp(sim, 'WP1', 'WP2', 'WP-BUILD-ULT-1')
    _ph_sweep(sim, ok=False)
    _ph_debug_fix(sim, 'FIX1')
    _ph_replan(sim, 'WP3b', 'WP-T1')
    _ph_wp(sim, 'WP3b', 'WP-T1')
    _ph_named(sim, 'C01')
    assert _ph_read(sim, tmp_path, 's1') == (1, 0)
    # the MAIN promote + commit comes after WP3b / WP-T1 (the order in which the dbg_promote_commit act is suppressed), then WP4
    _ph_promote(sim)
    _ph_wp(sim, 'WP4')
    assert _ph_read(sim, tmp_path, 's2') == (2, 1)


def test_phase_replan_after_close_no_bump(tmp_path):
    # a re-plan WP dispatched after the fix loop closed (promote done) but with no prep case of its own opens nothing; the
    # re-plan is known from a `plan` agent's brief Write (block 1), the subtask ledger alone (block 2), or a plan agent that
    # started before WP1 and wrote the brief after it (block 3: the call time counts, not the agent start)
    sim = _ph_sim(tmp_path, 'w', [(1, ['WP1']), (2, ['WP4'])])
    _ph_wp(sim, 'WP1')
    _ph_sweep(sim, ok=False)
    _ph_debug_fix(sim, 'FIX1')
    _ph_named(sim, 'C01')
    _ph_promote(sim)
    _ph_replan(sim, 'WP3c')
    _ph_wp(sim, 'WP3c')
    assert _ph_read(sim, tmp_path, 's1') == (1, 0)
    _ph_wp(sim, 'WP4')
    assert _ph_read(sim, tmp_path, 's2') == (2, 1)
    # (ii) ledger fallback: no plan agent wrote WP3c, only a ledger item (created after the WP1 dispatch) names its brief
    hs = _hs()
    sim = _ph_sim(tmp_path, 'wl', [(1, ['WP1']), (2, ['WP4'])])
    sim.subtask(1)
    sim.subtask(4)
    _ph_wp(sim, 'WP1')
    _ph_sweep(sim, ok=False)
    _ph_debug_fix(sim, 'FIX1')
    _ph_named(sim, 'C01')
    _ph_promote(sim)
    sim.subtask(3, brief=f'.laiath/tasks/{hs.TASK}/wp/WP3c.md', created=sim.t)
    _ph_wp(sim, 'WP3c')
    assert _ph_read(sim, tmp_path, 'l1') == (1, 0)
    _ph_wp(sim, 'WP4')
    assert _ph_read(sim, tmp_path, 'l2') == (2, 1)
    # (iii) resumed plan: the plan agent starts before WP1 (t0 < T1) and its WP3c Write call is dated after the WP1 dispatch
    sim = _ph_sim(tmp_path, 'wr', [(1, ['WP1']), (2, ['WP4'])])
    sim.subtask(1)
    sim.subtask(4)
    sim.agent('plan', 'Resumed plan', [('Read', dict(file_path='prd.md')),
                                       ('Write', dict(file_path=f'.laiath/tasks/{hs.TASK}/wp/WP3c.md'))],
              handback='replanned', gap=600, dur=700)
    sim.t = sim.t - 700 - 15 + 20  # just after the plan agent's t0, so WP1 is dispatched before its Write call
    _ph_wp(sim, 'WP1')
    _ph_sweep(sim, ok=False)
    _ph_debug_fix(sim, 'FIX1')
    _ph_named(sim, 'C01')
    _ph_promote(sim)
    _ph_wp(sim, 'WP3c')
    assert _ph_read(sim, tmp_path, 'r1') == (1, 0)
    _ph_wp(sim, 'WP4')
    assert _ph_read(sim, tmp_path, 'r2') == (2, 1)


def test_phase_two_phases_edge_matches_label(tmp_path):
    sim = _ph_sim(tmp_path, 'w', [(1, ['WP1']), (2, ['WP2']), (3, ['WP3'])])
    _ph_wp(sim, 'WP1')
    _ph_sweep(sim)
    _ph_wp(sim, 'WP2')
    assert _ph_read(sim, tmp_path, 's1') == (2, 1)
    _ph_sweep(sim)
    _ph_wp(sim, 'WP3')
    assert _ph_read(sim, tmp_path, 's2') == (3, 2)
    _ph_wp(sim, 'WP2')  # a later re-dispatch of an earlier brief never opens a phase
    assert _ph_read(sim, tmp_path, 's3') == (3, 2)


def test_phase_named_run_does_not_close(tmp_path):
    # a FAIL sweep, then a PASSing named run of the case, but no promote: the phase is not closed, the next WP is no new phase
    sim = _ph_sim(tmp_path, 'w', [(1, ['WP1']), (2, ['WP2'])])
    _ph_wp(sim, 'WP1')
    _ph_sweep(sim, ok=False)
    _ph_debug_fix(sim, 'FIX1')
    _ph_named(sim, 'C01')
    _ph_wp(sim, 'WP2')
    assert _ph_read(sim, tmp_path, 's1') == (1, 0)


def test_phase_proven_wp_does_not_open(tmp_path):
    # (A1) a green sweep that ran before C01's second WP (WP1b) finished proves nothing (empty proof set): the later WP1b
    # opens no phase; the sweep that follows proves C01, so WP2 opens phase 2.
    # (B) C01 (wp WP1, WP1b) is proven by the first green sweep; a later dispatch of a brief whose WP id is in that closed case's
    # `wp:` list (WP1b under another brief path: a fresh key) opens no phase, a new WP (WP2) after a green sweep does
    sim = _ph_sim(tmp_path, 'a1', [(1, ['WP1', 'WP1b']), (2, ['WP2'])])
    _ph_wp(sim, 'WP1')
    _ph_sweep(sim)
    _ph_wp(sim, 'WP1b')
    assert _ph_read(sim, tmp_path, 'a1s1') == (1, 0)
    _ph_sweep(sim)
    _ph_wp(sim, 'WP2')
    assert _ph_read(sim, tmp_path, 'a1s2') == (2, 1)
    sim = _ph_sim(tmp_path, 'w', [(1, ['WP1', 'WP1b']), (2, ['WP2'])])
    _ph_wp(sim, 'WP1', 'WP1b')
    _ph_sweep(sim)
    _ph_wp(sim, 'WP2')
    assert _ph_read(sim, tmp_path, 's1') == (2, 1)
    _ph_sweep(sim)
    _ph_wp(sim, 'WP1b', sub='redo/')
    assert _ph_read(sim, tmp_path, 's2') == (2, 1)


_TS_WP = """schema: validation-testset/v1
cases:
  - id: A1
    tier: prep
    wp: [WP1, WP2]
    run: {cmd: echo a1}
  - id: A2
    tier: prep
    wp: WP1
    run: {cmd: echo a2}
  - id: A3
    tier: tier0
    run: {cmd: echo a3}
  - id: A4
    tier: prep
    wp:
      - WP1
      - WP3b
    run:
      cmd: echo a4
"""


def test_parse_testset_wp(tmp_path, monkeypatch):
    p = tmp_path / 'validation-testset.yaml'
    p.write_text(_TS_WP, encoding='utf-8')
    want = {'A1': ['WP1', 'WP2'], 'A2': ['WP1'], 'A3': [], 'A4': ['WP1', 'WP3b']}
    got = collect._parse_testset(p)  # the yaml path (flow list, scalar, absent, block list)
    assert {k: v['wp'] for k, v in got.items()} == want
    monkeypatch.setitem(sys.modules, 'yaml', None)  # `import yaml` raises: the line-parser fallback
    got = collect._parse_testset(p)
    assert {k: v['wp'] for k, v in got.items()} == want
    assert {k: v['tier'] for k, v in got.items()} == {'A1': 'prep', 'A2': 'prep', 'A3': 'tier0', 'A4': 'prep'}
