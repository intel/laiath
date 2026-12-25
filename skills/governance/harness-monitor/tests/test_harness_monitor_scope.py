# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP6a: the `scope` flow node is detected by agent type, never by a prompt regex."""
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
sys.path.insert(0, str(HM))
sys.path.insert(0, str(HERE))
import flow_state  # noqa: E402
import test_harness_monitor_fixgaps as fg  # noqa: E402


def _flow():
    return json.loads((HM / 'flow.json').read_text(encoding='utf-8'))


def test_scope_node_detected(tmp_path):
    fg._ctx(tmp_path)
    base = {n['id']: n for n in flow_state.compute(fg.collect.load_ctx(fg._args(tmp_path)), _flow())['flow']['nodes']}
    assert base['scope']['runs'] == 0
    sub = next((tmp_path / 'home' / '.claude' / 'projects').glob('*/*/subagents'))
    shutil.copy(sub / 'agent-aplan1.jsonl', sub / 'agent-ascope1.jsonl')
    (sub / 'agent-ascope1.meta.json').write_text(json.dumps({'agentType': 'scope', 'description': 'scope the issue'}), encoding='utf-8')
    os.utime(sub / 'agent-ascope1.jsonl', (fg.NOW, fg.NOW))
    ctx = fg.collect.load_ctx(fg._args(tmp_path))
    res = flow_state.compute(ctx, _flow())
    nodes = {n['id']: n for n in res['flow']['nodes']}
    assert nodes['scope']['runs'] == 1 and nodes['scope']['state'] != 'idle'
    assert nodes['plan']['runs'] == base['plan']['runs']  # the scope spawn did not land on plan
    flow = _flow()
    scope_node = next(n for n in flow['nodes'] if n['id'] == 'scope')
    assert [n['id'] for n in flow['nodes']][:3] == ['precheck', 'gguf', 'scope'] and scope_node['anchors']
    assert all(n.get('rework') for n in flow['nodes'] if n['group'] in ('debug',))


# ---- WP6b: stages rollup, token_efficiency, scope problems
FIXTURE = json.loads((HERE / 'fixtures' / 'scope_tokens' / 'usage.json').read_text(encoding='utf-8'))


def _usage_ctx(tmp_path, agents):
    """The demo run with its subagents replaced by the fixture agents (known per-message usage)."""
    fg._ctx(tmp_path)
    sub = next((tmp_path / 'home' / '.claude' / 'projects').glob('*/*/subagents'))
    for f in sub.glob('agent-*'):
        f.unlink()
    for ag in agents:
        t0 = fg.NOW - 3600 + ag['t_offset']
        recs = [fg.mf._user(t0, f"{ag['type']} work", 'px' + ag['aid'])]
        for i, u in enumerate(ag['usage']):
            r = fg.mf._asst(t0 + 10 + i, f"m_{ag['aid']}_{i}", [fg.mf._tu(f"{ag['aid']}_t{i}", 'Bash', command='ls')])
            r['message']['usage'] = {'input_tokens': u['in'], 'output_tokens': u['out'], 'cache_read_input_tokens': u['cr'],
                                     'cache_creation_input_tokens': u['cc']}
            recs.append(r)
        recs.append(fg.mf._asst(t0 + 100, f"m_{ag['aid']}_h", [fg.mf._tu(f"{ag['aid']}_hb", 'SubagentHandback', message='done')], inp=0))
        (sub / f"agent-{ag['aid']}.jsonl").write_text(''.join(json.dumps(r) + '\n' for r in recs), encoding='utf-8')
        (sub / f"agent-{ag['aid']}.meta.json").write_text(json.dumps({'agentType': ag['type'], 'description': ag['type']}), encoding='utf-8')
        os.utime(sub / f"agent-{ag['aid']}.jsonl", (t0 + 100, t0 + 100))
    # MAIN usage (fixture `main.usage`; zero when there are no agents) and the unattributed telemetry request
    mainf = next((tmp_path / 'home' / '.claude' / 'projects').glob('*/*.jsonl'))
    start = fg.NOW - 3600
    mrecs = [fg.mf._user(start, 'start harness test', 'pm0')]
    zero = dict(**{'in': 0, 'out': 0, 'cr': 0, 'cc': 0})
    for i, u in enumerate(FIXTURE['main']['usage'] if agents else [zero]):
        r = fg.mf._asst(start + 5 + i, f'mm_u{i}', [fg.mf._tu(f'tu_mu{i}', 'Bash', command='ls')])
        r['message']['usage'] = {'input_tokens': u['in'], 'output_tokens': u['out'], 'cache_read_input_tokens': u['cr'],
                                 'cache_creation_input_tokens': u['cc']}
        mrecs.append(r)
    mrecs.append(fg.mf._user(fg.NOW - 60, 'end'))
    mainf.write_text(''.join(json.dumps(r) + '\n' for r in mrecs), encoding='utf-8')
    os.utime(mainf, (fg.NOW, fg.NOW))
    ua = FIXTURE['unattributed_request']
    evf = tmp_path / 'home' / '.claude' / 'telemetry_local' / 'events.ndjson'
    with open(evf, 'a', encoding='utf-8') as f:
        f.write(json.dumps(dict(event='api_request', attributes={
            'event.timestamp': fg.mf._iso(fg.NOW - 3500), 'prompt.id': 'unattributed', 'cost_usd': 1.0,
            'input_tokens': ua['in'], 'output_tokens': ua['out'], 'cache_read_tokens': ua['cr'],
            'cache_creation_tokens': ua['cc'], 'model': 'claude-opus', 'duration_ms': 100, 'session.id': 'x',
            'query_source': 'agent:custom'})) + '\n')
    return fg.collect.load_ctx(fg._args(tmp_path))


def test_stages_rollup(tmp_path):
    ctx = _usage_ctx(tmp_path, FIXTURE['agents'])
    st = fg.collect.stages_section(ctx)
    assert st['scope']['calls'] == 1 and st['implement']['calls'] == 2  # aimplx1 + aimplx2
    assert st['scope']['tokens'] == dict(input=1000, output=500, cache_read=90000, cache_create=2000)
    assert st['dbg_debug']['tokens'] == dict(input=150, output=450, cache_read=20001, cache_create=500)
    assert st['scope']['wall_s'] > 0 and st['scope']['cost_usd'] >= 0
    assert 'main_agent' not in st  # MAIN activities are not summed
    snap = fg.collect.build_snapshot(ctx)
    assert snap['stages'] == st


def test_token_efficiency_value(tmp_path):
    ctx = _usage_ctx(tmp_path, FIXTURE['agents'])
    h = fg.collect.header(ctx)
    assert round(h['token_efficiency'], 4) == FIXTURE['token_efficiency']


def test_token_efficiency_null(tmp_path):
    ctx = _usage_ctx(tmp_path, [])
    h = fg.collect.header(ctx)
    assert h['token_efficiency'] is None and h['cost_source'] == 'telemetry'
    assert fg.collect.stages_section(ctx) == {}


def _set_created(td, **kw):
    tj = td / 'task.json'
    d = json.loads(tj.read_text(encoding='utf-8')) if tj.exists() else {}
    d.pop('createdTs', None)
    d.pop('createdAt', None)
    d.update(kw)
    tj.write_text(json.dumps(d), encoding='utf-8')


def test_scope_missing_not_reported_for_lite_types(tmp_path):
    import problems
    fg._ctx(tmp_path)
    td = next((tmp_path / 'laiath' / '.laiath' / 'tasks').iterdir())
    _set_created(td, createdTs='2026-10-18T00:00:00Z')
    kinds = lambda: [p['kind'] for p in problems.compute(fg.collect.load_ctx(fg._args(tmp_path)))['problems'] if p.get('kind')]  # noqa: E731
    assert kinds() == ['scope-missing-at-plan']  # heavy (untyped): unchanged
    for typ in ('feature-lite', 'debug'):
        _set_created(td, createdTs='2026-10-18T00:00:00Z', meta=dict(task_type=typ))
        assert kinds() == []
    _set_created(td, createdTs='2026-10-18T00:00:00Z', meta=dict(task_type='feature-enable'))
    assert kinds() == ['scope-missing-at-plan']


def test_scope_problems(tmp_path):
    import problems
    fg._ctx(tmp_path)
    td = next((tmp_path / 'laiath' / '.laiath' / 'tasks').iterdir())
    r17 = HERE.parents[3] / '.laiath' / 'scripts' / 'tests' / 'fixtures' / 'scope' / 'r17'
    kinds = lambda c: [p['kind'] for p in problems.compute(c)['problems'] if p.get('kind')]  # noqa: E731
    rows = lambda: [p for p in problems.compute(fg.collect.load_ctx(fg._args(tmp_path)))['problems'] if p.get('kind')]  # noqa: E731
    # no prd.md: a plan spawn and no scope.json is still scope-missing-at-plan (a task after the rollout, or undated)
    _set_created(td, createdTs='2026-10-18T00:00:00Z')
    assert [r['kind'] for r in rows()] == ['scope-missing-at-plan'] and rows()[0]['state'] == 'open'
    # RT-44: a task created after SCOPE_STAGE_SINCE stays open whatever plan.md contains
    (td / 'plan.md').write_text('| C1 | x |\n', encoding='utf-8')
    assert [r['kind'] for r in rows()] == ['scope-missing-at-plan']
    (td / 'plan.md').write_text('no component rows\n', encoding='utf-8')
    assert [r['kind'] for r in rows()] == ['scope-missing-at-plan']
    _set_created(td)  # no creation date: never legacy
    assert [r['kind'] for r in rows()] == ['scope-missing-at-plan']
    # created at/before the constant: legacy info row, state not open
    for kw in (dict(createdTs=problems.collect._scope_validate().SCOPE_STAGE_SINCE), dict(createdAt='2026-10-16')):
        _set_created(td, **kw)
        r = rows()
        assert [x['kind'] for x in r] == ['scope-legacy'] and r[0]['state'] != 'open'
    _set_created(td, createdAt='2026-10-17')  # date-only: same day is not strictly before
    assert [r['kind'] for r in rows()] == ['scope-missing-at-plan']
    _set_created(td, createdTs='2026-10-18T00:00:00Z')
    (td / 'prd.md').write_bytes((r17 / 'prd.md').read_bytes())
    (td / 'scope').mkdir()
    scope = json.loads((r17 / 'scope.json').read_text(encoding='utf-8'))
    bad = dict(scope, components=[dict(scope['components'][0], decision='bogus')] + scope['components'][1:])
    (td / 'scope' / 'scope.json').write_text(json.dumps(bad), encoding='utf-8')
    os.utime(td / 'scope' / 'scope.json', (fg.NOW, fg.NOW))
    r = rows()
    assert [x['kind'] for x in r] == ['scope-invalid'] and td.name in r[0]['title']
    first = problems.collect._scope_validate().validate(td)[0][0]
    assert first in r[0]['title']
    (td / 'plan.md').unlink()  # no C<n> rows: the validator would check them against the scope
    (td / 'scope' / 'scope.json').write_text(json.dumps(scope), encoding='utf-8')
    os.utime(td / 'scope' / 'scope.json', (fg.NOW, fg.NOW))
    assert kinds(fg.collect.load_ctx(fg._args(tmp_path))) == []
    # a laiath.scope/v2 file is a scope too (validator SCHEMA_IDS), never scope-missing-at-plan; an unknown id still is
    for sid, missing in (('laiath.scope/v2', False), ('laiath.scope/v9', True)):
        (td / 'scope' / 'scope.json').write_text(json.dumps(dict(scope, schema=sid)), encoding='utf-8')
        os.utime(td / 'scope' / 'scope.json', (fg.NOW, fg.NOW))
        assert ('scope-missing-at-plan' in kinds(fg.collect.load_ctx(fg._args(tmp_path)))) is missing
    (td / 'scope' / 'scope.json').write_text(json.dumps(scope), encoding='utf-8')
    scope['revision'] = 2
    (td / 'scope' / 'scope.json').write_text(json.dumps(scope), encoding='utf-8')
    os.utime(td / 'scope' / 'scope.json', (fg.NOW, fg.NOW))
    ctx = fg.collect.load_ctx(fg._args(tmp_path))
    assert kinds(ctx) == ['scope-revised-after-plan']
    snap = fg.collect.build_snapshot(ctx)
    assert snap['header']['problems_open'] >= 1 and snap['header']['scope']['revision'] == 2
    # a scope agent past the call budget
    sub = next((tmp_path / 'home' / '.claude' / 'projects').glob('*/*/subagents'))
    recs = [fg.mf._user(fg.NOW - 3000, 'scope the issue', 'pxs')]
    recs += [fg.mf._asst(fg.NOW - 2990 + i, f'ms{i}', [fg.mf._tu(f'ts{i}', 'Read', file_path='x')]) for i in range(61)]
    (sub / 'agent-ascopeb.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs), encoding='utf-8')
    (sub / 'agent-ascopeb.meta.json').write_text(json.dumps({'agentType': 'scope', 'description': 'scope'}), encoding='utf-8')
    os.utime(sub / 'agent-ascopeb.jsonl', (fg.NOW - 2900, fg.NOW - 2900))
    assert 'scope-over-budget' in kinds(fg.collect.load_ctx(fg._args(tmp_path)))


def test_scope_ref_not_requested(tmp_path, monkeypatch):
    fg._ctx(tmp_path)
    td = next((tmp_path / 'laiath' / '.laiath' / 'tasks').iterdir())
    r17 = HERE.parents[3] / '.laiath' / 'scripts' / 'tests' / 'fixtures' / 'scope' / 'r17'
    scope = json.loads((r17 / 'scope.json').read_text(encoding='utf-8'))
    monkeypatch.delenv('LAIATH_REF_REPOS_LOCK', raising=False)
    (td / 'scope').mkdir()
    for c in scope['components']:
        c['ref_research'] = dict(status='not-needed', reason='no engine counterpart')
    (td / 'scope' / 'scope.json').write_text(json.dumps(scope), encoding='utf-8')
    info = fg.collect.scope_info(fg.collect.load_ctx(fg._args(tmp_path)))
    assert info['ref_status'] == 'not-requested' and info['research_requested'] is False
    scope['components'][0]['ref_research'] = dict(status='none-found', reason='searched')
    (td / 'scope' / 'scope.json').write_text(json.dumps(scope), encoding='utf-8')
    info = fg.collect.scope_info(fg.collect.load_ctx(fg._args(tmp_path)))
    assert info['ref_status'] is None and info['research_requested'] is True
    lock = tmp_path / 'lock.json'
    lock.write_text(json.dumps(dict(repos=[dict(id='llama.cpp', status='fresh')])), encoding='utf-8')
    monkeypatch.setenv('LAIATH_REF_REPOS_LOCK', str(lock))
    assert fg.collect.scope_info(fg.collect.load_ctx(fg._args(tmp_path)))['ref_status'] == {'llama.cpp': 'fresh'}
    # live mode without the env (external run: server.py --artifacts only): the lock in the artifacts dir is used
    monkeypatch.delenv('LAIATH_REF_REPOS_LOCK')
    (tmp_path / 'artifacts' / 'reference-repos.lock.json').write_text(
        json.dumps(dict(repos=[dict(id='vllm', status='fresh')])), encoding='utf-8')
    ctx = fg.collect.load_ctx(fg._args(tmp_path))
    assert ctx.mode == 'live' and fg.collect.scope_info(ctx)['ref_status'] == {'vllm': 'fresh'}


def test_rework_rule_agent_types(tmp_path):
    """Rework is decided by agent type (debug; plan/scope after the first implement), as hra_lib does, not by flow.json flags."""
    import hra_lib
    ctx = _usage_ctx(tmp_path, FIXTURE['agents'])
    te = fg.collect.header(ctx)['token_efficiency']
    assert round(te, 4) == FIXTURE['token_efficiency'] == hra_lib.token_efficiency(ctx.run)
    tot = sum(hra_lib.billable_tokens(a) for a in ctx.run.agents.values())
    assert tot == sum(FIXTURE['billable'].values()) and round(1 - FIXTURE['rework_billable'] / tot, 4) == round(te, 4)


# ---- GGUF-before-scope rows and artifact (display only)
GGUF_HEADS = ("Inputs", "Metadata diff", "Tensor diff", "Layer pattern", "Tokenizer and chat template",
              "Nearest integrated model", "Engine impact", "Kernel impact", "Risks")


def _gguf_task(tmp_path):
    fg._ctx(tmp_path)
    td = next((tmp_path / 'laiath' / '.laiath' / 'tasks').iterdir())
    _set_created(td, createdTs='2026-10-21T00:00:00Z')
    (td / 'prd.md').write_text('enable model.gguf\n', encoding='utf-8')
    return td


def _grows(tmp_path):
    import problems
    return [p for p in problems.compute(fg.collect.load_ctx(fg._args(tmp_path)))['problems']
            if str(p.get('kind', '')).startswith('gguf-')]


def _write_scope(td, **extra):
    r17 = HERE.parents[3] / '.laiath' / 'scripts' / 'tests' / 'fixtures' / 'scope' / 'r17'
    scope = dict(json.loads((r17 / 'scope.json').read_text(encoding='utf-8')), **extra)
    (td / 'scope').mkdir(exist_ok=True)
    (td / 'scope' / 'scope.json').write_text(json.dumps(scope), encoding='utf-8')
    os.utime(td / 'scope' / 'scope.json', (fg.NOW, fg.NOW))


def _write_analysis(td, heads=GGUF_HEADS):
    (td / 'gguf-analysis.md').write_text(''.join(f'## {h}\nbody\n' for h in heads), encoding='utf-8')


def test_gguf_scope_held_row(tmp_path):
    td = _gguf_task(tmp_path)
    r = [x for x in _grows(tmp_path) if x['kind'] == 'gguf-scope-held']
    assert len(r) == 1 and r[0]['state'] == 'info' and f'GGUF-ANALYSIS: .laiath/tasks/{td.name}' in r[0]['impact']
    _write_analysis(td, GGUF_HEADS[:3])  # partial file: still held
    assert [x['kind'] for x in _grows(tmp_path)].count('gguf-scope-held') == 1
    _write_analysis(td)
    assert 'gguf-scope-held' not in [x['kind'] for x in _grows(tmp_path)]


def test_gguf_uncited_row(tmp_path):
    td = _gguf_task(tmp_path)
    _write_analysis(td)
    _write_scope(td)
    r = [x for x in _grows(tmp_path) if x['kind'] == 'gguf-uncited']
    assert len(r) == 1 and r[0]['state'] == 'open'
    _write_scope(td, gguf_analysis='gguf-analysis.md')
    assert 'gguf-uncited' not in [x['kind'] for x in _grows(tmp_path)]
    # post-cutoff task naming no GGUF, complete kept file, scope.json without the field: one row (RT-47/RT-56)
    (td / 'prd.md').write_text('plain task\n', encoding='utf-8')
    _write_scope(td)
    assert [x['kind'] for x in _grows(tmp_path)].count('gguf-uncited') == 1
    # no GGUF and no file: no row
    (td / 'gguf-analysis.md').unlink()
    assert _grows(tmp_path) == []


def _scope_agent(tmp_path, aid, t0, text):
    sub = next((tmp_path / 'home' / '.claude' / 'projects').glob('*/*/subagents'))
    recs = [fg.mf._user(t0, 'scope the issue', 'px' + aid),
            fg.mf._asst(t0 + 50, f'm_{aid}', [fg.mf._tu(f'{aid}_hb', 'SubagentHandback', message=text)])]
    (sub / f'agent-{aid}.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs), encoding='utf-8')
    (sub / f'agent-{aid}.meta.json').write_text(json.dumps({'agentType': 'scope', 'description': 'scope'}), encoding='utf-8')
    os.utime(sub / f'agent-{aid}.jsonl', (t0 + 50, t0 + 50))


def test_gguf_stale_row(tmp_path):
    _gguf_task(tmp_path)
    _scope_agent(tmp_path, 'ascopeg1', fg.NOW - 3000, 'done, no problems')
    assert 'gguf-analysis-stale' not in [x['kind'] for x in _grows(tmp_path)]
    _scope_agent(tmp_path, 'ascopeg2', fg.NOW - 2000, 'GGUF-ANALYSIS-STALE: prd.md changed after gguf-analysis.md')
    r = [x for x in _grows(tmp_path) if x['kind'] == 'gguf-analysis-stale']
    assert len(r) == 1 and r[0]['state'] == 'open' and 'delete gguf-analysis.md' in r[0]['solution']
    assert 're-run scope' in r[0]['solution']
    _scope_agent(tmp_path, 'ascopeg3', fg.NOW - 1000, 'scope written')  # a later report without it: no row (RT-51)
    assert 'gguf-analysis-stale' not in [x['kind'] for x in _grows(tmp_path)]


def test_gguf_artifact_in_scope_info(tmp_path):
    td = _gguf_task(tmp_path)
    _write_scope(td)
    info = lambda: fg.collect.scope_info(fg.collect.load_ctx(fg._args(tmp_path)))  # noqa: E731
    assert info()['gguf_analysis'] is None
    _write_analysis(td, GGUF_HEADS[:2])
    assert info()['gguf_analysis'] == dict(path=f'{td.name}/gguf-analysis.md', complete=False)
    _write_analysis(td)
    assert info()['gguf_analysis'] == dict(path=f'{td.name}/gguf-analysis.md', complete=True)


def test_gguf_spawn_not_plan_l1(tmp_path):
    ctx = _usage_ctx(tmp_path, [dict(aid='aplang1', type='plan', t_offset=0, usage=[])])
    sub = next((tmp_path / 'home' / '.claude' / 'projects').glob('*/*/subagents'))
    f = sub / 'agent-aplang1.jsonl'
    recs = [json.loads(ln) for ln in f.read_text(encoding='utf-8').splitlines()]
    recs[0] = fg.mf._user(fg.NOW - 3600, 'GGUF-ANALYSIS: .laiath/tasks/x\nanalyse model.gguf', 'pxg')
    f.write_text(''.join(json.dumps(r) + '\n' for r in recs), encoding='utf-8')
    os.utime(f, (fg.NOW - 3500, fg.NOW - 3500))
    ctx = fg.collect.load_ctx(fg._args(tmp_path))
    res = flow_state.compute(ctx, _flow())
    nodes = {n['id']: n for n in res['flow']['nodes']}
    assert nodes['gguf']['runs'] == 1 and nodes['gguf']['state'] != 'idle' and nodes['plan']['runs'] == 0
    assert not ctx.cache['flow_acts'].get('plan')
    import problems
    assert 'scope-missing-at-plan' not in [p.get('kind') for p in problems.compute(ctx)['problems']]
