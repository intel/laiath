# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""R17 / C-OWNER: a ledger item with a registered owner binds only agents of that type (all three bind paths)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import test_harness_monitor_fix24 as f24  # noqa: E402

BRIEF = 'WP-BRIEF: x/wp/WP1.md\n'


def _setup(tmp_path, monkeypatch, mutate, prompts, running=(), cut_after=()):
    """Fixture run with every item pending and unbound; `mutate(items)` edits the ledger; returns (ctx, rows())."""
    f24._ctx(tmp_path)
    ledger = tmp_path / 'home/.claude/harness_resolve/subtasks_123.json'
    d = json.loads(ledger.read_text(encoding='utf-8'))
    for it in d['items'].values():
        it.update(status='pending', agent_calls={}, started_at=None, ended_at=None, evidence=None)
    mutate(d['items'])
    ledger.write_text(json.dumps(d), encoding='utf-8')
    if cut_after:
        t0 = max(collect.load_ctx(f24._args(tmp_path)).run.agents[a].t0 for a in cut_after)
        td = tmp_path / 'laiath/.laiath/tasks/09-99-demo/task.json'
        tj = json.loads(td.read_text(encoding='utf-8'))
        tj['createdTs'] = t0 + 1
        td.write_text(json.dumps(tj), encoding='utf-8')
    ctx = collect.load_ctx(f24._args(tmp_path))
    monkeypatch.setattr(collect, 'agent_running', lambda a, *x, **k: a.aid in running)
    monkeypatch.setattr(collect, 'first_prompt',
                        lambda p: prompts.get(Path(str(p)).stem.replace('agent-', ''), '') if p else '')
    return ctx, lambda c=None: {r['id']: r for r in collect.subtask_rows(c or ctx)['rows']}


def _t1(items, owner='implement', **kw):
    if owner is None:
        del items['t1']['owner']
    else:
        items['t1']['owner'] = owner
    items['t1'].update(kw)


def test_owner_mismatch_unbound(tmp_path, monkeypatch):
    ctx, rows = _setup(tmp_path, monkeypatch, _t1, {'ares1': BRIEF})
    base = rows()['t1']
    ctx0, rows0 = _setup(tmp_path, monkeypatch, _t1, {})
    want = rows0(ctx0)['t1']
    assert base == want and base['status'] == 'pending'
    for k in ('status', 'started_at', 'duration_s', 'cost_usd', 'agent_type'):
        assert base[k] == want[k]
    assert base['agent_type'] == 'implement'
    # running variant: the research agent is listed on its own, the item stays not running
    ctx, rows = _setup(tmp_path, monkeypatch, _t1, {'ares1': BRIEF}, running=('ares1',))
    r = rows()['t1']
    assert r['running'] is False and r['status'] == 'pending'
    cur = [c for c in collect.build_snapshot(ctx)['header']['current_agents'] if c['type'] == 'research']
    assert cur and cur[0]['running_s'] > 0


def test_owner_match_bound(tmp_path, monkeypatch):
    ctx, rows = _setup(tmp_path, monkeypatch, _t1, {'aimpl1': BRIEF})
    r = rows()['t1']
    assert r['status'] == 'completed' and r['duration_s'] is not None and r['agent_type'] == 'implement'


def test_owner_subtask_line_mismatch(tmp_path, monkeypatch):
    ctx, rows = _setup(tmp_path, monkeypatch, _t1, {'achk1': 'SUBTASK: t1\nreview\n'})
    r = rows()['t1']
    assert r['status'] == 'pending' and r['duration_s'] is None and r['agent_type'] == 'implement'


def test_owner_absent_binds_as_before(tmp_path, monkeypatch):
    ctx, rows = _setup(tmp_path, monkeypatch, lambda i: _t1(i, owner=None),
                       {'aimpl1': 'SUBTASK: t1\n' + BRIEF, 'ares2': BRIEF})
    r = rows()['t1']
    ag = ctx.run.agents
    assert r['agent_type'] == 'implement,research'
    assert r['started_at'] == min(ag['aimpl1'].t0, ag['ares2'].t0)


def test_owner_main_binds_as_before(tmp_path, monkeypatch):
    def mk(owner):
        return lambda i: _t1(i, owner=owner, brief='wp/WP1.md', agent_calls={'aimpl1': 5})
    ctx, rows = _setup(tmp_path, monkeypatch, mk('main'), {'aimpl1': BRIEF})
    got = rows()['t1']
    ctx0, rows0 = _setup(tmp_path, monkeypatch, mk(None), {'aimpl1': BRIEF})
    want = rows0(ctx0)['t1']
    assert {k: v for k, v in got.items() if k != 'owner'} == {k: v for k, v in want.items() if k != 'owner'}
    assert got['agent_type'] == 'implement' and got['status'] == 'completed'
    ctx, rows = _setup(tmp_path, monkeypatch, lambda i: _t1(i, owner='main'), {'adbg1': 'SUBTASK: t1\ndebug\n'})
    r = rows()['t1']
    assert r['agent_type'] == 'debug' and r['status'] == 'completed'


def test_owner_agent_calls_path(tmp_path, monkeypatch):
    # research agent started before the task cut (its prompt is not read), named in agent_calls
    ctx, rows = _setup(tmp_path, monkeypatch, lambda i: _t1(i, agent_calls={'ares1': 4, 'agent-zzzz-missing.jsonl': 3}),
                       {}, cut_after=('ares1',))
    got = rows()['t1']
    ctx0, rows0 = _setup(tmp_path, monkeypatch, _t1, {}, cut_after=('ares1',))
    assert got == rows0(ctx0)['t1'] and got['status'] == 'pending'
    ctx, rows = _setup(tmp_path, monkeypatch, lambda i: _t1(i, agent_calls={'aimpl1': 4, 'agent-zzzz-missing.jsonl': 3}),
                       {}, cut_after=('aimpl1',))
    r = rows()['t1']
    assert r['agent_type'] == 'implement' and r['status'] == 'completed'


def _autoclose(who, aid='ares1'):
    def mut(items):
        _t1(items, status='completed', ended_at='2030-01-01T00:00:00Z',
            evidence=f'auto: {who} {aid} returned, 4 calls, transcript x', agent_calls={aid: 4})
    return mut


def test_owner_autoclose_mismatch_ignored(tmp_path, monkeypatch):
    ctx, rows = _setup(tmp_path, monkeypatch, _autoclose('research'), {})
    r = rows()['t1']
    assert r['status'] == 'pending' and r['duration_s'] is None and r['cost_usd'] is None
    assert r['agent_type'] == 'implement'
    ctx, rows = _setup(tmp_path, monkeypatch, _autoclose('implement', 'aimpl1'), {})
    assert rows()['t1']['status'] == 'completed'


RESUME = 'The coordinator sent a message while you were working:\nSUBTASK: t2. Re-run the check\n\nAddress this before completing your current task.'


def _resume_rows(tmp_path, monkeypatch, later_text, meta=True):
    """Real transcript lines, no first_prompt monkeypatch: ares1 starts bound to t1, then gets a later user record."""
    f24._ctx(tmp_path)
    ledger = tmp_path / 'home/.claude/harness_resolve/subtasks_123.json'
    d = json.loads(ledger.read_text(encoding='utf-8'))
    for k in ('t1', 't2'):
        d['items'][k].update(status='pending', agent_calls={}, started_at=None, ended_at=None, evidence=None)
        d['items'][k].pop('owner', None)
        d['items'][k].pop('brief', None)
    ledger.write_text(json.dumps(d), encoding='utf-8')
    ctx = collect.load_ctx(f24._args(tmp_path))
    p = collect.agent_path(ctx, 'ares1')
    lines = p.read_text(encoding='utf-8').splitlines()
    first = json.loads(lines[0])
    assert first['type'] == 'user'
    first['message']['content'] = [{'type': 'text', 'text': 'SUBTASK: t1\nLevel-2 fact card 1'}]
    lines[0] = json.dumps(first)
    rec = {'type': 'user', 'message': {'role': 'user', 'content': later_text}}
    if meta:
        rec.update(isMeta=True, origin={'kind': 'coordinator'})
    tool_res = {'type': 'user', 'message': {'role': 'user', 'content': [
        {'type': 'tool_result', 'tool_use_id': 'x', 'content': 'SUBTASK: t9\nignored'}]}}
    p.write_text('\n'.join(lines + [json.dumps(tool_res), json.dumps(rec)]) + '\n', encoding='utf-8')
    ctx = collect.load_ctx(f24._args(tmp_path))
    monkeypatch.setattr(collect, 'agent_running', lambda a, *x, **k: a.aid == 'ares1')
    return {r['id']: r for r in collect.subtask_rows(ctx)['rows']}


def test_resume_binds_latest_subtask(tmp_path, monkeypatch):
    # real resume shape: the id is `t2`, not `t2.`; the item of the first prompt no longer has a live agent
    rows = _resume_rows(tmp_path / 'a', monkeypatch, RESUME)
    assert rows['t2']['running'] is True
    assert rows['t1']['running'] is False
    # standalone-line arm (plain user text, no isMeta marker)
    rows = _resume_rows(tmp_path / 'b', monkeypatch, 'SUBTASK: t2\nRe-run', meta=False)
    assert rows['t2']['running'] is True
    assert rows['t1']['running'] is False
