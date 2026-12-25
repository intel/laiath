# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""FIX24: agent end detection (end_turn / notification), subtask times+duration+status, pre-promote fix counts."""
import importlib.util
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
NOW = 1_800_000_000.0
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import hra_lib  # noqa: E402

spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)


def _rec(typ, ts='2026-10-15T00:00:00Z', **kw):
    return json.dumps(dict(type=typ, timestamp=ts, **kw))


def _asst(stop, blocks, mid='m1'):
    return _rec('assistant', message=dict(id=mid, model='x', stop_reason=stop, content=blocks, usage={}))


def _load(tmp_path, lines, name='a1'):
    p = tmp_path / f'agent-{name}.jsonl'
    p.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    os.utime(p, (NOW - 60, NOW - 60))
    return hra_lib._load_agent(name, p, {'agentType': 'check'}), p


_TEXT = [{'type': 'text', 'text': 'done'}]
_TOOL = [{'type': 'tool_use', 'id': 'tu1', 'name': 'Bash', 'input': {}}]


def test_end_turn_agent_not_running(tmp_path):
    ag, p = _load(tmp_path, [_asst('end_turn', _TEXT)])
    assert collect.agent_running(ag, p, NOW) is False


def test_pending_tool_use_still_running(tmp_path):
    ag, p = _load(tmp_path, [_asst('tool_use', _TOOL)])
    assert collect.agent_running(ag, p, NOW) is True


def test_notification_ends_agent(tmp_path):
    ag, p = _load(tmp_path, [_asst('tool_use', _TOOL)])
    main = tmp_path / 'main.jsonl'
    note = '<task-notification>\n<task-id>a1</task-id>\n<status>completed</status>\n</task-notification>'
    main.write_text(_rec('user', ts='2026-10-15T00:05:00Z', message=dict(role='user', content=note)) + '\n',
                    encoding='utf-8')
    run = Namespace(agents={'a1': ag})
    collect.mark_notified(run, main)
    assert ag.notified_at is not None and collect.agent_running(ag, p, NOW) is False
    # an agent that kept writing after the notification (resumed) is running again
    ag.t1 = ag.notified_at + 100
    assert collect.agent_running(ag, p, NOW) is True


def test_sync_agent_result_ends_agent_but_async_ack_does_not(tmp_path):
    a1, _ = _load(tmp_path, [_asst('tool_use', _TOOL)], 'a1')
    a2, _ = _load(tmp_path, [_asst('tool_use', _TOOL)], 'a2')
    blocks = [dict(type='tool_result', tool_use_id='x', content=[dict(type='text', text='report\nagentId: a1 (x)')]),
              dict(type='tool_result', tool_use_id='y',
                   content=[dict(type='text', text='Async agent launched successfully.\nagentId: a2 (x)')])]
    main = tmp_path / 'main.jsonl'
    main.write_text(_rec('user', ts='2026-10-15T00:05:00Z', message=dict(role='user', content=blocks)) + '\n',
                    encoding='utf-8')
    collect.mark_notified(Namespace(agents={'a1': a1, 'a2': a2}), main)
    assert getattr(a1, 'notified_at', None) is not None and getattr(a2, 'notified_at', None) is None


def _args(root):
    return Namespace(home=root / 'home', laiath=root / 'laiath', artifacts=root / 'artifacts', dump=None, work=None,
                     path_map=f'/work/laiath={root / "laiath"},/work/home={root / "home"}', now=NOW, issue=123,
                     build=9, run_url='http://j/9', env='e', model='m', timeout_h='2', cost_limit='50')


def _ctx(tmp_path):
    mf.build(tmp_path, 'debugging', NOW)
    return collect.load_ctx(_args(tmp_path))


def test_subtask_times_duration_status_from_agent(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    ledger = tmp_path / 'home/.claude/harness_resolve/subtasks_123.json'
    d = json.loads(ledger.read_text(encoding='utf-8'))
    for it in d['items'].values():
        it['status'] = 'pending'
    ledger.write_text(json.dumps(d), encoding='utf-8')
    ctx = collect.load_ctx(_args(tmp_path))
    monkeypatch.setattr(collect, 'agent_running', lambda *a, **k: False)
    rows = collect.subtask_rows(ctx)['rows']
    matched = [r for r in rows if r['status'] == 'completed']
    assert matched, 'ended matched agents turn a pending ledger row into completed'
    for r in matched:
        assert r['started_at'] is not None and r['ended_at'] is not None
        assert abs(r['duration_s'] - (r['ended_at'] - r['started_at'])) < 0.11
    assert all(r['status'] == 'pending' for r in rows if r not in matched)
    keys = [r['started_at'] if r['started_at'] is not None else collect._its(
        d['items'][r['id']].get('created_at')) for r in rows]
    assert keys == sorted(keys, reverse=True)


def test_pending_rows_count_fix_verify_records(tmp_path):
    ctx = _ctx(tmp_path)
    td = ctx.task_dir
    (td / 'validation-status.json').write_text(json.dumps(dict(taxonomy={'a': {'b': [
        dict(id='C01', state='fresh', last_outcome='PASS', pid='ci/t1-unit')]}})), encoding='utf-8')
    (td / 'validation-runs.jsonl').write_text('', encoding='utf-8')
    recs = [dict(case='C01', outcome='FAIL', timestamp='2026-10-15T00:00:01+00:00'),
            dict(case='C01', outcome='PASS', timestamp='2026-10-15T00:00:09+00:00')]
    (td / 'validation-pending.jsonl').write_text('\n'.join(json.dumps(r) for r in recs) + '\n', encoding='utf-8')
    rows = collect.validation_rows(collect.load_ctx(_args(tmp_path)))['pending']['rows']
    r = [x for x in rows if x['id'] == 'C01'][0]
    assert r['fix_count'] == 1 and r['run_count'] == 2


def test_history_records_count_in_committed_fix_and_run_counts(tmp_path):
    ctx = _ctx(tmp_path)
    td = ctx.task_dir
    (td / 'validation-status.json').write_text(json.dumps(dict(taxonomy={'a': {'b': [
        dict(id='C01', state='fresh', last_outcome='PASS', pid='ci/t1-unit')]}})), encoding='utf-8')
    (td / 'validation-runs.jsonl').write_text(json.dumps(
        dict(case='C01', outcome='PASS', timestamp='2026-10-15T00:00:09+00:00')) + '\n', encoding='utf-8')
    hist = td / 'validation-pending-history.jsonl'
    recs = [dict(case='C01', outcome='FAIL', timestamp='2026-10-15T00:00:01+00:00', dropped_at='x', dropped_reason='y'),
            dict(case='C01', outcome='FAIL', timestamp='2026-10-15T00:00:02+00:00', at_base=True)]
    hist.write_text('\n'.join(json.dumps(r) for r in recs) + '\n', encoding='utf-8')

    def row():
        rows = collect.validation_rows(collect.load_ctx(_args(tmp_path)))['committed']['rows']
        return [x for x in rows if x['id'] == 'C01'][0]
    r = row()
    assert r['fix_count'] == 1 and r['run_count'] == 2  # at_base record not counted
    hist.unlink()
    r = row()
    assert r['fix_count'] == 0 and r['run_count'] == 1
