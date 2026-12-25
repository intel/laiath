# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""L23: subtask table shows running items (agent_running pending-tool window, ended flag, sim S4/S11/S12)."""
import importlib.util
import json
import os
import re
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
sys.path.insert(0, str(HM))
import collect  # noqa: E402
import hra_lib  # noqa: E402

_spec = importlib.util.spec_from_file_location('harness_sim', HERE / 'harness_sim.py')
hs = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hs)


def _agent(unanswered, handback=None):
    seq = [(0, 'Bash', {}, 'm1')]
    tu = {'t1': ('Bash', {})}
    results = {} if unanswered else {'t1': (False, 'ok')}
    if handback:
        seq.append((1, 'SubagentHandback', {'message': handback}, 'm2'))
    return SimpleNamespace(aid='a1', seq=seq, tu=tu, results=results)


@pytest.mark.parametrize('age', [300, 900, 1500])
@pytest.mark.parametrize('unanswered', [False, True])
@pytest.mark.parametrize('ended', [False, True])
def test_agent_running_matrix(tmp_path, age, unanswered, ended):
    p = tmp_path / 'agent-a1.jsonl'
    p.write_text('{}', encoding='utf-8')
    import os
    now = 1_800_000_000.0
    os.utime(p, (now - age, now - age))
    want = (not ended) and (age == 300 or (age == 900 and unanswered))
    assert collect.agent_running(_agent(unanswered), p, now, ended=ended) is want
    assert collect.agent_running(_agent(unanswered, handback='done'), p, now, ended=ended) is False


def test_agent_running_missing_path_or_mtime(tmp_path):
    assert collect.agent_running(_agent(True), None, 1.0) is False
    assert collect.agent_running(_agent(True), tmp_path / 'nope.jsonl', 1.0) is False


def test_resolve_ended():
    assert collect.resolve_ended(SimpleNamespace(layout={'resolve_meta': Path('x')})) is True
    assert collect.resolve_ended(SimpleNamespace(layout={'resolve_meta': None})) is False
    assert collect.resolve_ended(SimpleNamespace(layout={})) is False


def _snap(name, tmp_path):
    sim = hs.build_scenario(name, tmp_path / name)
    r = sim.root
    args = Namespace(home=r / 'home', laiath=r / 'laiath', artifacts=r / 'artifacts', dump=None, work=None,
                     path_map=f'/work/laiath={r / "laiath"},/work/home={r / "home"}', now=sim.now + 1, issue=123,
                     build=9, run_url='http://j/9', env='ptl-linux', model='m', timeout_h='2', cost_limit='50')
    return collect.build_snapshot(collect.load_ctx(args))


def _rows(snap):
    return {r['id']: r for r in snap['subtasks']['rows']}


def test_sim_s4_debug_row_running(tmp_path):
    rows = _rows(_snap('S4', tmp_path))
    assert rows['t5']['status'] == 'running' and rows['t5']['running'] is True
    assert [i for i, r in rows.items() if r['running']] == ['t5']


def test_sim_s11_running_and_finished_debug(tmp_path):
    rows = _rows(_snap('S11', tmp_path))
    assert rows['t6']['status'] == 'running'
    assert rows['t5']['running'] is False and rows['t5']['status'] == 'completed'


def test_sim_s12_three_running(tmp_path):
    snap = _snap('S12', tmp_path)
    rows = _rows(snap)
    assert {i: rows[i]['status'] for i in ('t1', 't2', 't3')} == {'t1': 'running', 't2': 'running', 't3': 'running'}
    assert sorted(a['type'] for a in snap['header']['current_agents']) == ['implement', 'implement', 'runner']


def test_sim_s7_finished_nothing_running(tmp_path):
    snap = _snap('S7', tmp_path)
    assert not [r for r in snap['subtasks']['rows'] if r['running']]
    assert snap['header']['current_agents'] == []


def test_every_agent_running_call_passes_ended():
    for f in HM.glob('*.py'):
        txt = f.read_text(encoding='utf-8')
        for m in re.finditer(r'(?<!def )\bagent_running\(', txt):
            depth, i = 1, m.end()
            while depth and i < len(txt):
                depth += {'(': 1, ')': -1}.get(txt[i], 0)
                i += 1
            assert 'ended=' in txt[m.end():i], f'{f.name}: {txt[m.start():m.start() + 60]}'


# ----------------------------------------------------------------------------- L37: teammates, terminal subtasks

def _rec(typ, **kw):
    return json.dumps(dict(type=typ, timestamp='2026-10-15T00:00:00Z', **kw))


def _asst(stop, blocks):
    return _rec('assistant', message=dict(id='m' + str(len(blocks)) + str(stop), model='x', stop_reason=stop,
                                          content=blocks, usage={}))


def _load(tmp_path, name, lines, kind='in_process_teammate'):
    p = tmp_path / f'agent-{name}.jsonl'
    p.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    meta = {'agentType': 'implement', 'description': 'd'}
    if kind:
        meta['taskKind'] = kind
    (tmp_path / f'agent-{name}.meta.json').write_text(json.dumps(meta), encoding='utf-8')
    return hra_lib._load_agent(name, p, meta), p


_NOW = 1_800_000_000.0
_TEXT = [{'type': 'text', 'text': 'done'}]
_TOOL = [{'type': 'tool_use', 'id': 'tu1', 'name': 'Bash', 'input': {}}]
_USER = _rec('user', message=dict(role='user', content='<teammate-message>go</teammate-message>'))
_NOISE = [_rec('api-request'), _rec('attachment')]


def _running(ag, p):
    os.utime(p, (_NOW - 60, _NOW - 60))
    return collect.agent_running(ag, p, _NOW)


def test_teammate_turn_ended_not_running(tmp_path):
    ag, p = _load(tmp_path, 'a', [_asst('end_turn', _TEXT)] + _NOISE)
    assert ag.kind == 'in_process_teammate' and ag.turn_ended is True
    assert _running(ag, p) is False


def test_teammate_woken_by_user_message_running(tmp_path):
    ag, p = _load(tmp_path, 'a', [_asst('end_turn', _TEXT), _USER] + _NOISE)
    assert ag.turn_ended is False
    assert _running(ag, p) is True


def test_teammate_unanswered_tool_use_running(tmp_path):
    ag, p = _load(tmp_path, 'a', [_asst('tool_use', _TOOL)] + _NOISE)
    assert ag.turn_ended is False
    assert _running(ag, p) is True


def test_non_teammate_end_turn_not_running(tmp_path):
    # FIX24: headless agents never hand back; an end_turn record with no tool_use after it means finished
    ag, p = _load(tmp_path, 'a', [_asst('end_turn', _TEXT)] + _NOISE, kind=None)
    assert ag.kind is None and ag.turn_ended is True
    assert _running(ag, p) is False


def test_turn_ended_absent_from_current_agents(tmp_path):
    sim = hs.build_scenario('S12', tmp_path / 'S12')
    r = sim.root
    args = Namespace(home=r / 'home', laiath=r / 'laiath', artifacts=r / 'artifacts', dump=None, work=None,
                     path_map=f'/work/laiath={r / "laiath"},/work/home={r / "home"}', now=sim.now + 1, issue=123,
                     build=9, run_url='http://j/9', env='ptl-linux', model='m', timeout_h='2', cost_limit='50')
    ctx = collect.load_ctx(args)
    for a in ctx.run.agents.values():
        a.kind, a.turn_ended = 'in_process_teammate', True
        a.results.update({t: (False, '') for t in a.tu})
    snap = collect.build_snapshot(ctx)
    assert snap['header']['current_agents'] == []


@pytest.mark.parametrize('status,running', [('completed', False), ('done', False), ('cancelled', False),
                                            ('in_progress', True)])
def test_subtask_terminal_status_not_running(monkeypatch, status, running):
    agent = SimpleNamespace(aid='a1', type='implement', t0=None)
    run = SimpleNamespace(agents={'a1': agent})
    ctx = SimpleNamespace(run=run, now=0.0, cache={})
    items = {'t1': dict(id='t1', status=status, owner='implement', kind='implement', created_at=None)}
    monkeypatch.setattr(collect, '_find_ledger', lambda c: items)
    monkeypatch.setattr(collect, 'cost_reqs', lambda c: ([], None))
    monkeypatch.setattr(collect, 'agent_path', lambda c, a: None)
    monkeypatch.setattr(collect, 'first_prompt', lambda p: 'SUBTASK: t1')
    monkeypatch.setattr(collect, 'resolve_ended', lambda c: False)
    monkeypatch.setattr(collect, 'agent_running', lambda *a, **k: True)
    row = collect.subtask_rows(ctx)['rows'][0]
    assert row['running'] is running
    assert row['status'] == ('running' if running else status)


def test_user_stopped_agent_not_running(tmp_path):
    ag, p = _load(tmp_path, 'a', [_asst('tool_use', _TOOL)] + _NOISE, kind=None)
    ag.desc, ag.t0, ag.notified_at = 'X', 100.0, None
    assert _running(ag, p) is True
    other = SimpleNamespace(desc='Z', t0=100.0, notified_at=None)
    run = SimpleNamespace(agents={'a': ag, 'z': other})
    main = tmp_path / 'main.jsonl'
    msg = '2 background agents were stopped by the user: "X", "Y"'
    main.write_text('\n'.join([
        json.dumps(dict(type='user', timestamp='2026-10-15T00:00:00Z', message=dict(role='user', content=[{'type': 'text', 'text': msg}]))),
        json.dumps(dict(type='attachment', timestamp='2026-10-15T00:00:01Z', attachment=dict(type='queued_command', prompt=msg.replace('X', 'Z')))),
    ]) + '\n', encoding='utf-8')
    collect.mark_notified(run, str(main))
    assert ag.notified_at is not None and other.notified_at is not None
    assert _running(ag, p) is False
