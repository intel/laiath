# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V02 (pure part): session -> handoff entry binding by time window, unbound sessions, cost/duration roll-up."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import epic_view  # noqa: E402

V2 = 'laiath.epic-handoff/v2'
T = epic_view._its('2026-10-28T10:00:00Z')
NOW = T + 3600.0


def _e(stage, session, status, finished, task='tk'):
    e = {'stage': stage, 'session': session, 'task': task, 'status': status, 'commit': None,
         'finished': finished, 'known_limits': [], 'inherits': {'testset': None, 'smoke_cases': []}}
    if task is None:
        e['skip'] = {'reason': 'all perf_session skipped'}
    return e


def _entries(open_last=True):
    """rows: 0 S1 quality (10:00-10:10), 1 S1 perf skipped (zero width), 2 S2 quality (10:10-10:30), 3 S2 perf."""
    last = _e('S2', 'perf', 'pending', None) if open_last else _e('S2', 'perf', 'completed', '2026-10-28T10:50:00Z')
    return [_e('S1', 'quality', 'completed', '2026-10-28T10:10:00Z'),
            _e('S1', 'perf', 'skipped', '2026-10-28T10:10:00Z', task=None),
            _e('S2', 'quality', 'completed', '2026-10-28T10:30:00Z'), last]


def _build(tmp_path, sessions, entries=None, now=NOW):
    parent = tmp_path / 'ep'
    parent.mkdir(parents=True, exist_ok=True)
    h = {'schema': V2, 'roadmap_confirmed': {'at': '2026-10-28T10:00:00Z', 'by': 'u'},
         'stages': entries if entries is not None else _entries()}
    (parent / 'handoff.json').write_text(json.dumps(h), encoding='utf-8')
    return epic_view.build(parent, parent, lambda: sessions, now)


def _s(sid, first, last=None, cost='x', aux='x'):
    c = 0.1 if cost == 'x' else cost
    return {'sid': sid, 'first_ts': first, 'last_ts': first + 60 if last is None else last,
            'cost_usd': c, 'cost_usd_incl_aux': c + 0.05 if aux == 'x' and c is not None else (None if aux == 'x' else aux)}


def _sids(row):
    return [s['sid'] for s in row['sessions']]


def test_session_binds_by_first_ts(tmp_path):
    out = _build(tmp_path, [_s('a', T + 60), _s('b', T + 700), _s('c', T + 2000),
                            _s('straddle', T + 590, T + 900)])
    r = out['rows']
    assert _sids(r[0]) == ['a', 'straddle'] and _sids(r[2]) == ['b'] and _sids(r[3]) == ['c']
    assert r[1]['sessions'] == [] and r[1]['cost_usd'] is None and r[1]['duration_s'] == 0.0
    st = next(s for s in r[0]['sessions'] if s['sid'] == 'straddle')
    assert st['duration_s'] == 310.0
    assert r[0]['window'] == {'start': T, 'end': T + 600}
    assert out['unbound']['sessions'] == 0
    assert out['total']['sessions'] == 4


def test_open_entry_window_ends_now(tmp_path):
    out = _build(tmp_path, [_s('at-now', NOW), _s('future', NOW + 1)])
    r = out['rows']
    assert r[3]['window'] == {'start': T + 1800, 'end': NOW}
    assert _sids(r[3]) == ['at-now']
    assert out['unbound']['sessions'] == 1


def test_unbound_sessions_reported(tmp_path):
    ss = [_s('before', T - 5), dict(_s('nots', 0.0), first_ts=None), _s('in', T + 10)]
    out = _build(tmp_path, ss)
    assert out['unbound']['sessions'] == 2 and out['unbound']['cost_usd'] == 0.2
    assert out['total']['sessions'] == 1 and out['total']['cost_usd'] == 0.1
    assert round(out['total']['cost_usd'] + out['unbound']['cost_usd'], 4) == 0.3
    assert out['total']['cost_usd_incl_aux'] == 0.15


def test_two_sessions_one_window_sum(tmp_path):
    out = _build(tmp_path, [_s('a', T + 10, T + 70, cost=0.1), _s('b', T + 100, T + 400, cost=0.2),
                            _s('c', T + 2000, T + 2100, cost=0.3)])
    r = out['rows']
    assert r[0]['cost_usd'] == 0.3 and r[0]['duration_s'] == 360.0 and r[0]['cost_missing'] == 0
    assert out['stages'][0]['cost_usd'] == 0.3 and out['stages'][0]['duration_s'] == 360.0
    assert out['stages'][1]['cost_usd'] == 0.3
    assert out['total']['cost_usd'] == 0.6 and out['total']['duration_s'] == 360.0 + 100.0


def test_mixed_none_cost_partial(tmp_path):
    out = _build(tmp_path, [_s('a', T + 10, cost=0.1), _s('b', T + 20, cost=None),
                            _s('c', T + 700, cost=None), _s('d', T - 1, cost=None)])
    r = out['rows']
    assert r[0]['cost_usd'] == 0.1 and r[0]['cost_missing'] == 1
    assert r[2]['cost_usd'] is None and r[2]['cost_missing'] == 1
    assert out['stages'][0]['cost_usd'] == 0.1 and out['stages'][0]['cost_missing'] == 1
    assert out['stages'][1]['cost_usd'] is None and out['stages'][1]['cost_missing'] == 1
    assert out['total']['cost_usd'] == 0.1 and out['total']['cost_missing'] == 2
    assert out['unbound']['cost_usd'] is None and out['unbound']['cost_missing'] == 1
    # no session at all: None, nothing missing
    none = _build(tmp_path, [])
    assert none['total']['cost_usd'] is None and none['total']['cost_missing'] == 0
    assert none['unbound'] == dict(sessions=0, cost_usd=None, cost_missing=0)


def test_after_last_window_and_boundary(tmp_path):
    # every entry completed: a session after the last finished (10:50) is unbound
    done = _entries(open_last=False)
    out = _build(tmp_path, [_s('late', T + 3000 + 1), _s('last-edge', T + 3000)], entries=done)
    assert _sids(out['rows'][3]) == ['last-edge'] and out['unbound']['sessions'] == 1
    assert out['rows'][3]['window'] == {'start': T + 1800, 'end': T + 3000}
    # first_ts equal to finished is inclusive; the zero-width skipped row takes nothing
    out = _build(tmp_path, [_s('exact', T + 600), _s('ms-after', T + 600.5)])
    r = out['rows']
    assert _sids(r[0]) == ['exact'] and _sids(r[2]) == ['ms-after'] and r[1]['sessions'] == []
    assert out['unbound']['sessions'] == 0


def test_unparsable_finished_row_warning(tmp_path):
    ents = _entries()
    ents[0]['finished'] = 'not-a-date'
    out = _build(tmp_path, [_s('a', T + 10)], entries=ents)
    assert out['rows'][0]['window'] is None and out['rows'][0]['sessions'] == []
    assert any('S1/quality' in w and 'finished unparsable' in w for w in out['warnings'])
    assert out['unbound']['sessions'] == 1
