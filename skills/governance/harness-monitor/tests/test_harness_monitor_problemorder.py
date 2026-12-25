# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Problems `last_seen` (plan K1), `ordinal` (K2) and newest-first order (R1-R3, collector half)."""
import json
import os
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
sys.path.insert(0, str(HERE))
import collect  # noqa: E402
import problems  # noqa: E402
import test_harness_monitor_problems as tp  # noqa: E402  (fixture + ctx helpers of the problems suite)

NOW = tp.NOW


def _agent(aid, t0, segments=None, t1=None, seq=None):
    return SimpleNamespace(aid=aid, t0=t0, t1=t1 if t1 is not None else t0, segments=segments or [[t0, None]], seq=seq or [])


def _ctx(tmp_path, agents=(), acts=None, runs=()):
    td = tmp_path / 'task'
    td.mkdir(exist_ok=True)
    if runs:
        (td / 'validation-runs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in runs), encoding='utf-8')
    return SimpleNamespace(task_dir=td, run=SimpleNamespace(agents={a.aid: a for a in agents}), warnings=[],
                           cache={'flow_acts': {'scope': acts or []}}, args=Namespace(laiath=None))


def _drow(aid, started, **kw):
    return dict(id=aid, agent_id=aid, state='open', cases=[], started_at=started, closed_by='', **kw)


def _srow(kind, started=None):
    return dict(id=kind, agent_id=None, kind=kind, state='open', cases=[], started_at=started, closed_by='')


def _pass(case, t, **kw):
    return dict(case=case, timestamp=t, outcome='PASS', **kw)


def _stamped(ctx, rows):
    problems._stamp(ctx, rows)
    return {r['id']: r for r in rows}


@pytest.mark.parametrize('name,agent_kw,row_kw,runs,expect', [
    ('fixing', dict(segments=[[100, None]]), dict(state='fixing'), (), 100),
    ('fixing-t1-grew', dict(segments=[[100, None]], t1=900), dict(state='fixing'), (), 100),
    ('resumed', dict(segments=[[100, 150], [300, None]]), dict(state='fixing'), (), 300),
    ('ended-segment', dict(segments=[[100, 150]]), dict(), (), 150),
    ('handback-no-close', dict(segments=[[100, 180]]), dict(state='open'), (), 180),
    ('fixed-by-pass', dict(segments=[[100, 150]]), dict(state='fixed', cases=['V01'], closed_by='V01 PASS at HEAD'),
     [_pass('V01', 400), _pass('V01', 200), _pass('V01', 50)], 200),
    ('fixed-two-cases', dict(segments=[[100, 150]]),
     dict(state='fixed', cases=['V01', 'V02'], closed_by='V01, V02 PASS at HEAD'),
     [_pass('V01', 200), _pass('V02', 250), _pass('V02', 600)], 250),
    ('fixed-two-cases-one-missing', dict(segments=[[100, 150]]),
     dict(state='fixed', cases=['V01', 'V02'], closed_by='V01, V02 PASS at HEAD'),
     [_pass('V01', 250), _pass('V02', 50)], 150),
    ('probe-ok-no-close',dict(segments=[[100, 150]]), dict(state='fixed', cases=['V01'], closed_by='probe OK'),
     [_pass('V01', 400)], 150),
    ('floored-at-started', dict(segments=[[50, 60]]), dict(), (), 100),
])
def test_last_seen_per_row_kind(tmp_path, name, agent_kw, row_kw, runs, expect):
    a = _agent('d1', 100, **agent_kw)
    ctx = _ctx(tmp_path, [a], runs=runs)
    rows = _stamped(ctx, [dict(_drow('d1', 100), **row_kw)])
    assert rows['d1']['last_seen'] == expect
    assert isinstance(rows['d1']['ordinal'], int)


def test_last_seen_non_debug_rows(tmp_path):
    acts = [dict(t=10, t_end=90, agent=_agent('s1', 10)), dict(t=20, agent=_agent('s2', 20))]
    ctx = _ctx(tmp_path, acts=acts)
    td = ctx.task_dir
    (td / 'scope').mkdir()
    (td / 'gguf-analysis.md').write_text('x', encoding='utf-8')
    (td / 'scope' / 'scope.json').write_text('{}', encoding='utf-8')
    os.utime(td / 'gguf-analysis.md', (777, 777))
    os.utime(td / 'scope' / 'scope.json', (888, 888))
    rows = _stamped(ctx, [_srow('scope-legacy', 40), _srow('scope-over-budget'), _srow('gguf-scope-held'),
                          _srow('gguf-uncited'), _srow('gguf-analysis-stale', 55), _srow('unknown-kind'),
                          _drow('ghost', 100)])
    got = {k: v['last_seen'] for k, v in rows.items()}
    assert got == {'scope-legacy': 40, 'scope-over-budget': 90, 'gguf-scope-held': 777, 'gguf-uncited': 888,
                   'gguf-analysis-stale': 55, 'unknown-kind': None, 'ghost': None}


def test_newest_first_order_ties_and_untimed():
    rows = [dict(id='b', last_seen=50, started_at=5), dict(id='n2', last_seen=None, started_at=None),
            dict(id='a', last_seen=50, started_at=5), dict(id='c', last_seen=50, started_at=9),
            dict(id='top', last_seen=70, started_at=1), dict(id='n1', last_seen=None, started_at=None)]
    keep = list(rows)
    out = problems.newest_first(rows)
    assert [r['id'] for r in out] == ['top', 'c', 'a', 'b', 'n1', 'n2']
    assert rows == keep and rows is not out and [r['id'] for r in rows] == ['b', 'n2', 'a', 'c', 'top', 'n1']


def test_ordinal_first_seen(tmp_path):
    acts = [dict(t=2, agent=_agent('s0', 2)), dict(t=30, agent=_agent('s1', 30))]

    def build(seg_a):
        a, b = _agent('a', 10, segments=seg_a), _agent('b', 20)
        ctx = _ctx(tmp_path, [a, b], acts=acts)
        return _stamped(ctx, [_drow('b', 20), _srow('untimed-row'), _srow('scope-revised-after-plan', 5), _drow('a', 10)])

    rows = build([[10, None]])
    assert {k: v['ordinal'] for k, v in rows.items()} == {'a': 1, 'b': 2, 'scope-revised-after-plan': 3, 'untimed-row': 4}
    moved = build([[900, None]])  # a's last_seen jumps to the top, its ordinal stays
    assert moved['a']['last_seen'] == 900 and moved['a']['ordinal'] == 1
    assert [r['id'] for r in problems.newest_first(list(moved.values()))][0] == 'a'
    # gguf rows take their file mtime as seen_t (DA-69)
    ctx = _ctx(tmp_path, [_agent('a', 10), _agent('b', 20)])
    (ctx.task_dir / 'scope').mkdir(exist_ok=True)
    sj = ctx.task_dir / 'scope' / 'scope.json'
    sj.write_text('{}', encoding='utf-8')
    os.utime(sj, (15, 15))
    g = _stamped(ctx, [_drow('a', 10), _drow('b', 20), _srow('gguf-uncited')])
    assert (g['a']['ordinal'], g['gguf-uncited']['ordinal'], g['b']['ordinal']) == (1, 2, 3)


def test_rerun_and_running_flip_keep_order(tmp_path, monkeypatch):
    runs = [_pass('V01', 150)]
    r = _agent('r', 100, segments=[[100, 120]])
    q = _agent('q', 110, segments=[[160, None]])
    ctx = _ctx(tmp_path, [r, q], runs=runs)
    fixed = dict(_drow('r', 100), state='fixed', cases=['V01'], closed_by='V01 PASS at HEAD')

    def order(rows):
        return [x['id'] for x in problems.newest_first(rows)]

    rows = [dict(fixed), _drow('q', 110)]
    s = _stamped(ctx, rows)
    assert (s['r']['last_seen'], s['q']['last_seen']) == (150, 160) and order(rows) == ['q', 'r']
    with open(ctx.task_dir / 'validation-runs.jsonl', 'a', encoding='utf-8') as f:  # a re-run PASS at 300
        f.write(json.dumps(_pass('V01', 300)) + '\n')
    rows2 = [dict(fixed), _drow('q', 110)]
    s2 = _stamped(ctx, rows2)
    assert s2['r']['last_seen'] == 150 and order(rows2) == ['q', 'r']
    # no PASS record after t0 -> no close_t; a base PASS is ignored
    (ctx.task_dir / 'validation-runs.jsonl').write_text(
        ''.join(json.dumps(x) + '\n' for x in (_pass('V01', 50), _pass('V01', 140, at_base=True))), encoding='utf-8')
    assert _stamped(ctx, [dict(fixed)])['r']['last_seen'] == 120
    # a running/stale flip is not an input
    got = []
    for flag in (True, False):
        monkeypatch.setattr(collect, 'agent_running', lambda *a, _f=flag, **k: _f)
        got.append(_stamped(ctx, [dict(fixed)])['r']['last_seen'])
    assert got[0] == got[1] == 120


def _ids(snap):
    return [p['id'] for p in snap['problems']]


def test_refresh_order_stable_and_state_change_moves_top(tmp_path):
    tp.mf.build(tmp_path, 'debugging', NOW)
    first = collect.build_snapshot(collect.load_ctx(tp._args(tmp_path)))
    again = collect.build_snapshot(collect.load_ctx(tp._args(tmp_path)))
    assert _ids(first) == _ids(again) and 'adbg1' in _ids(first) and 'adbg2' in _ids(first)
    ordinals = {p['id']: p['ordinal'] for p in first['problems']}
    assert sorted(ordinals.values()) == list(range(1, len(ordinals) + 1))
    # a resume of adbg1 (turn end, then a new user record) opens a new segment: its row is first, ordinals stay
    f = next(tmp_path.rglob('agent-adbg1.jsonl'))
    t_end = NOW - 2100 + 110
    end = tp.mf._asst(t_end, 'm_adbg1_end', [{'type': 'text', 'text': 'done'}])
    end['message']['stop_reason'] = 'end_turn'
    resume = tp.mf._user(NOW - 5, 'resume: more work')
    with open(f, 'a', encoding='utf-8', newline='') as fh:
        fh.write(tp.mf._jl([end, resume]))
    moved = collect.build_snapshot(collect.load_ctx(tp._args(tmp_path)))
    assert _ids(moved)[0] == 'adbg1'
    assert {p['id']: p['ordinal'] for p in moved['problems']} == ordinals
