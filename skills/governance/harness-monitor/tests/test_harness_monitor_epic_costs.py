# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V02 (cost part): per-session cost fold over the events file, sessions_fn, foreign cwd, failure path.
Expected values are summed from the raw synthetic events list by the tests, never from sessions_fn / epic_view output."""
import json
import os
import sys
from pathlib import Path

import pytest
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import epic_view  # noqa: E402
import hra_lib  # noqa: E402

V2 = 'laiath.epic-handoff/v2'
T0 = epic_view._its('2026-10-28T10:00:00Z')
NOW = T0 + 3600.0
CWD = 'C:/proj'

M = '11111111-1111-1111-1111-111111111111'    # bound to row 0
U = '22222222-2222-2222-2222-222222222222'    # before the first window: unbound
N = '33333333-3333-3333-3333-333333333333'    # no events
X = '44444444-4444-4444-4444-444444444444'    # only aux (haiku_summary) requests
C1 = '55555555-5555-5555-5555-555555555555'   # chained pair, row 1
C2 = '66666666-6666-6666-6666-666666666666'
GHOST = '77777777-7777-7777-7777-777777777777'  # in events only, no transcript
AUX = 'haiku_summary'

EVENTS = [
    (M, 0.10, 'repl_main_thread'), (M, 0.20, 'repl_main_thread'), (M, 0.05, AUX),
    (U, 0.30, 'repl_main_thread'),
    (X, 0.07, AUX), (X, 0.01, AUX),
    (C1, 0.40, 'repl_main_thread'), (C2, 0.60, 'repl_main_thread'), (C2, 0.02, AUX),
    (GHOST, 9.0, 'repl_main_thread'),
]


def _raw(sid, aux):
    """(real, incl_aux) from the raw events list, None when the sid has no request."""
    rows = [(c, q) for s, c, q in EVENTS if s == sid]
    if not rows:
        return None
    return (round(sum(c for c, q in rows if q != AUX), 4), round(sum(c for c, _ in rows), 4))[1 if aux else 0]


def _iso(t):
    return epic_view.datetime.fromtimestamp(t, epic_view.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.000Z')


def _transcript(d, sid, first, cwd=CWD, extra=None):
    p = d / f'{sid}.jsonl'
    recs = [{'type': 'user', 'timestamp': _iso(first), 'cwd': cwd}] + (extra or [])
    p.write_text(''.join(json.dumps(r) + '\n' for r in recs), encoding='utf-8')
    os.utime(p, (first + 60, first + 60))
    return p


def _world(tmp_path, events=EVENTS, with_events=True, foreign=None):
    pd = tmp_path / 'projects'
    pd.mkdir()
    mp = _transcript(pd, M, T0 + 60)
    _transcript(pd, U, T0 - 3600)
    _transcript(pd, N, T0 + 120)
    _transcript(pd, X, T0 + 180)
    _transcript(pd, C1, T0 + 1200, extra=[{'type': 'continued-in', 'continuedInSessionId': C2}])
    _transcript(pd, C2, T0 + 1500)
    if foreign:
        _transcript(pd, foreign, T0 + 240, cwd='D:/other')
    sub = pd / M / 'subagents'
    sub.mkdir(parents=True)
    (sub / 'agent-aaa.jsonl').write_text(json.dumps({'type': 'user', 'timestamp': _iso(T0 + 70), 'cwd': CWD}) + '\n', encoding='utf-8')
    ev = None
    if with_events:
        ev = tmp_path / 'events.ndjson'
        with open(ev, 'w', encoding='utf-8') as f:
            for s, c, q in events:
                f.write(json.dumps({'event': 'api_request', 'attributes': {'session.id': s, 'cost_usd': c, 'query_source': q}}) + '\n')
            f.write(json.dumps({'event': 'user_prompt', 'attributes': {'session.id': M}}) + '\n')
    return SimpleNamespace(args=SimpleNamespace(projects_dir=str(pd)), layout={'events': ev, 'main_jsonl': mp},
                           task_dir=None, now=NOW, cache={})


def _handoff(tmp_path):
    parent = tmp_path / 'ep'
    parent.mkdir()

    def e(sess, status, fin):
        return {'stage': 'S1', 'session': sess, 'task': 'tk-' + sess, 'status': status, 'commit': None, 'finished': fin,
                'known_limits': [], 'inherits': {'testset': None, 'smoke_cases': []}}
    h = {'schema': V2, 'roadmap_confirmed': {'at': '2026-10-28T10:00:00Z', 'by': 'u'},
         'stages': [e('quality', 'completed', '2026-10-28T10:10:00Z'), e('perf', 'pending', None)]}
    (parent / 'handoff.json').write_text(json.dumps(h), encoding='utf-8')
    return parent


def test_rollup_reconciles(tmp_path):
    ctx = _world(tmp_path)
    out = epic_view.build(_handoff(tmp_path), None, lambda: collect._epic_sessions(ctx), NOW)
    sids = lambda r: sorted(s['sid'] for s in r['sessions'])  # noqa: E731
    r0, r1 = out['rows']
    assert sids(r0) == sorted([M, N, X]) and sids(r1) == sorted([C1, C2])
    # a subagent file and the ghost session.id are never sessions
    allsid = [s['sid'] for r in out['rows'] for s in r['sessions']]
    assert len(allsid) == len(set(allsid)) and GHOST not in allsid and len(allsid) + out['unbound']['sessions'] == 6
    exp0 = round(_raw(M, False) + _raw(X, False), 4)          # N has no events: not in the sum
    assert r0['cost_usd'] == exp0 and r0['cost_missing'] == 1
    assert r1['cost_usd'] == round(_raw(C1, False) + _raw(C2, False), 4) and r1['cost_missing'] == 0
    assert out['stages'][0]['cost_usd'] == round(r0['cost_usd'] + r1['cost_usd'], 4)
    assert out['total']['cost_usd'] == round(exp0 + _raw(C1, False) + _raw(C2, False), 4)
    assert out['total']['cost_usd_incl_aux'] == round(_raw(M, True) + _raw(X, True) + _raw(C1, True) + _raw(C2, True), 4)
    assert out['unbound']['sessions'] == 1 and out['unbound']['cost_usd'] == _raw(U, False)
    assert out['total']['duration_s'] == 60.0 * 5
    by = {s['sid']: s for s in r0['sessions']}
    assert by[N]['cost_usd'] is None and by[X]['cost_usd'] == 0.0 and by[X]['cost_usd_incl_aux'] == _raw(X, True)


def test_epic_cost_matches_header_semantics(tmp_path):
    ctx = _world(tmp_path)
    got = collect._epic_session_costs(ctx, [M])
    ctx.layout['main_chain'] = [ctx.layout['main_jsonl']]
    assert got[M] == collect._session_cost(ctx) == (_raw(M, False), _raw(M, True))


def test_fold_key_stable_for_same_sids(tmp_path):
    ctx = _world(tmp_path)
    a = collect._epic_session_costs(ctx, [M, X, C1])
    b = collect._epic_session_costs(ctx, [C1, M, X, M])
    assert a == b
    keys = [k for k in hra_lib._FOLD if k[0].startswith('epiccost:') and str(ctx.layout['events']) in k[1]]
    assert len(keys) == 1


def test_no_events_cost_none(tmp_path):
    ctx = _world(tmp_path, with_events=False)
    ss = collect._epic_sessions(ctx)
    assert len(ss) == 6 and all(s['cost_usd'] is None and s['cost_usd_incl_aux'] is None for s in ss)
    out = epic_view.build(_handoff(tmp_path), None, lambda: ss, NOW)
    assert out['total']['cost_usd'] is None and out['total']['sessions'] == 5


def test_foreign_cwd_unbound(tmp_path):
    foreign = '88888888-8888-8888-8888-888888888888'
    ctx = _world(tmp_path, foreign=foreign)
    out = epic_view.build(_handoff(tmp_path), None, lambda: collect._epic_sessions(ctx), NOW)
    on_rows = [s['sid'] for r in out['rows'] for s in r['sessions']]
    assert foreign not in on_rows and out['unbound']['sessions'] == 2  # U and the foreign one


def test_sessions_fn_raises_keeps_rows(tmp_path):
    def boom():
        raise RuntimeError('nope')
    out = epic_view.build(_handoff(tmp_path), None, boom, NOW)
    assert len(out['rows']) == 2 and out['total']['cost_usd'] is None
    assert all(r['cost_usd'] is None for r in out['rows'])
    assert len([w for w in out['warnings'] if w.startswith('epic:')]) == 1


def test_cost_ignores_foreign_and_subagent_files(tmp_path):
    ctx = _world(tmp_path)
    (Path(ctx.args.projects_dir) / 'notes.jsonl').write_text('{}\n', encoding='utf-8')   # not UUID-like
    ss = collect._epic_sessions(ctx)
    ids = sorted(s['sid'] for s in ss)
    assert ids == sorted([M, U, N, X, C1, C2])
    assert GHOST not in collect._epic_session_costs(ctx, ids)


def test_new_candidate_does_not_refold(tmp_path):
    """t289: the fold holds every session under one key, so a candidate added later reads no line again."""
    ctx = _world(tmp_path)
    assert collect._epic_session_costs(ctx, [M]) == {M: (_raw(M, False), _raw(M, True))}
    st = hra_lib.FOLD_STATS['by_key']['epiccost:all']
    refolds, lines = st['refolds'], st['lines']
    got = collect._epic_session_costs(ctx, [M, C1, N])
    assert got == {M: (_raw(M, False), _raw(M, True)), C1: (_raw(C1, False), _raw(C1, True)), N: None}
    assert (st['refolds'], st['lines']) == (refolds, lines)


def _proc_restart():
    hra_lib._FOLD.clear()
    collect._FOLD_CACHE_LOADED.clear()


def test_fold_cache_resumes_across_processes(tmp_path):
    """t289: a new process (monitor restart, --once) resumes the cost folds from <--out>/events-fold-cache.json and
    parses only the lines appended since; the figures equal the raw sums."""
    ctx = _world(tmp_path)
    ctx.args.out = str(tmp_path / 'state')
    ctx.layout['main_chain'] = [ctx.layout['main_jsonl']]
    collect._epic_session_costs(ctx, [M, C1])
    collect._session_cost(ctx)
    assert (tmp_path / 'state' / 'events-fold-cache.json').is_file()
    _proc_restart()
    with open(ctx.layout['events'], 'a', encoding='utf-8') as f:
        f.write(json.dumps({'event': 'api_request', 'attributes': {'session.id': M, 'cost_usd': 1.0,
                                                                   'query_source': 'repl_main_thread'}}) + '\n')
    before = {k: dict(v) for k, v in hra_lib.FOLD_STATS['by_key'].items()}
    got = collect._epic_session_costs(ctx, [M, C1])
    exp_m = (round(_raw(M, False) + 1.0, 4), round(_raw(M, True) + 1.0, 4))
    assert got == {M: exp_m, C1: (_raw(C1, False), _raw(C1, True))}
    assert collect._session_cost(ctx) == exp_m
    for k in ('epiccost:all', 'cost:%s:None' % M):
        b = before.get(k, {'lines': 0, 'refolds': 0})
        assert hra_lib.FOLD_STATS['by_key'][k]['lines'] - b['lines'] == 1, k
        assert hra_lib.FOLD_STATS['by_key'][k]['refolds'] == b['refolds'], k


@pytest.mark.parametrize('variant', ['no_mtime_ns', 'since_str', 'state_list'])
def test_fold_cache_corrupt_entry_skipped(tmp_path, variant):
    """FIX7: a parsable cache entry with a bad shape is skipped (cold fold), never raised and never None."""
    ctx = _world(tmp_path)
    ctx.args.out = str(tmp_path / 'state')
    collect._epic_session_costs(ctx, [M])
    cp = tmp_path / 'state' / 'events-fold-cache.json'
    d = json.loads(cp.read_text(encoding='utf-8'))
    hit = 0
    for e in d['entries']:
        if e['key'] != 'epiccost:all':
            continue
        hit += 1
        if variant == 'no_mtime_ns':
            del e['files'][0]['mtime_ns']
        elif variant == 'since_str':
            e['since'] = 'x'
        else:
            e['state'] = []
    assert hit
    cp.write_text(json.dumps(d), encoding='utf-8')
    exp = {M: (_raw(M, False), _raw(M, True))}
    for _ in range(2):
        _proc_restart()
        assert collect._epic_session_costs(ctx, [M]) == exp


def test_fold_cache_inner_shape(tmp_path):
    """FIX8: a seeded state of the wrong inner shape gives None for that figure, never an exception."""
    ctx = _world(tmp_path)
    ctx.args.out = str(tmp_path / 'state')
    ctx.layout['main_chain'] = [ctx.layout['main_jsonl']]
    collect._epic_session_costs(ctx, [M, C1])
    collect._session_cost(ctx)
    cp = tmp_path / 'state' / 'events-fold-cache.json'
    d = json.loads(cp.read_text(encoding='utf-8'))
    hit = 0
    for e in d['entries']:
        if e['key'].startswith('cost:'):
            e['state'] = {}
            hit += 1
        elif e['key'] == 'epiccost:all':
            e['state'][M] = 'x'
            hit += 1
    assert hit >= 2
    cp.write_text(json.dumps(d), encoding='utf-8')
    for _ in range(2):
        _proc_restart()
        assert collect._session_cost(ctx) is None
        got = collect._epic_session_costs(ctx, [M, C1])
        assert got[M] is None
        assert got[C1] == (_raw(C1, False), _raw(C1, True))


def test_fold_cache_replace_fails_leaves_no_tmp(tmp_path, monkeypatch):
    """FIX7: a failed os.replace removes the temp file."""
    ctx = _world(tmp_path)
    ctx.args.out = str(tmp_path / 'state')

    def boom(*a, **k):
        raise PermissionError('open elsewhere')
    monkeypatch.setattr(collect.os, 'replace', boom)
    assert collect._epic_session_costs(ctx, [M]) == {M: (_raw(M, False), _raw(M, True))}
    assert list((tmp_path / 'state').glob('*.tmp')) == []


def test_fold_cache_rewritten_file_refolds(tmp_path):
    """t289: a saved fold whose file was rewritten (not a pure append) is dropped and folded again from scratch."""
    ctx = _world(tmp_path)
    ctx.args.out = str(tmp_path / 'state')
    collect._epic_session_costs(ctx, [M])
    _proc_restart()
    ev = ctx.layout['events']
    with open(ev, 'w', encoding='utf-8') as f:
        for c in (0.5, 0.25, 0.125):
            f.write(json.dumps({'event': 'api_request', 'attributes': {'session.id': M, 'cost_usd': c,
                                                                       'query_source': 'repl_main_thread'}}) + '\n')
    assert collect._epic_session_costs(ctx, [M]) == {M: (0.875, 0.875)}
