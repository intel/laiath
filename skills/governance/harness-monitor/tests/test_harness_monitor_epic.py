# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V01/V03: epic_view core (rows, verdict, skip, waiver, v1, malformed, link, focus, contract). Hand-built fixtures."""
import ast
import json
import sys
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
NOW = 1_800_000_000.0

sys.path.insert(0, str(HM))
import collect  # noqa: E402
import epic_view  # noqa: E402

V2 = 'laiath.epic-handoff/v2'


def _w(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d), encoding='utf-8')


def _entry(stage, session, task, status='pending', commit=None, **kw):
    e = {'stage': stage, 'session': session, 'task': task, 'status': status, 'commit': commit, 'finished': None,
         'capability_rows_changed': [], 'known_limits': [], 'inherits': {'testset': None, 'smoke_cases': []},
         'smoke_rerun': {'result': 'skipped', 'cases': []}}
    e.update(kw)
    return e


def _epic(tmp_path, entries, schema=V2, children=None, bases=None):
    tasks = tmp_path / 'tasks'
    parent = tasks / 'ep'
    kids = children if children is not None else [e['task'] for e in entries if isinstance(e, dict) and e.get('task')]
    _w(parent / 'task.json', {'children': kids, 'meta': {}})
    _w(parent / 'handoff.json', {'schema': schema, 'stages': entries})
    for k in kids:
        meta = {}
        if bases and k in bases:
            meta['base_commit'] = bases[k]
        _w(tasks / k / 'task.json', {'parent': 'ep', 'meta': meta})
    return tasks, parent


def _build(parent, bound=None):
    return epic_view.build(parent, bound if bound is not None else parent, lambda: [], NOW)


def test_perf_verdict_met_shortfall_waived_pending(tmp_path):
    m = [{'id': 'decode', 'measured': 90.0, 'min': 100.0, 'pct': 90.0, 'met': False}]
    waiver = {'by': 'u', 'at': '2026-01-01T00:00:00Z', 'user_quote': 'ok to ship'}
    entries = [
        _entry('s1', 'perf', 'a', 'completed', 'c1', perf={'metrics': m, 'met': True, 'waiver': None}),
        _entry('s2', 'perf', 'b', 'completed', 'c2', perf={'metrics': m, 'met': False, 'waiver': None},
               known_limits=['perf shortfall decode 90 vs min 100 (90.0% of bound)']),
        _entry('s3', 'perf', 'c', 'completed', 'c3', perf={'metrics': m, 'met': False, 'waiver': waiver}),
        _entry('s4', 'perf', 'd', 'pending'),
        _entry('s4', 'quality', 'e', 'completed', 'c5'),
    ]
    _, parent = _epic(tmp_path, entries)
    rows = _build(parent)['rows']
    assert [r['perf']['verdict'] for r in rows] == ['met', 'shortfall', 'waived', 'pending', 'n/a']
    # a metrics list that disagrees with `met` still follows `met`
    assert rows[0]['perf']['metrics'][0]['met'] is False and rows[0]['perf']['verdict'] == 'met'
    assert rows[1]['known_limits'] == ['perf shortfall decode 90 vs min 100 (90.0% of bound)']
    assert rows[2]['waiver'] == waiver and rows[1]['waiver'] is None


def test_skipped_perf_row(tmp_path):
    entries = [_entry('s1', 'quality', 'q', 'completed', 'c1'),
               _entry('s1', 'perf', None, 'skipped', 'c1', finished='2026-01-01T00:00:00Z',
                      skip={'reason': 'all perf_session skipped'})]
    _, parent = _epic(tmp_path, entries)
    out = _build(parent)
    r = out['rows'][1]
    assert out['present'] and len(out['rows']) == 2
    assert r['task'] is None and r['status'] == 'skipped' and r['skip_reason'] == 'all perf_session skipped'
    assert r['perf']['verdict'] == 'n/a' and r['base_link'] == 'n/a'
    assert out['stages'] == [dict(stage='s1', rows=[0, 1], status='completed', cost_usd=None, cost_missing=0,
                                  duration_s=0.0)]


def test_handoff_v1_rows(tmp_path):
    entries = [{'stage': 's1', 'task': 'a', 'status': 'completed', 'commit': 'c1', 'finished': None,
                'capability_rows_changed': [{'id': 'x'}], 'known_limits': [],
                'inherits': {'testset': 't.yaml', 'smoke_cases': ['V01']}, 'smoke_rerun': {'result': 'pass'}},
               {'stage': 's2', 'task': 'b', 'status': 'pending', 'commit': None}]
    _, parent = _epic(tmp_path, entries, schema='laiath.epic-handoff/v1', bases={'b': 'c1'})
    out = _build(parent)
    r0, r1 = out['rows']
    assert out['present'] and out['schema'].endswith('/v1')
    assert r0['session'] is None and r1['session'] is None
    assert r0['inherits_from'] == [] and r1['inherits_from'] == []
    assert r1['base_link'] == 'n/a'
    assert r0['rows_changed'] == 1 and r0['smoke_rerun'] == 'pass' and r0['inherits']['smoke_cases'] == ['V01']


def test_malformed_entry_skipped(tmp_path):
    entries = ['junk', _entry('s1', 'quality', 'a', 'completed', 'c1'), {'task': 'x'},
               _entry('s1', 'perf', 'b', perf='bad')]
    _, parent = _epic(tmp_path, entries, children=['a', 'b'])
    out = _build(parent)
    assert [r['task'] for r in out['rows']] == ['a', 'b']
    assert [r['i'] for r in out['rows']] == [0, 1]
    assert out['rows'][1]['perf'] is None
    assert len(out['warnings']) == 3
    # stages not a list, no handoff dict
    _w(parent / 'handoff.json', {'schema': V2, 'stages': {'a': 1}})
    out = _build(parent)
    assert out['present'] is False and out['warnings']
    _w(parent / 'handoff.json', [1, 2])
    assert _build(parent)['present'] is False
    (parent / 'handoff.json').unlink()
    assert _build(parent)['present'] is False


def test_base_link_ok_mismatch_na(tmp_path):
    entries = [_entry('s1', 'quality', 'q1', 'completed', 'c1'),
               _entry('s1', 'perf', 'p1', 'completed', 'c2'),
               _entry('s2', 'quality', 'q2', 'pending'),
               _entry('s2', 'perf', 'p2', 'pending')]
    bases = {'q1': 'c0', 'p1': 'c1', 'q2': 'zzz'}
    _, parent = _epic(tmp_path, entries, bases=bases)
    rows = _build(parent)['rows']
    # first row has no previous completed entry; p1 matches c1; q2 differs from c2; p2 has no base_commit
    assert [r['base_link'] for r in rows] == ['n/a', 'ok', 'mismatch', 'n/a']
    assert rows[1]['base_commit'] == 'c1' and rows[2]['base_commit'] == 'zzz'
    assert [r['inherits_from'] for r in rows] == [[], ['s1:quality'], ['s1:quality', 's1:perf'], ['s2:quality']]


def test_focus_from_child_and_parent(tmp_path):
    entries = [_entry('s1', 'quality', 'q1', 'completed', 'c1'), _entry('s1', 'perf', 'p1')]
    tasks, parent = _epic(tmp_path, entries)
    assert epic_view.find_epic(parent) == parent
    child = tasks / 'p1'
    assert epic_view.find_epic(child) == parent
    out = _build(parent, child)
    assert out['focus'] == 1 and out['bound_task'] == 'p1' and out['parent'] == 'ep'
    assert _build(parent, parent)['focus'] is None
    # not an epic: no children, no parent handoff
    _w(tasks / 'lone' / 'task.json', {'meta': {}})
    assert epic_view.find_epic(tasks / 'lone') is None
    _w(tasks / 'orph' / 'task.json', {'parent': 'nope'})
    assert epic_view.find_epic(tasks / 'orph') is None
    assert epic_view.find_epic(None) is None


def _ctx(td):
    return collect.Ctx(args=Namespace(), layout={}, run=None, task_dir=td, now=NOW, path_map=[])


def test_epic_key_always_present(tmp_path):
    assert set(collect.DEFAULTS['epic'](None)) == set(epic_view.empty())
    tasks, parent = _epic(tmp_path, [_entry('s1', 'quality', 'q1', 'completed', 'c1')])
    _w(tasks / 'lone' / 'task.json', {})
    for td in (parent, tasks / 'lone', None):
        sec = collect.epic_section(_ctx(td))
        assert set(sec) == set(epic_view.empty())
    assert collect.epic_section(_ctx(parent))['present'] is True
    assert collect.epic_section(_ctx(tasks / 'lone'))['present'] is False
    old = collect.SECTIONS
    try:
        collect.SECTIONS = [('epic', collect.epic_section)]
        snap = collect.build_snapshot(_ctx(parent))
        assert snap['epic']['present'] is True
        collect.SECTIONS = [('epic', lambda ctx: 1 / 0)]
        snap = collect.build_snapshot(_ctx(parent))
        assert snap['epic'] == epic_view.empty()
        assert any(w.startswith('epic: ZeroDivisionError') for w in snap['warnings'])
    finally:
        collect.SECTIONS = old


def test_epic_read_only(tmp_path):
    tasks, parent = _epic(tmp_path, [_entry('s1', 'quality', 'q1', 'completed', 'c1')])
    files = [p for p in tasks.rglob('*.json')]
    before = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in files}
    collect.epic_section(_ctx(parent))
    collect.epic_section(_ctx(tasks / 'q1'))
    after = {p: (p.read_bytes(), p.stat().st_mtime_ns) for p in tasks.rglob('*')  if p.is_file()}
    assert after == before


def test_epic_corrupt_handoff_warning(tmp_path):
    _, parent = _epic(tmp_path, [_entry('s1', 'quality', 'q1')])
    (parent / 'handoff.json').write_text('{not json', encoding='utf-8')
    sec = collect.epic_section(_ctx(parent))
    assert sec['present'] is False and sec['rows'] == []
    assert len(sec['warnings']) == 1 and 'handoff.json' in sec['warnings'][0]


def test_epic_view_stdlib_only_under_monitor_dir():
    src = HM / 'epic_view.py'
    assert 'skills/governance/harness-monitor/' in src.resolve().as_posix()
    mods = set()
    for n in ast.walk(ast.parse(src.read_text(encoding='utf-8'))):
        if isinstance(n, ast.Import):
            mods.update(a.name.split('.')[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom):
            mods.add((n.module or '').split('.')[0])
    assert mods and mods <= set(sys.stdlib_module_names), mods
    assert 'epic' not in mods


def _scope(parent, roadmap):
    _w(parent / 'scope' / 'scope.json', {'roadmap': roadmap})


def test_rows_carry_path_and_score_total(tmp_path):
    cases = json.loads((HERE / 'fixtures' / 'score_totals_cases.json').read_text(encoding='utf-8'))
    assert cases
    entries = [_entry('p%d' % i, 'perf', 't%d' % i) for i in range(len(cases))]
    _, parent = _epic(tmp_path, entries + [_entry('m', 'perf', 'tm')])
    road = [{'id': 'p%d' % i, 'path': 'pa%d' % i, 'path_parts': ['x', 'y'], 'score': c['score']}
            for i, c in enumerate(cases)]
    road.append({'id': 'nopath'})
    _scope(parent, road)
    out = _build(parent)
    for i, c in enumerate(cases):
        r = out['rows'][i]
        assert r['score_total'] == c['total'], c['name']
        assert r['path'] == 'pa%d' % i and r['path_parts'] == ['x', 'y']
    # a stage without a roadmap entry
    assert out['rows'][-1]['path'] is None and out['rows'][-1]['path_parts'] == []
    assert out['rows'][-1]['score_total'] is None


def test_rows_without_scope_are_null(tmp_path):
    _, parent = _epic(tmp_path, [_entry('s1', 'perf', 'a')])
    out = _build(parent)
    r = out['rows'][0]
    assert r['path'] is None and r['path_parts'] == [] and r['score_total'] is None
    assert not [w for w in out['warnings'] if 'scope.json' in w]


def test_unreadable_scope_warns_once(tmp_path):
    _, parent = _epic(tmp_path, [_entry('s1', 'perf', 'a'), _entry('s1', 'quality', 'b')])
    (parent / 'scope').mkdir()
    (parent / 'scope' / 'scope.json').write_text('{not json', encoding='utf-8')
    out = _build(parent)
    assert len(out['rows']) == 2
    assert len([w for w in out['warnings'] if 'scope.json unreadable' in w]) == 1
    assert all(r['path'] is None and r['score_total'] is None for r in out['rows'])


# ---- epic_bar (C-BAR laiath.epic-live-bar/v1) ----
BAR_FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'epic_live_bar.json'


def _bar_ctx(art, build='16'):
    args = Namespace(build=build) if build is not None else Namespace()
    return collect.Ctx(args=args, layout={'artifacts': art}, run=None, task_dir=None, now=NOW, path_map=[])


def _put_bar(tmp_path, data):
    d = tmp_path / 'epic'
    d.mkdir(exist_ok=True)
    (d / 'live_bar.json').write_bytes(data if isinstance(data, bytes) else json.dumps(data).encode('utf-8'))


def test_epic_bar_absent_without_file(tmp_path):
    ctx = _bar_ctx(tmp_path)
    assert collect.epic_bar_section(ctx) is None
    assert ctx.warnings == []
    ctx = _bar_ctx(None)
    assert collect.epic_bar_section(ctx) is None
    assert ctx.warnings == []


def test_epic_bar_reads_ci_model(tmp_path):
    fx = json.loads(BAR_FIXTURE.read_text(encoding='utf-8'))
    _put_bar(tmp_path, fx)
    for build in ('16', None):
        ctx = _bar_ctx(tmp_path, build)
        assert collect.epic_bar_section(ctx) == fx
        assert ctx.warnings == []


def test_epic_bar_rejects_bad_file(tmp_path):
    fx = json.loads(BAR_FIXTURE.read_text(encoding='utf-8'))
    big = dict(fx, pad='x' * 70000)
    rows = [
        (b'{not json', 'bad JSON'),
        (b'[1, 2]', 'not a JSON object'),
        (json.dumps(dict(fx, schema='other/v9')).encode(), 'wrong schema'),
        (json.dumps(dict(fx, build='15')).encode(), 'other build'),
        (json.dumps(dict(fx, sessions={'k': 0})).encode(), 'sessions'),
        (json.dumps(big).encode(), '65536'),
        ('ÿþ{'.encode('latin-1'), 'UTF-8'),
    ]
    for data, why in rows:
        _put_bar(tmp_path, data)
        ctx = _bar_ctx(tmp_path)
        assert collect.epic_bar_section(ctx) is None, why
        assert len(ctx.warnings) == 1 and ctx.warnings[0].startswith('epic_bar: ') and why in ctx.warnings[0], (why, ctx.warnings)
    p = tmp_path / 'epic' / 'live_bar.json'
    p.unlink()
    p.mkdir()
    ctx = _bar_ctx(tmp_path)
    assert collect.epic_bar_section(ctx) is None
    assert len(ctx.warnings) == 1 and ctx.warnings[0].startswith('epic_bar: ')


def test_epic_bar_follows_rewrite(tmp_path):
    import os
    fx = json.loads(BAR_FIXTURE.read_text(encoding='utf-8'))
    s0 = dict(fx, state='planning', current=0, sessions=[{'k': 0, 'state': 'running', 'page': None, 'report': None}])
    _put_bar(tmp_path, s0)
    assert collect.epic_bar_section(_bar_ctx(tmp_path))['current'] == 0
    tmp = tmp_path / 'epic' / 'live_bar.tmp'
    tmp.write_text(json.dumps(fx), encoding='utf-8')
    os.replace(tmp, tmp_path / 'epic' / 'live_bar.json')
    assert collect.epic_bar_section(_bar_ctx(tmp_path))['current'] == 2


def test_epic_bar_drops_unsafe_links(tmp_path):
    fx = json.loads(BAR_FIXTURE.read_text(encoding='utf-8'))
    fx['flow_url'] = 'ftp://x/y'
    fx['current'] = '2'
    fx['sessions'] = ([{'k': 0, 'state': 'done', 'page': 'javascript:alert(1)', 'report': 'file:///etc/passwd'},
                       {'state': 'done', 'page': None, 'report': None},
                       {'k': True, 'state': 'done', 'page': None, 'report': None},
                       {'k': 5, 'state': 'q' * 100, 'page': None, 'report': None}]
                      + [{'k': 10 + i, 'state': 'done', 'page': None, 'report': None} for i in range(66)])
    _put_bar(tmp_path, fx)
    ctx = _bar_ctx(tmp_path)
    sec = collect.epic_bar_section(ctx)
    assert ctx.warnings == []
    assert sec['flow_url'] is None and sec['current'] is None
    assert sec['sessions'][0] == {'k': 0, 'state': 'done', 'page': None, 'report': None}
    assert sec['sessions'][1]['k'] == 5 and len(sec['sessions'][1]['state']) == 32
    assert all(type(e['k']) is int for e in sec['sessions'])
    assert [e['k'] for e in sec['sessions']][:2] == [0, 5]
    # 70 entries given (4 + 66): cap is on the first 64 raw entries, 2 dropped among them
    assert len(sec['sessions']) == 62
    fx['sessions'] = [{'k': i, 'state': 'done', 'page': None, 'report': None} for i in range(70)]
    _put_bar(tmp_path, fx)
    assert len(collect.epic_bar_section(_bar_ctx(tmp_path))['sessions']) == 64


def test_epic_bar_key_in_snapshot(tmp_path):
    fx = json.loads(BAR_FIXTURE.read_text(encoding='utf-8'))
    _put_bar(tmp_path, fx)
    assert collect.DEFAULTS['epic_bar'](None) is None
    old = collect.SECTIONS
    try:
        collect.SECTIONS = [('epic_bar', collect.epic_bar_section)]
        snap = collect.build_snapshot(_bar_ctx(tmp_path))
        assert snap['epic_bar'] == fx
        collect.SECTIONS = [('epic_bar', lambda ctx: 1 / 0)]
        snap = collect.build_snapshot(_bar_ctx(tmp_path))
        assert snap['epic_bar'] is None
        assert any(w.startswith('epic_bar: ZeroDivisionError') for w in snap['warnings'])
    finally:
        collect.SECTIONS = old


def test_rows_carry_feature_name_and_capabilities(tmp_path):
    _, parent = _epic(tmp_path, [_entry('s1', 'quality', 'a'), _entry('s2', 'quality', 'b'), _entry('s3', 'perf', 'c')])
    _scope(parent, [{'id': 's1', 'title': 'AR + client API', 'capabilities': ['ar_decode', 'thinking']},
                    {'id': 's2', 'title': 'layer cache', 'capabilities': ['radix_cache']}])
    rows = _build(parent)['rows']
    assert rows[0]['feature_name'] == 'AR + client API' and rows[0]['capabilities'] == ['ar_decode', 'thinking']
    assert rows[1]['feature_name'] == 'layer cache' and rows[1]['capabilities'] == ['radix_cache']
    assert rows[1]['feature_why'] is None
    assert rows[0]['capabilities'][0] == 'ar_decode'  # the page shows only the first capability, verbatim
    # a stage with no roadmap entry: no made-up value, a reason instead
    assert rows[2]['feature_name'] is None and rows[2]['capabilities'] == [] and rows[2]['feature_why']
