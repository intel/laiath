# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V04: epic_view roadmap source / merge-record overlay and collect.epic_section source choice (plan C-VIEW).

Hand-written handoff / scope / session-merge.json fixtures; the sidecar test runs `epic_section` from a copy of the
monitor scripts laid out like a sparse checkout (one bounded `python -I` subprocess).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
REPO = HERE.parents[3]
TS = REPO / '.laiath' / 'scripts'
NOW = 1_800_000_000.0
V2 = 'laiath.epic-handoff/v2'

sys.path.insert(0, str(HM))
import collect  # noqa: E402
import epic_view  # noqa: E402

SCOPE = {
    'task_type': 'model-enable',
    'platforms': [],
    'capabilities': [{'id': 'thinking', 'state': 'absent', 'evidence': 'none'},
                     {'id': 'mtp_spec', 'state': 'absent', 'evidence': 'none'}],
    'roadmap': [
        {'id': 'S1', 'title': 'api only', 'depends_on': [], 'capabilities': ['thinking'], 'exit_criteria': ['x'],
         'path': 'p1', 'path_parts': ['a', 'b']},
        {'id': 'S2', 'title': 'spec', 'depends_on': ['S1'], 'capabilities': ['mtp_spec'], 'exit_criteria': ['y']},
    ],
}
# what capabilities.roadmap_sessions(SCOPE) returns (S1 perf skipped, S2 perf required)
SESSIONS = [
    {'stage': 'S1', 'title': 'api only', 'session': 'quality', 'capabilities': ['thinking'], 'skip_reason': None},
    {'stage': 'S1', 'title': 'api only', 'session': 'perf', 'capabilities': [], 'skip_reason': 'thinking=skipped'},
    {'stage': 'S2', 'title': 'spec', 'session': 'quality', 'capabilities': ['mtp_spec'], 'skip_reason': None},
    {'stage': 'S2', 'title': 'spec', 'session': 'perf', 'capabilities': ['mtp_spec'], 'skip_reason': None},
]


def _w(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d), encoding='utf-8')


def _record(selected, parent='t1'):
    """A session-merge.json body (C-MERGE keys); `selected` = {(stage, session): why}."""
    rows = []
    for i, s in enumerate(SESSIONS):
        why = selected.get((s['stage'], s['session']))
        rows.append({'i': i, 'stage': s['stage'], 'session': s['session'], 'title': s['title'],
                     'capabilities': s['capabilities'], 'selected': why is not None, 'why': why,
                     'quote': 'enable thinking' if why == 'request' else None,
                     'reason': 'needed by S2/quality' if why == 'dependency' else (None if why else 'not asked'),
                     'skip_reason': s['skip_reason']})
    return {'schema': 'laiath.session-merge/v1', 'task': parent, 'at': '2026-11-07T10:00:00Z', 'by': 'headless',
            'epic_created': False,
            'sessions': rows, 'selected': [f'{s}/{k}' for (s, k) in selected]}


def _scope_task(tmp_path, name='t1', status='in_progress'):
    td = tmp_path / '.laiath' / 'tasks' / name
    _w(td / 'task.json', {'status': status, 'meta': {}})
    _w(td / 'scope' / 'scope.json', SCOPE)
    return td


def _entry(stage, session, task, status='pending', commit=None, **kw):
    e = {'stage': stage, 'session': session, 'task': task, 'status': status, 'commit': commit, 'finished': None,
         'capability_rows_changed': [], 'known_limits': [], 'inherits': {'testset': None, 'smoke_cases': []},
         'smoke_rerun': {'result': 'skipped', 'cases': []}}
    e.update(kw)
    return e


def _epic(tmp_path, entries, status='in_progress'):
    tasks = tmp_path / '.laiath' / 'tasks'
    parent = tasks / 'ep'
    kids = [e['task'] for e in entries if e.get('task')]
    _w(parent / 'task.json', {'children': kids, 'status': status, 'meta': {}})
    _w(parent / 'handoff.json', {'schema': V2, 'stages': entries})
    _w(parent / 'scope' / 'scope.json', SCOPE)
    for k in kids:
        _w(tasks / k / 'task.json', {'parent': 'ep', 'meta': {}})
    return parent


def _ctx(td):
    return SimpleNamespace(task_dir=td, now=NOW, args=SimpleNamespace(laiath=None, projects_dir=None))


def test_roadmap_source_rows_no_record(tmp_path):
    td = _scope_task(tmp_path)
    out = epic_view.build_roadmap(td, SESSIONS, NOW)
    assert out['present'] is True and out['source'] == 'scope-roadmap'
    assert out['merged'] is None and out['focus'] is None and out['parent'] == 't1' and out['bound_task'] == 't1'
    rows = out['rows']
    assert [(r['stage'], r['session']) for r in rows] == [('S1', 'quality'), ('S1', 'perf'), ('S2', 'quality'),
                                                           ('S2', 'perf')]
    assert [r['i'] for r in rows] == [0, 1, 2, 3]
    assert [r['status'] for r in rows] == ['planned', 'skipped', 'planned', 'planned']
    assert rows[1]['skip_reason'] == 'thinking=skipped'
    assert not any(r['current'] for r in rows)
    assert all(r['task'] is None and r['window'] is None and r['cost_usd'] is None for r in rows)
    assert all(r['perf']['verdict'] == 'n/a' for r in rows)
    assert all(r['why'] is None and r['quote'] is None and r['reason'] is None for r in rows)
    assert rows[0]['path'] == 'p1' and rows[0]['path_parts'] == ['a', 'b'] and rows[2]['path'] is None
    assert rows[2]['inherits_from'] == ['S1:quality', 'S1:perf'] and rows[3]['inherits_from'] == ['S2:quality']
    assert [(s['stage'], s['status'], s['rows']) for s in out['stages']] == [('S1', 'in_progress', [0, 1]),
                                                                              ('S2', 'pending', [2, 3])]


def test_roadmap_source_with_record(tmp_path):
    td = _scope_task(tmp_path, status='planning')
    _w(td / 'session-merge.json', _record({('S1', 'quality'): 'request', ('S2', 'quality'): 'dependency'}))
    seen = []

    def sessions_fn():
        seen.append(1)
        return [{'sid': 's1', 'first_ts': NOW - 50, 'last_ts': NOW - 10, 'cost_usd': 1.5, 'cost_usd_incl_aux': 2.0}]
    out = epic_view.build_roadmap(td, SESSIONS, NOW, sessions_fn)
    rows = out['rows']
    assert out['source'] == 'scope-roadmap'
    assert out['merged'] == {'selected': 2, 'total': 4, 'at': '2026-11-07T10:00:00Z', 'by': 'headless'}
    assert [r['current'] for r in rows] == [True, False, True, False]
    assert [r['status'] for r in rows] == ['planning', 'skipped', 'planning', 'not_requested']
    assert rows[0]['why'] == 'request' and rows[0]['quote'] == 'enable thinking' and rows[0]['reason'] is None
    assert rows[2]['why'] == 'dependency' and rows[2]['reason'] == 'needed by S2/quality'
    assert rows[3]['reason'] == 'not asked' and rows[3]['why'] is None
    assert rows[0]['task'] == 't1' and rows[2]['task'] == 't1' and rows[3]['task'] is None
    assert out['focus'] == 0
    # combined session: no window, the session is unbound, the note says so
    assert all(r['window'] is None and r['sessions'] == [] for r in rows)
    assert out['unbound']['sessions'] == 1 and out['total']['sessions'] == 0 and seen
    assert out['cost_note'] == 'combined session: costs not split per session'


def test_epic_source_merge_overlay(tmp_path):
    entries = [_entry('S1', 'quality', 'c-s1q', 'completed', commit='1' * 40, finished='2026-11-07T09:00:00Z'),
               _entry('S1', 'perf', None, 'skipped', skip={'reason': 'thinking=skipped'}),
               _entry('S2', 'quality', 'c-s2q'), _entry('S2', 'perf', 'c-s2p')]
    parent = _epic(tmp_path, entries)
    _w(parent / 'session-merge.json', _record({('S2', 'quality'): 'request'}, parent='ep'))
    # a session whose start lies inside the would-be window of the first open row: with a record it stays unbound
    sess = [{'sid': 'x', 'first_ts': NOW - 5, 'last_ts': NOW, 'cost_usd': 0.5, 'cost_usd_incl_aux': 0.5}]
    out = epic_view.build(parent, parent, lambda: sess, NOW)
    rows = out['rows']
    assert out['source'] == 'epic' and out['present'] is True
    assert out['merged'] == {'selected': 1, 'total': 4, 'at': '2026-11-07T10:00:00Z', 'by': 'headless'}
    assert [r['status'] for r in rows] == ['completed', 'skipped', 'in_progress', 'not_requested']
    assert [r['current'] for r in rows] == [False, False, True, False]
    assert rows[2]['why'] == 'request' and rows[2]['quote'] == 'enable thinking'
    assert rows[3]['task'] == 'c-s2p'  # the handoff's own task entries are untouched
    assert all(r['window'] is None for r in rows)
    assert out['unbound']['sessions'] == 1 and out['total']['sessions'] == 0
    assert out['cost_note'] == 'combined session: costs not split per session'


def test_epic_source_merge_overlay_skip_pending(tmp_path):
    # epic.py create writes a skipped perf session as pending + skip; a merge record must keep it `skipped`
    def entries(skip):
        kw = {'skip': {'reason': 'thinking=skipped'}} if skip else {}
        return [_entry('S1', 'quality', 'c-s1q', 'completed', commit='1' * 40, finished='2026-11-07T09:00:00Z'),
                _entry('S1', 'perf', None, 'pending', **kw),
                _entry('S2', 'quality', 'c-s2q'), _entry('S2', 'perf', 'c-s2p', 'pending')]
    parent = _epic(tmp_path, entries(True))
    _w(parent / 'session-merge.json', _record({('S2', 'quality'): 'request'}, parent='ep'))
    rows = epic_view.build(parent, parent, lambda: [], NOW)['rows']
    assert [r['status'] for r in rows] == ['completed', 'skipped', 'in_progress', 'not_requested']
    assert rows[1]['skip_reason'] == 'thinking=skipped' and rows[1]['current'] is False
    assert rows[3]['skip_reason'] is None
    # second arm: the handoff entry has no skip; the record row's skip_reason decides
    _w(parent / 'handoff.json', {'schema': V2, 'stages': entries(False)})
    rows = epic_view.build(parent, parent, lambda: [], NOW)['rows']
    assert [r['status'] for r in rows] == ['completed', 'skipped', 'in_progress', 'not_requested']
    assert rows[1]['skip_reason'] == 'thinking=skipped'
    assert rows[3]['skip_reason'] is None


def test_epic_source_focus_current(tmp_path):
    entries = [_entry('S1', 'quality', 'c-s1q', 'completed', commit='1' * 40, finished='2026-11-07T09:00:00Z'),
               _entry('S1', 'perf', None, 'skipped', skip={'reason': 'r'}, finished='2026-11-07T09:00:00Z'),
               _entry('S2', 'quality', 'c-s2q'), _entry('S2', 'perf', 'c-s2p')]
    parent = _epic(tmp_path, entries)
    tasks = parent.parent
    out = epic_view.build(parent, tasks / 'c-s2q', lambda: [], NOW)
    assert out['source'] == 'epic' and out['merged'] is None
    assert out['focus'] == 2
    assert [r['current'] for r in out['rows']] == [False, False, True, False]
    assert all(r['why'] is None and r['quote'] is None and r['reason'] is None for r in out['rows'])
    assert [r['status'] for r in out['rows']] == ['completed', 'skipped', 'pending', 'pending']
    assert out['cost_note'] == 'sessions of this checkout, bound by time window'
    # bound to the parent: no row is current
    out2 = epic_view.build(parent, parent, lambda: [], NOW)
    assert out2['focus'] is None and not any(r['current'] for r in out2['rows'])


def test_epic_section_source_choice(tmp_path):
    td = _scope_task(tmp_path)
    sec = collect.epic_section(_ctx(td))
    assert sec['present'] is True and sec['source'] == 'scope-roadmap', sec['warnings']
    assert len(sec['rows']) == 4 and sec['merged'] is None
    _w(td / 'session-merge.json', _record({('S1', 'quality'): 'request'}))
    sec = collect.epic_section(_ctx(td))
    assert sec['merged'] is not None and [r['current'] for r in sec['rows']] == [True, False, False, False]
    # an epic wins: the handoff is the source
    parent = _epic(tmp_path, [_entry('S1', 'quality', 'c-s1q'), _entry('S1', 'perf', None, 'skipped'),
                              _entry('S2', 'quality', 'c-s2q'), _entry('S2', 'perf', 'c-s2p')])
    sec = collect.epic_section(_ctx(parent))
    assert sec['present'] is True and sec['source'] == 'epic' and len(sec['rows']) == 4
    # a scope-mode roadmap (one stage, no perf session required) is no epic: the section stays hidden
    one = tmp_path / '.laiath' / 'tasks' / 'solo'
    _w(one / 'task.json', {'status': 'planning', 'meta': {}})
    s1 = {k: v for k, v in SCOPE['roadmap'][0].items() if k not in ('path', 'path_parts')}  # a `path` makes perf required
    _w(one / 'scope' / 'scope.json', dict(SCOPE, roadmap=[s1]))
    sec = collect.epic_section(_ctx(one))
    assert sec['present'] is False and sec['source'] is None and sec['rows'] == []
    # a task with no scope.json
    bare = tmp_path / '.laiath' / 'tasks' / 'bare'
    _w(bare / 'task.json', {'meta': {}})
    assert collect.epic_section(_ctx(bare))['present'] is False


def test_epic_section_roadmap_gate_path_and_mode(tmp_path, monkeypatch):
    """R3-MON: the roadmap preview shows when the chosen mode is epic or a stage carries a `path`."""
    # FE 2-path scope, no handoff file: default mode epic -> scope-roadmap rows
    fe = _scope_task(tmp_path, 'fe')
    _w(fe / 'scope' / 'scope.json', dict(SCOPE, task_type='feature-enable'))
    sec = collect.epic_section(_ctx(fe))
    assert sec['present'] is True and sec['source'] == 'scope-roadmap' and len(sec['rows']) == 4, sec['warnings']
    # path-mode task (hand-written path-handoff.json): chosen mode scope, but the path stage keeps the rows
    pm = _scope_task(tmp_path, 'pm')
    _w(pm / 'path-handoff.json', {'schema': 'laiath.path-handoff/v1', 'stages': []})
    sec = collect.epic_section(_ctx(pm))
    assert sec['present'] is True and sec['source'] == 'scope-roadmap' and len(sec['rows']) == 4, sec['warnings']
    # 2-stage ME with no path confirmed `--mode scope`: hidden
    nopath = {k: v for k, v in SCOPE['roadmap'][0].items() if k not in ('path', 'path_parts')}
    me = tmp_path / '.laiath' / 'tasks' / 'me'
    _w(me / 'task.json', {'status': 'planning', 'meta': {}})
    _w(me / 'scope' / 'scope.json', dict(SCOPE, roadmap=[nopath, SCOPE['roadmap'][1]]))
    _w(me / 'handoff.json', {'roadmap_confirmed': {'mode': 'scope', 'at': '2026-12-08T00:00:00Z'}})
    sec = collect.epic_section(_ctx(me))
    assert sec['present'] is False and sec['rows'] == [], sec['warnings']
    # control: the same task without the stored mode falls to default_mode (epic) and shows rows
    _w(me / 'handoff.json', {})
    sec = collect.epic_section(_ctx(me))
    assert sec['present'] is True and sec['source'] == 'scope-roadmap'
    # an older monitored tree without chosen_mode: default_mode fallback, no warning
    sys.path.insert(0, str(TS))
    import task_types
    monkeypatch.delattr(task_types, 'chosen_mode')
    sec = collect.epic_section(_ctx(me))
    assert sec['present'] is True and sec['source'] == 'scope-roadmap' and sec['warnings'] == []


_SIDECAR = '''
import json, sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, sys.argv[1])
import collect
ctx = SimpleNamespace(task_dir=Path(sys.argv[2]), now=1800000000.0,
                      args=SimpleNamespace(laiath=None, projects_dir=None))
sec = collect.epic_section(ctx)
print('RESULT ' + json.dumps({'present': sec['present'], 'source': sec['source'], 'rows': len(sec['rows']),
                              'warnings': sec['warnings']}))
'''


@pytest.mark.heavy
def test_epic_section_sidecar_layout(tmp_path):
    """sparse-checkout layout: the monitor scripts sit in a sparse checkout with no .laiath/scripts; the monitored tree
    (the task's own checkout) carries `.laiath/scripts`, which `_scope_validate` falls back to (L2-RT RT-2)."""
    ignore = shutil.ignore_patterns('__pycache__', 'static', 'tests')
    mon = tmp_path / 'mon' / 'src' / 'skills' / 'governance'
    shutil.copytree(HM, mon / 'harness-monitor' / 'scripts', ignore=ignore)
    shutil.copytree(REPO / 'skills' / 'governance' / 'harness-run-analysis' / 'scripts',
                    mon / 'harness-run-analysis' / 'scripts', ignore=ignore)
    assert not (tmp_path / 'mon' / 'src' / '.laiath').exists()
    tree = tmp_path / 'tree'
    (tree / '.laiath' / 'scripts').mkdir(parents=True)
    for name in ('scope_validate.py', 'capabilities.py', 'task_types.py'):
        shutil.copy2(TS / name, tree / '.laiath' / 'scripts' / name)
    (tree / 'docs' / 'architecture').mkdir(parents=True)
    shutil.copy2(REPO / 'docs' / 'architecture' / 'capability-graph.json',
                 tree / 'docs' / 'architecture' / 'capability-graph.json')
    td = _scope_task(tree)
    scripts = mon / 'harness-monitor' / 'scripts'
    p = subprocess.run([sys.executable, '-I', '-c', _SIDECAR, str(scripts), str(td)], cwd=str(tmp_path),
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    line = next(x for x in p.stdout.splitlines() if x.startswith('RESULT '))
    res = json.loads(line[len('RESULT '):])
    assert res['present'] is True and res['source'] == 'scope-roadmap', res
    assert res['rows'] == 4 and res['warnings'] == []
