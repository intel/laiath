# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V01 (generated part): handoff built through epic.py itself, inherits parity, row-state matrix, malformed shapes."""
import itertools
import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import epic_fixtures as fx  # noqa: E402
import epic_view  # noqa: E402

NOW = fx.NOW
V2 = 'laiath.epic-handoff/v2'
FINISHED_RE = re.compile(r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$')


def _w(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d), encoding='utf-8')


def _build(parent, bound=None):
    return epic_view.build(parent, bound if bound is not None else parent, lambda: [], NOW)


def _generated(tmp_path, waive):
    ep = fx.make_epic(tmp_path, waive=waive)
    return ep, _build(ep['parent_dir'])


def test_handoff_from_epic_py(tmp_path):
    epic = fx.load_epic()
    ep, out = _generated(tmp_path / 'short', waive=False)
    assert out['present'] and out['schema'] == V2
    assert [(r['stage'], r['session']) for r in out['rows']] == [
        ('S1', 'quality'), ('S1', 'perf'), ('S2', 'quality'), ('S2', 'perf')]
    sk = out['rows'][1]
    assert sk['task'] is None and sk['status'] == 'skipped' and sk['skip_reason']
    assert sk['finished'] == out['rows'][0]['finished'] and FINISHED_RE.match(sk['finished'])
    sh = out['rows'][3]
    assert sh['status'] == 'completed' and sh['perf']['verdict'] == 'shortfall' and sh['waiver'] is None
    handoff = epic.read_json(ep['handoff_path'])
    perf_e = handoff['stages'][3]
    # epic.py:938-939 text: "perf shortfall <id> <measured:g> vs min <min:g> (<pct:.1f>% of bound)"
    assert sh['known_limits'] == ['perf shortfall tput 50 vs min 60 (50.0% of bound)']
    assert sh['known_limits'] == perf_e['known_limits']
    assert all(FINISHED_RE.match(r['finished']) for r in out['rows'] if r['finished'])
    assert sh['base_commit'] == fx.Q2_SHA and sh['base_link'] == 'ok'
    # same tree, waived through epic.cmd_waive
    ep2, out2 = _generated(tmp_path / 'waived', waive=True)
    w = out2['rows'][3]
    wv = epic.read_json(ep2['handoff_path'])['stages'][3]['perf']['waiver']
    assert w['perf']['verdict'] == 'waived' and w['perf']['met'] is False
    assert w['waiver'] == dict(by=wv['by'], at=wv['at'], user_quote=wv['user_quote'])
    assert w['waiver']['by'] == 'tester' and w['waiver']['user_quote'] == 'ship it'
    assert FINISHED_RE.match(w['waiver']['at'])
    # the node-stub snapshot helper returns plain JSON
    snap = fx.snapshot_epic(tmp_path / 'snap', bound='S2-perf')
    assert snap['present'] and snap['bound_task'].endswith('-s2-perf') and snap['focus'] == 3


def _ids_from_context(text):
    assert text.startswith('Stage '), text[:200]
    body = text.split('Earlier stage handoff:\n', 1)[1].split('\n\nStage prd:', 1)[0]
    if body.strip() == '(none)':
        return []
    return [f"{e['stage']}:{e['session']}" for e in json.loads(body)]


def test_inherits_parity_with_epic(tmp_path):
    epic = fx.load_epic()
    ep = fx.make_epic(tmp_path)
    out = _build(ep['parent_dir'])
    by_task = {r['task']: r for r in out['rows'] if r['task']}
    cases = {'S1-quality': [], 'S2-quality': ['S1:quality', 'S1:perf'], 'S2-perf': ['S2:quality']}
    for key, want in cases.items():
        child = ep['children'][key]
        got = _ids_from_context(epic.render_stage_context(child))
        assert got == want, key
        assert by_task[child.name]['inherits_from'] == got, key
    # a stage id absent from the stage list
    orphan = ep['root'] / '.laiath' / 'tasks' / 'orphan-stage'
    _w(orphan / 'task.json', {'parent': ep['parent_dir'].name, 'meta': {'stage_id': 'S9', 'session': 'quality'}})
    assert _ids_from_context(epic.render_stage_context(orphan)) == []
    entries = epic.read_json(ep['handoff_path'])['stages']
    assert epic_view._inherits_from(entries, {'stage': 'S9', 'session': 'quality'}, True) == []


def _entry(session, status, task, perf, waiver):
    e = {'stage': 's1', 'session': session, 'task': task, 'status': status, 'commit': None, 'finished': None,
         'capability_rows_changed': [], 'known_limits': [], 'inherits': {'testset': None, 'smoke_cases': []},
         'smoke_rerun': {'result': 'skipped', 'cases': []}}
    if task is None:
        e['skip'] = {'reason': 'all perf_session skipped'}
    if perf != 'absent':
        e['perf'] = {} if perf == 'no-met' else {'metrics': [], 'met': perf == 'met-true', 'waiver': None}
        if waiver:
            e['perf']['waiver'] = {'by': 'u', 'at': '2026-01-01T00:00:00Z', 'user_quote': 'q'}
    return e


def _expected_verdict(session, status, perf, waiver):
    if perf == 'absent':
        return 'pending' if session == 'perf' and status != 'skipped' else 'n/a'
    if perf == 'no-met':
        return 'pending'
    if perf == 'met-true':
        return 'met'
    return 'waived' if waiver else 'shortfall'


MATRIX = [(s, st, p, w, t)
          for s, st, (p, w), t in itertools.product(
              ('quality', 'perf'), ('pending', 'completed', 'skipped'),
              (('absent', False), ('met-true', False), ('met-false', False), ('met-false', True),
               ('met-true', True), ('no-met', False)),
              ('tk', None))]


def test_row_state_matrix(tmp_path):
    parent = tmp_path / 'ep'
    seen = 0
    for session, status, perf, waiver, task in MATRIX:
        e = _entry(session, status, task, perf, waiver)
        _w(parent / 'handoff.json', {'schema': V2, 'stages': [e]})
        out = _build(parent)
        tag = (session, status, perf, waiver, task)
        assert out['present'] and len(out['rows']) == 1, tag
        r = out['rows'][0]
        assert r['status'] == status and r['task'] == task, tag
        assert r['perf']['verdict'] == _expected_verdict(session, status, perf, waiver), tag
        assert (r['waiver'] is not None) == waiver, tag
        assert r['window'] is None, tag
        assert (r['skip_reason'] == 'all perf_session skipped') == (task is None), tag
        assert set(out) == set(epic_view.empty()), tag
        seen += 1
    assert seen == 72
    # quality pending + skip entry pending: only the quality entry is open (the stage is pending, skip has no task)
    q = _entry('quality', 'pending', 'tk', 'absent', False)
    s = _entry('perf', 'pending', None, 'absent', False)
    _w(parent / 'handoff.json', {'schema': V2, 'stages': [q, s]})
    out = _build(parent)
    assert [r['status'] for r in out['rows']] == ['pending', 'pending']
    assert out['rows'][1]['task'] is None and out['stages'][0]['status'] == 'pending'
    q['status'] = 'completed'
    _w(parent / 'handoff.json', {'schema': V2, 'stages': [q, s]})
    assert _build(parent)['stages'][0]['status'] == 'in_progress'


def test_malformed_shapes_present_flags(tmp_path):
    keys = set(epic_view.empty())
    tasks = tmp_path / 'tasks'
    # parent with children but no handoff.json
    par = tasks / 'ep'
    _w(par / 'task.json', {'children': ['c1'], 'meta': {}})
    _w(tasks / 'c1' / 'task.json', {'parent': 'ep'})
    assert epic_view.find_epic(par) is None and epic_view.find_epic(tasks / 'c1') is None
    out = _build(par)
    assert out['present'] is False and set(out) == keys and out['rows'] == []
    # child whose parent dir is missing
    _w(tasks / 'lost' / 'task.json', {'parent': 'gone'})
    assert epic_view.find_epic(tasks / 'lost') is None
    out = _build(tasks / 'gone', tasks / 'lost')
    assert out['present'] is False and set(out) == keys
    # stages not a list
    _w(par / 'handoff.json', {'schema': V2, 'stages': 'nope'})
    out = _build(par)
    assert out['present'] is False and set(out) == keys and out['warnings']
    # perf not a dict -> perf None
    e = _entry('perf', 'completed', 'c1', 'absent', False)
    e['perf'] = 'bad'
    _w(par / 'handoff.json', {'schema': V2, 'stages': [e]})
    out = _build(par)
    assert out['present'] is True and set(out) == keys
    assert out['rows'][0]['perf'] is None and out['rows'][0]['status'] == 'completed'
    # unparsable finished: row kept, window None
    e = _entry('quality', 'completed', 'c1', 'absent', False)
    e['finished'] = 'not-a-date'
    _w(par / 'handoff.json', {'schema': V2, 'stages': [e]})
    out = _build(par)
    assert out['present'] is True and set(out) == keys and len(out['rows']) == 1
    assert out['rows'][0]['window'] is None
