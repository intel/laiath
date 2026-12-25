# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""R5: epic_view.build_plan / collect.epic_section `epic-plan` source (plan C3).

Hand-written s0 / sK / handoff fixtures; no subprocess.
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
NOW = 1_800_000_000.0

sys.path.insert(0, str(HM))
import collect  # noqa: E402
import epic_view  # noqa: E402

PLAN = {
    'schema': 'laiath.epic-plan/v1',
    'sessions': [
        {'k': 1, 'stage': 'S1', 'session': 'quality', 'title': 'core api'},
        {'k': 2, 'stage': 'S1', 'session': 'perf', 'title': 'core perf'},
    ],
    'not_done': ['S2/quality'],
}


def _w(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d), encoding='utf-8')


def _ctx(td):
    return SimpleNamespace(task_dir=td, now=NOW, args=SimpleNamespace(laiath=None, projects_dir=None))


def _tasks(tmp_path):
    return tmp_path / '.laiath' / 'tasks'


def test_s0_epic_plan_source(tmp_path):
    td = _tasks(tmp_path) / 's0'
    _w(td / 'task.json', {'status': 'in_progress', 'meta': {}})
    _w(td / 'epic-plan.json', PLAN)
    out = collect.epic_section(_ctx(td))
    assert out['source'] == 'epic-plan' and out['present'] is True
    assert len(out['rows']) == 3
    assert [r['status'] for r in out['rows']] == ['planned', 'planned', 'not_requested']
    assert out['rows'][2]['stage'] == 'S2' and out['rows'][2]['reason']
    assert out['rows'][0]['why'] == 'core api'


@pytest.mark.parametrize('absolute', [False, True])
def test_sk_epic_plan_source(tmp_path, absolute):
    tasks = _tasks(tmp_path)
    s0, s1, s2 = tasks / 's0', tasks / 's1', tasks / 's2'
    _w(s0 / 'task.json', {'status': 'completed', 'meta': {}})
    _w(s0 / 'epic-plan.json', PLAN)
    _w(s1 / 'task.json', {'status': 'completed', 'meta': {}})
    rel = lambda p: str(p) if absolute else p.relative_to(tmp_path).as_posix()  # noqa: E731
    _w(s0 / 'epic-sessions.json', {'1': rel(s1), '2': rel(s2)})
    _w(s2 / 'task.json', {'status': 'in_progress',
                          'meta': {'epic_tests': {'plan_file': rel(s0 / 'epic-plan.json'), 'k': 2,
                                                  'parent': rel(s0)}}})
    out = collect.epic_section(_ctx(s2))
    assert out['source'] == 'epic-plan'
    assert len(out['rows']) == 3
    assert out['rows'][1]['status'] == 'in_progress'
    assert out['rows'][0]['status'] == 'completed'
    assert out['rows'][0]['task'] == 's1'
    assert out['focus'] == 1


def test_build_plan_relative_sessions_map_resolves_from_repo_root(tmp_path):
    tasks = _tasks(tmp_path)
    s0, s1 = tasks / 's0', tasks / 's1'
    _w(s1 / 'task.json', {'status': 'completed', 'meta': {}})
    out = epic_view.build_plan(s0, PLAN, 2, {'1': s1.relative_to(tmp_path).as_posix()}, NOW)
    assert out['rows'][0]['status'] == 'completed'
    assert out['rows'][0]['task'] == 's1'


def test_sk_unresolved_plan_file_falls_through(tmp_path):
    s2 = _tasks(tmp_path) / 's2'
    _w(s2 / 'task.json', {'status': 'in_progress',
                          'meta': {'epic_tests': {'plan_file': '.laiath/tasks/nope/epic-plan.json', 'k': 1}}})
    out = collect.epic_section(_ctx(s2))
    assert out['source'] != 'epic-plan' and out['present'] is False


def test_handoff_wins_over_epic_plan(tmp_path):
    tasks = _tasks(tmp_path)
    parent = tasks / 'ep'
    _w(parent / 'task.json', {'children': ['c1'], 'status': 'in_progress', 'meta': {}})
    _w(parent / 'handoff.json', {'schema': 'laiath.epic-handoff/v2', 'stages': [
        {'stage': 'S1', 'session': 'quality', 'task': 'c1', 'status': 'pending', 'commit': None, 'finished': None,
         'capability_rows_changed': [], 'known_limits': [], 'inherits': {'testset': None, 'smoke_cases': []},
         'smoke_rerun': {'result': 'skipped', 'cases': []}}]})
    _w(parent / 'epic-plan.json', PLAN)
    _w(tasks / 'c1' / 'task.json', {'parent': 'ep', 'meta': {}})
    out = collect.epic_section(_ctx(parent))
    assert out['source'] == 'epic'


def test_index_html_has_epic_plan_src_line():
    html = (HM / 'static' / 'index.html').read_text(encoding='utf-8')
    assert "ep.source==='epic-plan'?'sessions from: epic plan (epic-plan.json)'" in html
