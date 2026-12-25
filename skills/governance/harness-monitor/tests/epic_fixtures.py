# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Epic fixtures generated through epic.py itself (cmd_create, _perf_verdict, cmd_waive); shared by V01 and V04.

epic.py is imported by path (import-only); no subprocess starts: epic.subprocess is replaced by a stub that
returns a fixed sha for `git rev-parse` and creates the child task dir for `task.py create`.
"""
import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
REPO = HERE.parents[3]
EPIC_PY = REPO / '.laiath' / 'scripts' / 'epic.py'
NOW = 1_800_000_000.0
BASE_SHA = 'a' * 40
Q1_SHA, Q2_SHA, P2_SHA = '1' * 40, '2' * 40, '3' * 40

sys.path.insert(0, str(HM))
import epic_view  # noqa: E402

PLAN = '\n'.join(f'## {h}\n\n- text\n' for h in (
    'Roadmap', 'Shared decisions', 'Baseline inheritance', 'Platform data', 'Stage exit rule'))
SCOPE = {
    'task_type': 'model-enable',
    'platforms': [],
    'capabilities': [{'id': 'thinking', 'state': 'absent', 'evidence': 'none'},
                     {'id': 'mtp_spec', 'state': 'absent', 'evidence': 'none'}],
    'roadmap': [
        {'id': 'S1', 'title': 'api only', 'depends_on': [], 'capabilities': ['thinking'], 'exit_criteria': ['x']},
        {'id': 'S2', 'title': 'spec', 'depends_on': ['S1'], 'capabilities': ['mtp_spec'], 'exit_criteria': ['y']},
    ],
}
TARGETS = ('pct: 60\nprofile_sha: abc\nmetrics:\n'
           '  - {id: tput, cap: mtp_spec, unit: tok/s, bound: 100, min: 60, higher_is_better: true}\n')
STATUS = {'taxonomy': {'perf': {'tput': [{
    'id': 'P01', 'state': 'fresh', 'last_outcome': 'PASS', 'last_run_at': '2026-01-01T00:00:00Z',
    'perf': [{'metric': 'roofline.tput', 'value': 50, 'base': 100}]}]}}}


def load_epic():
    """The epic.py module, or pytest.skip (a skip fails V01's PASSED patterns on purpose)."""
    if 'epic' in sys.modules and getattr(sys.modules['epic'], '__file__', None) == str(EPIC_PY):
        return sys.modules['epic']
    try:
        spec = importlib.util.spec_from_file_location('epic', EPIC_PY)
        mod = importlib.util.module_from_spec(spec)
        sys.modules['epic'] = mod
        spec.loader.exec_module(mod)
    except Exception:
        sys.modules.pop('epic', None)
        pytest.skip('epic.py not importable')
    return mod


def _w(p, d):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, indent=2), encoding='utf-8')


def _r(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def _stub(root):
    """Stands in for subprocess.run inside epic.py: git rev-parse -> BASE_SHA, task.py create -> a child dir."""
    def run(args, **kw):
        if args[:2] == ['git', 'rev-parse']:
            return SimpleNamespace(returncode=0, stdout=BASE_SHA + '\n', stderr='')
        if len(args) > 2 and str(args[1]).endswith('task.py') and args[2] == 'create':
            slug = args[args.index('--slug') + 1]
            par = root / args[args.index('--parent') + 1]
            _w(root / '.laiath' / 'tasks' / slug / 'task.json', {'parent': par.name, 'status': 'planning', 'meta': {}})
            pt = _r(par / 'task.json')
            pt.setdefault('children', []).append(slug)
            _w(par / 'task.json', pt)
            return SimpleNamespace(returncode=0, stdout=f'.laiath/tasks/{slug}\n', stderr='')
        raise AssertionError(f'unexpected subprocess call: {args}')
    return SimpleNamespace(run=run)


def _set_base(epic, child, sha):
    td = epic.read_json(child / 'task.json')
    td.setdefault('meta', {})['base_commit'] = sha
    epic.write_json(child / 'task.json', td)


def make_epic(tmp_path, waive=True):
    """Parent + children built by epic.cmd_create; S1 = skipped perf (thinking), S2 = perf required (mtp_spec) with a
    shortfall perf block from epic._perf_verdict, waived through epic.cmd_waive when `waive`.
    -> {root, parent_dir, handoff_path, children: {'S1-quality': dir, 'S2-quality': dir, 'S2-perf': dir}}"""
    epic = load_epic()
    root = Path(tmp_path)
    tasks = root / '.laiath' / 'tasks'
    parent = tasks / '10-28-demo-epic'
    _w(parent / 'task.json', {'meta': {}})
    _w(parent / 'scope' / 'scope.json', SCOPE)
    (parent / 'plan.md').write_text(PLAN, encoding='utf-8')
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(epic, 'repo_root', lambda: root)
        mp.setattr(epic, 'subprocess', _stub(root))
        assert epic.cmd_confirm(Namespace(parent=str(parent), by='user')) == 0
        assert epic.cmd_create(Namespace(parent=str(parent), refresh_shared=False, assignee='tester')) == 0
        hp = epic.handoff_path(parent)
        h = epic.read_json(hp)
        kids = {f"{e['stage']}-{e['session']}": tasks / e['task'] for e in h['stages'] if e['task']}
        by = {(e['stage'], e['session']): e for e in h['stages']}
        # S1 quality exit (what stage-exit writes inline, epic.py:1057-1074)
        q1 = by[('S1', 'quality')]
        q1.update(status='completed', commit=Q1_SHA, finished=epic.now(),
                  quality={'testset': None, 'summary': None})
        by[('S1', 'perf')].update(status='skipped', commit=Q1_SHA, finished=q1['finished'])
        _set_base(epic, kids['S2-quality'], Q1_SHA)
        # S2 quality exit
        q2 = by[('S2', 'quality')]
        q2.update(status='completed', commit=Q2_SHA, finished=epic.now(), quality={'testset': None, 'summary': None})
        _set_base(epic, kids['S2-perf'], Q2_SHA)
        # S2 perf exit: perf block from the real verdict over a shortfall run
        pdir = kids['S2-perf']
        (pdir / 'perf-targets.yaml').write_text(TARGETS, encoding='utf-8')
        _w(pdir / 'platform-derived.json', {'profile_sha': 'abc', 'pct': 60, 'points': []})
        _w(pdir / 'validation-status.json', STATUS)
        perf, short = epic._perf_verdict(pdir, root)
        assert perf is not None, short
        by[('S2', 'perf')].update(status='completed', commit=P2_SHA, finished=epic.now(), known_limits=list(short),
                                  perf=perf)
        epic.write_json(hp, h)
        if waive:
            assert epic.cmd_waive(Namespace(child=str(pdir), by='tester', quote='ship it')) == 0
    return dict(root=root, parent_dir=parent, handoff_path=hp, children=kids)


def snapshot_epic(tmp_path, bound=None, waive=True):
    """epic_view.build over make_epic's tree, JSON-serialisable; `bound` = a children key (e.g. 'S2-perf') or None."""
    ep = make_epic(tmp_path, waive=waive)
    bt = ep['children'][bound] if bound else None
    out = epic_view.build(ep['parent_dir'], bt if bt is not None else ep['parent_dir'], lambda: [], NOW)
    return json.loads(json.dumps(out))
