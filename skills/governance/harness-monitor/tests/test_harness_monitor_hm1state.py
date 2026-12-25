# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""HM1b (plan section 15, R13 / C-HM1): the Scope node shows `skipped` on a light task type, and the Implement node shows
`<done>/<total> WPs` from the subtask ledger plus the state `partial` (acts done, ledger WPs still open).

Two table-driven tests over the shapes of plan WP-HM1b ULT row U1. Every scenario reads the node dict of one
snapshot, so the state, the note and the `progress` key are pinned together. Positive controls are rows of the
tables: the same run under a mutated input (a heavy / untyped task, a run with the later node removed, a ledger that is
all completed) gives the other state. A `failed` implement act cannot occur with the shipped flow.json (the node has no
`pass_re` / `fail_re`), so those two rows run over a flow.json copy whose implement node has a `fail_re`."""
import builtins
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import harness_sim as hs  # noqa: E402
from test_harness_monitor_debugloop import _review, _snap_parts  # noqa: E402

FLOW = HERE.parent / 'scripts' / 'flow.json'
FAIL_TEXT = 'IMPL-FAILED'


def _rel(sim):
    return sim.td.relative_to(sim.root / 'laiath').as_posix()


def _nodes(sim, tmp_path, flow=None, monkeypatch=None):
    """The node dicts of one snapshot, optionally over a flow.json copy (the monitor opens `flow.json` by path, so that
    one open is redirected to the copy)."""
    out = tmp_path / 'snap'
    out.mkdir(parents=True, exist_ok=True)
    if flow is None:
        return _snap_parts(sim, out)[1]
    alt = out / 'flow-copy.json'
    alt.write_text(json.dumps(flow), encoding='utf-8')
    real_open, target = builtins.open, FLOW.resolve()

    def fake_open(file, *a, **k):
        try:
            if Path(file).resolve() == target:
                file = alt
        except (TypeError, OSError):
            pass
        return real_open(file, *a, **k)
    with monkeypatch.context() as m:
        m.setattr(builtins, 'open', fake_open)
        return _snap_parts(sim, out)[1]


def _fail_flow():
    flow = json.loads(FLOW.read_text(encoding='utf-8'))
    next(n for n in flow['nodes'] if n['id'] == 'implement')['fail_re'] = FAIL_TEXT
    return flow


def _page_note(note):
    """The label line the page draws for a node note (index.html: cut at 19 characters)."""
    return note if len(note) <= 19 else note[:18] + '…'


# ---------------------------------------------------------------- (b) Scope on a light task type

def _task_json(sim, meta=None, raw=None):
    """Rewrite task.json: the Sim's top-level `type: FE` stays (the shape the Sim writes), `meta` is added when given;
    `raw` replaces the whole file (an unreadable task.json)."""
    p = sim.td / 'task.json'
    if raw is not None:
        hs.mf._write(p, raw)
        return
    d = dict(id=hs.TASK, title='Sim task', status='in_progress', type='FE', createdTs='2026-10-14T00:00:00Z')
    if meta is not None:
        d['meta'] = meta
    hs.mf._wjson(p, d)


def _plan(sim):
    sim.agent('plan', 'Level 1 design for sim-task', [('Write', dict(file_path='plan.md'))], handback='plan done')


def _scope_sim(tmp_path, meta=None, raw=None, acts=_plan):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    _task_json(sim, meta, raw)
    acts(sim)
    return sim


def _scope_act_then_plan(sim):
    sim.agent('scope', 'scope the task', [('Write', dict(file_path='scope.json'))], handback='scope done')
    _plan(sim)


def _precheck_only(sim):
    sim.main_bash('python host_ready.py check')


SCOPE_CASES = [
    # id, task.json meta, raw task.json, acts, expected Scope state
    ('light-general', {'task_type': 'general'}, None, _plan, 'skipped'),
    ('light-doc', {'task_type': 'doc'}, None, _plan, 'skipped'),
    ('heavy-feature-enable', {'task_type': 'feature-enable'}, None, _plan, 'idle'),   # control: heavy type
    ('type-unknown', {'task_type': 'FE'}, None, _plan, 'idle'),                      # control: not a task type
    ('untyped-meta', {}, None, _plan, 'idle'),                                       # control: no task_type
    ('light-but-scope-ran', {'task_type': 'general'}, None, _scope_act_then_plan, 'done'),  # control: a scope act exists
    ('light-no-later-node', {'task_type': 'general'}, None, _precheck_only, 'idle'),  # control: nothing started after Scope
    ('top-level-type-only', None, None, _plan, 'idle'),                              # the Sim shape: type='FE' at top level
    ('unreadable-task-json', None, '{"id": "10-14-sim-task", "meta": {"task_type": ', _plan, 'idle'),
]


@pytest.mark.parametrize('name,meta,raw,acts,state', SCOPE_CASES, ids=[c[0] for c in SCOPE_CASES])
def test_scope_skipped_on_light_type(tmp_path, name, meta, raw, acts, state):
    sim = _scope_sim(tmp_path, meta, raw, acts)
    nodes = _nodes(sim, tmp_path)
    assert nodes['scope']['state'] == state, name
    assert nodes['scope']['runs'] == (1 if state == 'done' else 0), name
    assert nodes['plan']['runs'] == (0 if acts is _precheck_only else 1), name


# ---------------------------------------------------------------- (c) Implement progress and `partial`

def _ledger(sim, rows):
    """rows = [(status, owner, brief name)]: ledger items t1.. with briefs under the task's wp/ dir (or a raw brief path
    when the name carries a backslash)."""
    for i, (status, owner, name) in enumerate(rows, 1):
        brief = name if '\\' in name else f'{_rel(sim)}/wp/{name}.md'
        sim.subtask(i, status=status, owner=owner, brief=brief)


def _impl(sim, n=3, failed_last=False, running_last=False):
    """Implement acts WP1..WPn through hs._impl_phase; failed_last: the last act is a separate one whose handback matches
    the `fail_re` of the flow copy."""
    if not failed_last:
        hs._impl_phase(sim, n, running_last=running_last)
        return
    hs._impl_phase(sim, n - 1)
    sim.agent('implement', f'SUBTASK: t{n}\nWP-BRIEF: {_rel(sim)}/wp/WP{n}.md', [('Edit', dict(file_path=f'f{n}.rs'))],
              handback=FAIL_TEXT)


MIXED = [('completed', 'implement', 'WP1'), ('completed', 'implement', 'WP2'), ('pending', 'implement', 'WP3'),
         ('pending', 'implement', 'WP-BUILD-ULT-1'), ('pending', 'implement', 'FIX1'),
         ('cancelled', 'implement', 'WP5'), ('pending', 'plan', 'WP9')]
ALL_DONE = [('completed', 'implement', f'WP{k}') for k in (1, 2, 3)]
OPEN_ONE = [('completed', 'implement', 'WP1'), ('completed', 'implement', 'WP2'), ('in_progress', 'implement', 'WP3')]
BACKSLASH = [('completed', 'implement', 'wp\\WP1.md'), ('pending', 'implement', 'wp\\WP2.md'),
             ('completed', 'implement', 'wp\\WP3.md')]
NO_WP = [('completed', 'implement', 'WP-BUILD-ULT-1'), ('pending', 'implement', 'FIX1'),
         ('cancelled', 'implement', 'WP4'), ('pending', 'plan', 'WP5')]


def _later_review(sim):
    _review(sim, 'abc100')


# id, rows (None: no ledger), implement kwargs, extra act, over the failing flow copy, expected (state, progress)
PROGRESS_CASES = [
    ('mixed-partial', MIXED, {}, None, False, ('partial', dict(done=2, total=3))),
    ('all-completed', ALL_DONE, {}, None, False, ('done', dict(done=3, total=3))),
    ('act-running', OPEN_ONE, dict(running_last=True), None, False, ('running', dict(done=2, total=3))),
    ('failed-act', OPEN_ONE, dict(failed_last=True), None, True, ('failed', dict(done=2, total=3))),
    ('recovered-then-partial', OPEN_ONE, dict(failed_last=True), _later_review, True, ('partial', dict(done=2, total=3))),
    ('recovered-all-completed', ALL_DONE, dict(failed_last=True), _later_review, True, ('done', dict(done=3, total=3))),
    ('no-ledger', None, {}, None, False, ('done', None)),
    ('total-zero', NO_WP, {}, None, False, ('done', None)),
    ('backslash-brief', BACKSLASH, {}, None, False, ('partial', dict(done=2, total=3))),
]


@pytest.mark.parametrize('name,rows,kw,extra,flow_copy,expect', PROGRESS_CASES, ids=[c[0] for c in PROGRESS_CASES])
def test_implement_progress_and_partial(tmp_path, monkeypatch, name, rows, kw, extra, flow_copy, expect):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    _impl(sim, **kw)
    if extra is not None:
        extra(sim)
    if rows is not None:
        _ledger(sim, rows)
    nodes = _nodes(sim, tmp_path, _fail_flow() if flow_copy else None, monkeypatch)
    n = nodes['implement']
    state, progress = expect
    assert n['state'] == state, name
    assert n.get('progress') == progress, name
    if progress is None:
        assert 'note' not in n and 'progress' not in n, name
    else:
        # the count comes first, so the page's 19-character cut keeps it
        assert n['note'].startswith('%d/%d WPs' % (progress['done'], progress['total'])), name
        assert _page_note(n['note']).startswith('%d/%d WPs' % (progress['done'], progress['total'])), name
    assert all(nodes[k].get('progress') is None for k in nodes if k != 'implement'), name


def test_progress_note_keeps_count_before_phase_note():
    """Page cut arithmetic: with the count first (the order flow_state writes), the 19-character cut of a note that also
    carries a phase note still shows `2/3 WPs`; the reverse order would lose it."""
    note = '2/3 WPs' + '; ' + 'phases 1-2 done'
    assert len(note) > 19 and _page_note(note).startswith('2/3 WPs')
    assert not _page_note('phases 1-2 done; ' + '2/3 WPs').startswith('2/3 WPs')  # control: the other order loses it
