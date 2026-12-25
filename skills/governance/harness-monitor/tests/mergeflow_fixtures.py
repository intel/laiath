# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Fixtures of the headless combined-session flow (plan C-FLOW, WP6): a 4-stage epic parent whose `request_map` asks
for S1/quality only, built and merged through the real `epic.py` functions (`cmd_confirm`, `cmd_create`, `cmd_merge`),
and `s22` = a harness_sim run that reproduces the order of build 87 (GGUF analysis, scope, epic created, merge, plan).

`epic.py` runs in-process with `epic.repo_root` and `epic.subprocess` stubbed (the `epic_fixtures` stub): no process is
spawned here. `LAIATH_HEADLESS_GOAL` is set around `cmd_merge` only and removed around `cmd_confirm` / `cmd_create`.
"""
import copy
import sys
from argparse import Namespace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import epic_fixtures as ef  # noqa: E402
import harness_sim as hs  # noqa: E402

HEADLESS = 'LAIATH_HEADLESS_GOAL'
PARENT = '11-07-combined-demo'
PLAN_MD = ef.PLAN
SHORT_QUOTE = 'Load the model and run text decode.'
NOT_ASKED = 'the request does not ask for this'
LONG_QUOTE = ('Load the model and run text decode with a very long prompt ' * 6)[:239] + '.'          # 240 characters
LONG_REASON = ('the request names only the first text decode stage and no prefix cache work ' * 3)[:159] + '.'  # 160
KEYS = [(f'S{n}', k) for n in (1, 2, 3, 4) for k in ('quality', 'perf')]  # 8 live sessions of SCOPE4's roadmap

ROADMAP4 = [
    {'id': 'S1', 'title': 'text decode', 'depends_on': [], 'capabilities': ['ar_decode', 'long_context'],
     'exit_criteria': ['x']},
    {'id': 'S2', 'title': 'prefix cache', 'depends_on': ['S1'], 'capabilities': ['radix_cache'],
     'exit_criteria': ['x']},
    {'id': 'S3', 'title': 'batching', 'depends_on': ['S1'], 'capabilities': ['batched_decode', 'max_concurrency'],
     'exit_criteria': ['x']},
    {'id': 'S4', 'title': 'kv quantisation', 'depends_on': ['S1'], 'capabilities': ['turboquant_kv'],
     'exit_criteria': ['x']},
]


def scope4(long_text=False):
    """The 4-stage roadmap (8 live sessions) with a `request_map`: only S1/quality is requested (verbatim quote of
    prd.md); `long_text` gives that quote 240 characters and S2/quality a 160-character reason."""
    quote = LONG_QUOTE if long_text else SHORT_QUOTE
    rm = []
    for stage, session in KEYS:
        if (stage, session) == ('S1', 'quality'):
            rm.append({'stage': stage, 'session': session, 'requested': True, 'quote': quote, 'reason': ''})
        else:
            why = LONG_REASON if long_text and (stage, session) == ('S2', 'quality') else NOT_ASKED
            rm.append({'stage': stage, 'session': session, 'requested': False, 'quote': '', 'reason': why})
    return {'task_type': 'model-enable', 'schema': 'laiath.scope/v2', 'revision': 1, 'capabilities': [],
            'platforms': [], 'roadmap': copy.deepcopy(ROADMAP4), 'request_map': rm}


SCOPE4 = scope4()


def make_parent4(root, long_text=False, created=None):
    """-> the parent task dir `<root>/.laiath/tasks/PARENT`: task.json (optional `createdTs`), prd.md holding the
    quote, scope/scope.json = scope4, plan.md. No epic is created."""
    parent = Path(root) / '.laiath' / 'tasks' / PARENT
    tj = {'meta': {}}
    if created:
        tj['createdTs'] = created
    ef._w(parent / 'task.json', tj)
    ef._w(parent / 'scope' / 'scope.json', scope4(long_text))
    quote = LONG_QUOTE if long_text else SHORT_QUOTE
    (parent / 'prd.md').write_text('# Combined demo request\n\n' + quote + '\n\nOut of scope: everything else.\n',
                                   encoding='utf-8')
    (parent / 'plan.md').write_text(PLAN_MD, encoding='utf-8')
    return parent


def make_epic4(root, long_text=False, created=None):
    """make_parent4 plus `epic.cmd_confirm` and `epic.cmd_create` (interactive env), the way
    `epic_fixtures.make_epic` builds an epic. -> dict(root, parent_dir, handoff_path, children)
    with children = {'S1-quality': dir, ...} (a skipped session has no child)."""
    epic = ef.load_epic()
    root = Path(root)
    parent = make_parent4(root, long_text, created)
    with pytest.MonkeyPatch.context() as mp:
        mp.delenv(HEADLESS, raising=False)
        mp.setattr(epic, 'repo_root', lambda: root)
        mp.setattr(epic, 'subprocess', ef._stub(root))
        assert epic.cmd_confirm(Namespace(parent=str(parent), by='user')) == 0
        assert epic.cmd_create(Namespace(parent=str(parent), refresh_shared=False, assignee='tester')) == 0
    hp = epic.handoff_path(parent)
    h = epic.read_json(hp)
    kids = {f"{e['stage']}-{e['session']}": root / '.laiath' / 'tasks' / e['task'] for e in h['stages'] if e['task']}
    return dict(root=root, parent_dir=parent, handoff_path=hp, children=kids)


def merge(parent):
    """The real `epic.cmd_merge` (headless env set for this call only) on `parent`; it writes merged-prd.md and
    session-merge.json into the parent and points `.current-task` at it. -> the parsed record."""
    epic = ef.load_epic()
    parent = Path(parent)
    root = parent.parents[2]
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv(HEADLESS, '1')
        mp.setattr(epic, 'repo_root', lambda: root)
        mp.setattr(epic, 'subprocess', ef._stub(root))
        rc = epic.cmd_merge(Namespace(task=str(parent)))
    assert rc == 0, f'epic.cmd_merge exit {rc}'
    return ef._r(parent / 'session-merge.json')


def bind(sim, task_dir):
    """Write the sim's `.current-task` (the file the monitor binds to)."""
    cur = sim.root / 'laiath' / '.laiath' / '.current-task'
    cur.write_text(f'.laiath/tasks/{Path(task_dir).name}\n', encoding='utf-8')


def epic_sim(root, create, merged, bound='parent', long_text=False):
    """A harness_sim run (no agents) bound to the parent, or to the S1-quality child (`bound='child'`, needs `create`),
    over `make_epic4` (create) or `make_parent4` (roadmap only), merged through `epic.cmd_merge` when `merged`.
    The caller flushes the sim."""
    sim = hs.Sim(root, elapsed=600)
    lr = sim.root / 'laiath'
    if create:
        ep = make_epic4(lr, long_text)
        parent, kids = ep['parent_dir'], ep['children']
    else:
        parent, kids = make_parent4(lr, long_text), {}
    if merged:
        merge(parent)
    if bound == 'child' or not merged:  # a merged parent binding is what `epic.py merge` wrote itself
        bind(sim, kids['S1-quality'] if bound == 'child' else parent)
    return sim


def s22(root, bound='parent'):
    """Build 87 as the monitor sees it: a plan agent with `GGUF-ANALYSIS: .laiath/tasks/<parent>`, a scope agent,
    then the epic is created and merged (headless), then a running plan L1 agent. The parent task.json createdTs is
    before the first act. `bound='parent'`: `.current-task` = the parent (what `epic.py merge` writes, not rewritten);
    `bound='child'`: `.current-task` = the S1-quality child, whose createdTs is after the scope act (the child-bound
    control that reproduces the build-87 symptoms). The caller flushes the sim."""
    sim = hs.Sim(root, elapsed=4000)
    lr = sim.root / 'laiath'
    rel = f'.laiath/tasks/{PARENT}'
    sim.agent('plan', f'GGUF-ANALYSIS: {rel}\nanalyse the weights of the model', [('Write', dict(file_path='gguf-analysis.md'))],
              handback='gguf analysis done')
    sim.agent('scope', f'Scope the request for {rel}', [('Write', dict(file_path='scope/scope.json'))],
              handback='scope done')
    ep = make_epic4(lr, created=hs.mf._iso(sim.start + 1))
    parent, kids = ep['parent_dir'], ep['children']
    merge(parent)
    if bound == 'child':
        child = kids['S1-quality']
        tj = ef._r(child / 'task.json')
        tj['createdTs'] = hs.mf._iso(sim.t - 5)  # after the scope act, before the plan agent below
        ef._w(child / 'task.json', tj)
        bind(sim, child)
    # bound == 'parent': nothing to write, `epic.cmd_merge` already set `.current-task` to the parent
    sim.agent('plan', 'Level 1 design for the combined session', [('Read', dict(file_path='merged-prd.md'))],
              running=True)
    return sim
