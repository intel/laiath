# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""K8: a debug graph belongs to a problem only on evidence (write / task line / report), never by case overlap."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import problems  # noqa: E402

TASK_DIR = '/mon/laiath/.laiath/tasks/T1'
FIXTURE = HERE / 'fixtures' / 'build75_graphown.json'


def _gpath(name):
    return f'{TASK_DIR}/{name}'


def _winpath(name):
    return f'C:\\work\\.laiath\\tasks\\T1\\{name}'


def _agent(aid, writes=(), denied=(), errors=()):
    a = collect.hra_lib.Agent(aid=aid, type='debug')
    n = 0
    for fp, kind in [(w, 'ok') for w in writes] + [(w, 'denied') for w in denied] + [(w, 'error') for w in errors]:
        n += 1
        tid = f't{n}'
        a.tu[tid] = ('Write', {'file_path': fp})
        if kind == 'ok':
            a.results[tid] = (False, 'File created successfully')
        elif kind == 'denied':
            a.results[tid] = (True, 'PreToolUse:Write hook blocked')
            a.not_run.add(tid)
        else:
            a.results[tid] = (True, 'Exit code 1\nboom')
    return a


def _prob(i, cases, report='', state='fixed'):
    return dict(id=f'p{i}', agent_id=f'p{i}', cases=list(cases), state=state, started_at=float(i), report=report, title='t')


def _graph(name, problem_ids=()):
    return dict(path=_gpath(name), bug='b', nodes=[], ids=set(), mtime=0.0, problem_ids=list(problem_ids), now=None)


def _ctx(monkeypatch, agents, tasks):
    ctx = SimpleNamespace(run=SimpleNamespace(agents=agents), warnings=[], now=0.0)
    monkeypatch.setattr(collect, 'agent_path', lambda c, aid: aid)
    monkeypatch.setattr(collect, 'first_prompt', lambda p: tasks.get(p, ''))
    monkeypatch.setattr(collect, 'resolve_ended', lambda c: True)
    return ctx


def _setup(monkeypatch, graphs, specs):
    """specs: [dict(cases, report, writes, denied, errors, task)] -> (ctx, gs, probs)."""
    probs, agents, tasks = [], {}, {}
    for i, s in enumerate(specs):
        probs.append(_prob(i, s.get('cases', []), s.get('report', ''), s.get('state', 'fixed')))
        agents[f'p{i}'] = _agent(f'p{i}', s.get('writes', ()), s.get('denied', ()), s.get('errors', ()))
        tasks[f'p{i}'] = s.get('task', '')
    ctx = _ctx(monkeypatch, agents, tasks)
    monkeypatch.setattr(problems, '_graph_paths', lambda c: [g['path'] for g in graphs])
    byp = {g['path']: g for g in graphs}
    monkeypatch.setattr(problems, '_one_graph', lambda c, p: dict(byp[p]))
    return ctx, [dict(g) for g in graphs], probs


G1 = _winpath('debug-graph.json')
G4 = _winpath('debug-graph-4.json')
G5 = _winpath('debug-graph-5.json')
WAIT_G1 = f'WAITING ON EXPERIMENT e1 — {_gpath("debug-graph.json")}\n\nwaiting'

ROWS = [
    # id, graphs, specs, owners, kinds
    ('explicit-ids-no-evidence', [('debug-graph.json', ['V01'])], [dict(cases=['V01'])], [None], [None]),
    ('single-graph-no-evidence', [('debug-graph.json', [])], [dict(cases=['V01'], state='fixing')], [None], [None]),
    ('overlap-no-evidence', [('debug-graph.json', ['V01']), ('debug-graph-2.json', ['V02'])],
     [dict(cases=['V01']), dict(cases=['V02'])], [None, None], [None, None]),
    ('write', [('debug-graph.json', [])], [dict(writes=[G1])], [0], ['write']),
    ('write-denied', [('debug-graph.json', [])], [dict(denied=[G1])], [None], [None]),
    ('write-error', [('debug-graph.json', [])], [dict(errors=[G1])], [None], [None]),
    ('task-line', [('debug-graph.json', [])], [dict(task=f'resume-debug {G1}')], [0], ['task_line']),
    ('report-cites', [('debug-graph.json', [])],
     [dict(report=f'The graph {_gpath("debug-graph.json")} was reused here.')], [0], ['report']),
    ('ids-tie-break-among-holders', [('debug-graph.json', ['V01'])],
     [dict(cases=['V01'], writes=[G1]), dict(cases=['V02'], writes=[G1])], [0], ['write']),
    ('latest-among-holders', [('debug-graph.json', [])],
     [dict(cases=['V01'], writes=[G1]), dict(cases=['V02'], writes=[G1])], [1], ['write']),
    ('write-beats-report-mention', [('debug-graph-4.json', ['V01'])],
     [dict(cases=['V01'], writes=[G4]),
      dict(cases=['V16', 'V01'], report='see debug-graph-4.json from the V01 debug')], [0], ['write']),
    ('report-only-holder', [('debug-graph.json', ['V01'])],
     [dict(cases=['V01']), dict(cases=['V02'], report='uses debug-graph.json')], [1], ['report']),
    ('wait-line-is-strong', [('debug-graph.json', [])],
     [dict(cases=['V01'], report=WAIT_G1), dict(cases=['V02'], report='also debug-graph.json is mentioned')],
     [0], ['report']),
    ('resume-task-line', [('debug-graph.json', [])],
     [dict(writes=[G1]), dict(task=f'resume-debug {G1}')], [1], ['task_line']),
    # HG-019 (#33): the RADIX debug's task line names the HINT graph as context; it wrote its own graph
    ('writer-cites-other-graph-as-context', [('debug-graph-4.json', ['V03']), ('debug-graph-5.json', ['V03'])],
     [dict(cases=['V03'], writes=[G4]),
      dict(cases=['V03'], task=f'V03 RADIX fail; {G4} is the HINT graph', writes=[G5])], [0, 1], ['write', 'write']),
    # HG-019 (#33): a running resume-debug has no case ids yet; it is the newest holder and owns the graph
    ('running-resume-without-cases', [('debug-graph-5.json', ['V03'])],
     [dict(cases=['V03'], writes=[G5]), dict(cases=[], task=f'resume-debug {G5}', state='fixing')], [1], ['task_line']),
]


@pytest.mark.parametrize('name,graphs,specs,owners,kinds', ROWS, ids=[r[0] for r in ROWS])
def test_graph_owner_by_evidence(monkeypatch, name, graphs, specs, owners, kinds):
    gl = [_graph(n, ids) for n, ids in graphs]
    ctx, gs, probs = _setup(monkeypatch, gl, specs)
    ev = problems._evidence(ctx, gs, probs)
    assert problems._assign(gs, probs, ev) == owners
    for k, (o, kind) in enumerate(zip(owners, kinds)):
        assert (ev[o][k] if o is not None else None) == kind
    # the exported graph / problem rows agree with the owner (DA-33)
    out = problems._graphs(ctx, probs)
    for k, o in enumerate(owners):
        assert out[k]['problem'] == (probs[o]['agent_id'] if o is not None else None)
        assert out[k]['evidence'] == kinds[k]
        if o is not None:
            assert probs[o]['graph'] is not None and probs[o]['graph_evidence'] == kinds[k]
    if name == 'write-beats-report-mention':
        assert probs[1]['graph'] is None and probs[1]['graph_evidence'] is None
    if name == 'wait-line-is-strong':
        assert probs[1]['graph'] is None
    if name == 'writer-cites-other-graph-as-context':
        assert probs[1]['graph'] == 1 and probs[0]['graph'] == 0


def test_episode_members_are_evidence_holders(monkeypatch):
    graphs = [_graph('debug-graph.json', ['V03'])]
    specs = [dict(cases=['V01'], writes=[G1]),
             dict(cases=['V02'], report=WAIT_G1),
             dict(cases=['V03'])]  # overlaps problem_ids only
    ctx, gs, probs = _setup(monkeypatch, graphs, specs)
    out = problems._graphs(ctx, probs)
    assert out[0]['problem'] == 'p1'  # newest holder; the overlap-only p2 is no holder
    assert probs[0]['graph'] == probs[1]['graph'] == 0 and probs[2]['graph'] is None
    assert probs[2]['graph_evidence'] is None and probs[0]['graph_evidence'] == 'write'
    assert probs[1]['graph_evidence'] == 'report'
    ev = problems._evidence(ctx, [dict(g) for g in graphs], probs)
    assert problems._episode(ctx, [dict(g) for g in graphs], probs, [1], ev)[0] == [[0, 1]]


def test_v01_v16_sharing_build75(monkeypatch):
    fx = json.loads(FIXTURE.read_text(encoding='utf-8'))
    graphs = [dict(path=g['path'], bug='b', nodes=[], ids=set(), mtime=0.0, problem_ids=g['problem_ids'], now=None)
              for g in fx['graphs']]
    probs = [dict(r, in_debug=False) for r in fx['problems']]
    byid = {p['id']: p for p in probs}
    # the V01 debug's transcript is not part of the evidence: the write of its own graph is the stub
    agents = {'a9fd807534d9dbf23': _agent('a9fd807534d9dbf23', writes=[graphs[3]['path']])}
    ctx = _ctx(monkeypatch, agents, {})
    monkeypatch.setattr(problems, '_graph_paths', lambda c: [g['path'] for g in graphs])
    byp = {g['path']: g for g in graphs}
    monkeypatch.setattr(problems, '_one_graph', lambda c, p: dict(byp[p]))
    assert not problems._cites_any(byid['a4b6c27cdcf0762f7']['report'])  # the V16 report cites no graph file
    out = problems._graphs(ctx, probs)
    owner = {Path(g['path']).name: g['problem'] for g in out}
    assert owner['debug-graph-4.json'] == 'a9fd807534d9dbf23'
    assert owner['debug-graph-5.json'] == 'a9fc477b6add9e3e2'
    assert owner['debug-graph.json'] is None and owner['debug-graph-2.json'] is None and owner['debug-graph-3.json'] is None
    assert byid['a4b6c27cdcf0762f7']['graph'] is None and byid['a4b6c27cdcf0762f7']['graph_evidence'] is None
    v01 = byid['a9fd807534d9dbf23']
    assert Path(out[v01['graph']]['path']).name == 'debug-graph-4.json' and v01['graph_evidence'] == 'write'
    last = byid['a9fc477b6add9e3e2']
    assert Path(out[last['graph']]['path']).name == 'debug-graph-5.json' and last['graph_evidence'] == 'report'
