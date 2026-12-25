# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Research workflow view (C-SELECT / C-WRITE): research tasks get the research flow; every other task is unchanged."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import flow_state  # noqa: E402
import flow_verify  # noqa: E402
import harness_sim as hs  # noqa: E402
import server  # noqa: E402
import test_harness_monitor_position as tpos  # noqa: E402

mf = hs.mf
FLOW = json.loads((HERE.parent / 'scripts' / 'flow.json').read_text(encoding='utf-8'))
RESEARCH_IDS = ['r_frame', 'r_read', 'r_synth', 'r_check', 'r_review', 'r_promote']
REPORT = f'.laiath/tasks/{hs.TASK}/research-report.md'
PASS = 'Verdict: PASS'
FAIL = 'VERDICT: FAIL'


def _mark(sim, meta):
    mf._wjson(sim.td / 'task.json', dict(id=hs.TASK, title='Sim task', status='in_progress', type='FE',
                                         createdTs='2026-10-14T00:00:00Z', meta=meta))


def _main_tool(sim, name, **inp):
    sim.n += 1
    tid = f'tu_main_w{sim.n}'
    sim.main.append(mf._asst(sim.t, f'mmw{sim.n}', [mf._tu(tid, name, **inp)], cc=300))
    sim.main.append(mf._result(sim.t + 3, tid, 'ok'))
    sim.t += 10.0


def _research(sim):
    _mark(sim, {'workflow': 'research'})
    sim.agent('research', 'RESEARCH-READ: what does X do', [('Read', dict(file_path='a.rs'))], handback='found')


def _snap(sim, tmp_path):
    _p, snap = tpos._snap(sim, tmp_path)
    return snap, *tpos._parts(snap)


def _ctx(sim, flush=True):
    if flush:
        sim.flush()
    return collect.load_ctx(server.parse_args(['--out', str(sim.root / 'o'), '--once', *sim.args()]))


def test_research_view_nodes_and_edges(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    _research(sim)
    _snap_, nodes, edges = _snap(sim, tmp_path)
    assert sorted(nodes) == sorted(RESEARCH_IDS + ['end_user', 'main_agent'])
    assert len(edges) == 8 + 1
    assert ('end_user', 'main_agent') in edges
    assert nodes['r_read']['runs'] == 1


def test_research_position_walk(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    _mark(sim, {'workflow': 'research'})
    sim.main_bash('python .laiath/scripts/task.py create "q" --workflow research')
    sim.agent('research', 'RESEARCH-READ: sub question', [('Read', dict(file_path='a.rs'))], handback='found')
    sim.agent('research', 'RESEARCH-SYNTH: task dir', [('Read', dict(file_path='a.rs'))], handback='report')
    sim.agent('task-done-audit', 'audit the report', [('Read', dict(file_path='r.md'))], handback=FAIL)
    sim.agent('research', 'RESEARCH-SYNTH: task dir v2', [('Read', dict(file_path='a.rs'))], handback='report2')
    sim.agent('task-done-audit', 'audit the report', [('Read', dict(file_path='r.md'))], handback=PASS)
    _main_tool(sim, 'Edit', file_path=REPORT)
    snap, nodes, edges = _snap(sim, tmp_path)
    assert [nodes[i]['runs'] for i in ('r_frame', 'r_read', 'r_synth', 'r_check', 'r_review')] == [1, 1, 2, 2, 1]
    assert edges[('r_check', 'r_synth')]['count'] == 1  # the FAIL routes back to Write report
    assert edges[('r_check', 'r_review')]['count'] == 1
    assert snap['flow']['position'] == ['r_review']


def test_research_review_needs_edit_after_pass(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    _mark(sim, {'workflow': 'research'})
    _main_tool(sim, 'Write', file_path=REPORT)  # no r_check yet: not a review
    _s, nodes, _e = _snap(sim, tmp_path)
    assert nodes['r_review']['runs'] == 0


def _mixed_session(tmp_path, name):
    sim = hs.Sim(tmp_path / name, elapsed=6000)
    sim.agent('plan', 'Level 1 design', [('Write', dict(file_path='plan.md'))], handback='plan done')
    _main_tool(sim, 'Write', file_path='x.md')
    _main_tool(sim, 'Edit', file_path=REPORT)
    _main_tool(sim, 'MultiEdit', file_path='y.md')
    sim.main_bash('git commit -m x')
    sim.agent('debug', 'debug C04 failure\nObserved: wrong output on C04', [('Bash', dict(command='cargo test'))],
              handback='Observed: wrong output on C04\nRoot cause: read-only diagnosis\nVerdict: diagnosed')
    return sim


def test_non_research_output_identical_and_select_same_object(tmp_path):
    no_flows = {k: v for k, v in FLOW.items() if k != 'flows'}
    for i, meta in enumerate((None, {'workflow': 'other'})):
        sim = _mixed_session(tmp_path, f'm{i}')
        if meta is not None:
            _mark(sim, meta)
        ctx = _ctx(sim)
        full = json.dumps(flow_state.compute(ctx, FLOW), sort_keys=True, default=str)
        ctx2 = _ctx(sim, flush=False)
        bare = json.dumps(flow_state.compute(ctx2, no_flows), sort_keys=True, default=str)
        assert full == bare
        assert flow_state.select_flow(FLOW, collect.task_workflow(ctx)) is FLOW
    assert flow_state.select_flow(FLOW, 'research') is not FLOW
    assert flow_state.select_flow(no_flows, 'research') is no_flows


@pytest.mark.parametrize('content', [
    None, '{not json', '{"id": "x"}', '{"meta": null}', '{"meta": []}', '{"meta": {"workflow": "other"}}',
    '{"meta": {"workflow": 5}}', '[]'])
def test_task_workflow_none_cases(tmp_path, content):
    td = tmp_path / 'td'
    td.mkdir()
    if content is not None:
        (td / 'task.json').write_text(content, encoding='utf-8')
    got = collect.task_workflow(type('C', (), dict(task_dir=td))())
    assert got == ('other' if content and 'other' in content else None)
    assert collect.task_workflow(type('C', (), dict(task_dir=None))()) is None


def test_task_workflow_research(tmp_path):
    (tmp_path / 'task.json').write_text('{"meta": {"workflow": "research"}}', encoding='utf-8')
    assert collect.task_workflow(type('C', (), dict(task_dir=tmp_path))()) == 'research'


def test_research_anchors_in_sources():
    root = HERE.parents[3]
    anchors = list(flow_verify.iter_anchors(FLOW['flows']['research']))
    assert anchors
    for a in anchors:
        assert a['file'] in flow_verify.SOURCES, a
        text = flow_verify.norm((root / a['file']).read_bytes().decode('utf-8', 'replace'))
        assert flow_verify.norm(a['quote']) in text, a


def test_current_task_pointer_selects_research(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    _research(sim)
    assert (sim.root / 'laiath' / '.laiath' / '.current-task').read_text(encoding='utf-8').strip() == f'.laiath/tasks/{hs.TASK}'
    snap, nodes, _e = _snap(sim, tmp_path)  # no explicit --task-dir: resolved through .current-task
    assert 'r_read' in nodes and 'implement' not in nodes
