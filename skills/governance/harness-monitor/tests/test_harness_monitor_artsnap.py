# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V02 (D1 D3 D7 D8 D16 D27): the collector side of the Artifacts & iterations section: provenance from real Sim
transcripts, the debug-graph catalogue, stage badges / DEFAULTS, HEAD without a git spawn, the `extra_links` hook of the args reaching the section."""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402

sys.path.insert(0, str(hs.SERVER.parent))
import collect  # noqa: E402
import server  # noqa: E402

mf = hs.mf
heavy = pytest.mark.heavy  # build_snapshot on a Sim may spawn git (flow_verify); the smoke guard only lets marked tests do that

PLAN = f'.laiath/tasks/{hs.TASK}/plan.md'


def _ctx(sim, *extra):
    sim.flush()
    args = server.parse_args(['--once', '--out', str(sim.root / 'out'), *sim.args(*extra)])
    return collect.load_ctx(args)


def _ver(rel, rev, at):
    return dict(rev=rev, sha256='%064x' % rev, size=10, binary=False, captured_at=at, stored='task/%s/r%d' % (rel, rev))


def _index(sim, files, git=None):
    d = dict(schema='harness-monitor-files/v1', history='on', bytes=0, cap_mb=0, files=files,
             git=git if git is not None else dict(available=False))
    mf._wjson(sim.root / 'out' / 'files' / 'index.json', d)


def _entry(rel, owner, versions, versioned=True):
    return {rel: dict(versioned=versioned, owner=owner, sig=[10, 1], versions=versions)}


def _row(sec, rel):
    return next(f for f in sec['files'] if f['path'] == rel)


def _replan_sim(root):
    """S14 shape (plan -> red-team -> L2-RT -> implement -> review -> smoke FAIL -> debug contract-wrong -> check escalate ->
    re-plan) with both plan.md writes on the task-dir path. Returns (sim, first plan t0, re-plan t0)."""
    sim = hs.Sim(root, elapsed=3600)
    ta = sim.t
    sim.agent('plan', 'SUBTASK: t5\nLevel 1 design for sim-task', [('Write', dict(file_path=PLAN))], handback='plan done')
    sim.agent('red-team', 'Red-team the testset (testset mode)', [('Read', dict(file_path='ts.yaml'))],
              handback=hs.RT_BLOCK)
    sim.agent('plan', 'L2-RT dispose RT-DISPOSE C01', [('Edit', dict(file_path='plan.md'))], handback='disposed')
    hs._impl_phase(sim, 3)
    hs._review_ok(sim)
    sim.runner(f'{hs.TASKRUN} --tier smoke', handback='smoke exit 1: C04 FAIL', results='err')
    for k in (1, 2, 3):
        sim.subtask(k)
    sim.subtask(4, 'FIX brief WP', status='pending', created=sim.start + 2000)
    hs._cases(sim, {1: 'PASS', 2: 'PASS', 3: 'PASS', 4: 'FAIL', 5: 'PASS'}, new=(3, 5))
    for k, oc in enumerate(('PASS', 'FAIL', 'FAIL', 'PASS')):
        sim.run_rec('C04', oc, k)
    sim.run_rec('C01', 'PASS', 9)
    sim.agent('debug', 'debug C04 failure\nObserved: wrong output on C04', [('Bash', dict(command='cargo test'))],
              handback='Observed: contract mismatch\nRoot cause: plan contract wrong\nVerdict: contract-wrong\n'
                       'NEXT: plan')
    sim.agent('check', 'CHECK-MODE: review abc200', [('Read', dict(file_path='a.rs')), mf.record_call('review', 'escalate')],
              handback='FINDING F1 plan.md:10 contract-wrong\nno clear')
    tb = sim.t
    sim.agent('plan', 'Re-plan: contract-wrong for F1', [('Edit', dict(file_path=PLAN))], handback='replanned')
    return sim, ta, tb


@heavy
def test_provenance_plan_and_fix_plan(tmp_path):
    sim, ta, tb = _replan_sim(tmp_path / 'w')
    mf._write(sim.td / 'plan.md', 'plan v2\n')
    ctx = _ctx(sim)
    _index(sim, _entry('plan.md', 'plan', [_ver('plan.md', 1, ta + 20), _ver('plan.md', 2, tb + 20)]))
    v = _row(collect.artifacts_section(ctx), 'plan.md')['versions']
    assert len(v) == 2
    w1, w2 = v[0]['writer'], v[1]['writer']
    assert (w1['kind'], w1['agent_type'], w1['subtask'], w1['node']) == ('agent', 'plan', 't5', 'plan')
    assert (w2['kind'], w2['agent_type'], w2['node']) == ('agent', 'plan', 'fix_plan')


@heavy
def test_provenance_tool_match(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    sim.case(1, outcome='PASS')
    t = sim.t
    sim.main_bash(hs.TASKRUN)
    ctx = _ctx(sim)
    _index(sim, _entry('validation-status.json', 'smoke', [_ver('validation-status.json', 1, t + 5)], versioned=False))
    w = _row(collect.artifacts_section(ctx), 'validation-status.json')['versions'][0]['writer']
    assert w['kind'] == 'tool' and w['tool'] == 'validation_status.py'


@heavy
def test_provenance_edit_count_merged(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    t = sim.t
    sim.agent('plan', 'SUBTASK: t5\nLevel 1 design for sim-task', [('Edit', dict(file_path=PLAN))] * 3,
              handback='plan done')
    mf._write(sim.td / 'plan.md', 'plan\n')
    ctx = _ctx(sim)
    _index(sim, _entry('plan.md', 'plan', [_ver('plan.md', 1, t + 20)]))
    v = _row(collect.artifacts_section(ctx), 'plan.md')['versions']
    assert len(v) == 1 and v[0]['writer']['edits'] == 3


@heavy
def test_failed_write_is_not_an_edit(tmp_path):
    """RT-8: a Write/Edit whose tool_result is an error / hook denial is no edit and never the version's writer."""
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    sim.agent('plan', 'SUBTASK: t5\nLevel 1 design for sim-task', [('Write', dict(file_path=PLAN))] * 2,
              results=[('err', 'PreToolUse:Write hook denied'), 'ok'], handback='plan done')
    t = sim.t
    sim.agent('plan', 'SUBTASK: t6\nsecond writer', [('Write', dict(file_path=PLAN))],
              results=[('err', 'PreToolUse:Write hook denied')], handback='denied')
    mf._write(sim.td / 'plan.md', 'plan\n')
    ctx = _ctx(sim)
    _index(sim, _entry('plan.md', 'plan', [_ver('plan.md', 1, t + 20)]))
    w = _row(collect.artifacts_section(ctx), 'plan.md')['versions'][0]['writer']
    assert w['kind'] == 'agent' and w['subtask'] == 't5' and w['edits'] == 1


@heavy
def test_debug_graph_versioned(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    exps = [dict(id='e1', command='run C04 #1', status='done', hypothesis='off-by-one')]
    sim.graph(exps, name='debug-graph-x.json')
    snap = collect.build_snapshot(_ctx(sim))
    row = _row(snap['artifacts'], 'debug-graph-x.json')
    assert row['owner'] == 'dbg_debug' and row['versioned'] is True
    assert all(p.get('graph_file') is None for p in snap['problems'])


@heavy
def test_badges_and_defaults(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    mf._write(sim.td / 'plan.md', 'plan\n')
    ctx = _ctx(sim)
    snap = collect.build_snapshot(ctx)
    nodes = snap['flow']['nodes']
    assert nodes
    assert all(isinstance(n['artifacts'], int) and isinstance(n['rework'], int) for n in nodes)
    assert snap['artifacts']['present'] is True
    ctx2 = _ctx(hs.Sim(tmp_path / 'w2', elapsed=4000))
    ctx2.task_dir = None
    sec = collect.artifacts_section(ctx2)
    assert sec == collect.DEFAULTS['artifacts'](None) and sec['present'] is False


@heavy
def test_head_no_spawn(tmp_path, monkeypatch):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    sha = 'c0ffee' * 6 + 'abcd'
    g = sim.root / 'laiath' / '.git'
    (g / 'refs' / 'heads').mkdir(parents=True)
    (g / 'HEAD').write_text('ref: refs/heads/main\n', encoding='utf-8')
    (g / 'refs' / 'heads' / 'main').write_text(sha + '\n', encoding='utf-8')
    ctx = _ctx(sim)

    def boom(*a, **k):
        raise AssertionError('artifact_sources spawned a process')
    monkeypatch.setattr(subprocess, 'run', boom)
    monkeypatch.setattr(subprocess, 'Popen', boom)
    src = collect.artifact_sources(ctx)
    assert src['head'] == sha
    assert Path(src['gitdir']) == g
    assert src['base_sha'] == 'base000'


@heavy
def test_extra_links_hook_reaches_section(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    sim.case(1, outcome='PASS')
    ctx = _ctx(sim)
    ctx.args.extra_links = lambda kind, task, rel: 'http://x/9/' + kind
    git = dict(available=True, base_sha='base000', commits=[], worktree=None, pin=None,
               build=dict(added=3, deleted=1, stored='build.diff'))
    _index(sim, _entry('validation-testset.yaml', 'plan', [_ver('validation-testset.yaml', 1, sim.now - 10)]), git)
    sec = collect.artifacts_section(ctx)
    assert _row(sec, 'validation-testset.yaml')['href_ext'] == 'http://x/9/file'
    assert sec['final_url'] == 'http://x/9/final'
    assert sec['build_diff']['href_ext'] == 'http://x/9/diff'
