# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Task binding, repo head and flow-drift classification in the local and external-run (artifacts) layouts."""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from argparse import Namespace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
sys.path.insert(0, str(HM))
import collect  # noqa: E402
import flow_verify  # noqa: E402
import local_monitor as lm  # noqa: E402

spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)

SHA = 'f' * 40


def _external_layout(root):
    return Namespace(home=str(root / 'home'), laiath=str(root / 'laiath'), artifacts=str(root / 'artifacts'),
                     dump=None, work=None, now=None, env='ptl-linux',
                     path_map=f'/work/laiath={root / "laiath"},/work/home={root / "home"}')


def _local(root, pdir=None, task_dir=None):
    repo = root / 'laiath'
    pdir = pdir or root / 'home' / '.claude' / 'projects' / lm.project_slug(repo)
    return Namespace(home=str(root / 'home'), laiath=str(repo), projects_dir=str(pdir), task_dir=task_dir,
                     artifacts=None, dump=None, work=None, now=None, path_map=None, env='local')


def _build(tmp_path, local):
    root = tmp_path / 'fx'
    mf.build(root, 'debugging', time.time())
    if local:
        shutil.copytree(root / 'home' / '.claude' / 'projects' / mf.PROJ,
                        root / 'home' / '.claude' / 'projects' / lm.project_slug(root / 'laiath'))
        # the local transcript stem is a UUID: the session pointer binds the task (the legacy file is not read with a sid)
        sess = root / 'laiath' / '.laiath' / '.sessions'
        sess.mkdir(parents=True, exist_ok=True)
        (sess / f'{mf.SID}.task').write_text(f'.laiath/tasks/{mf.TASK}\n', encoding='utf-8')
    return root


def _header(args):
    ctx = collect.load_ctx(args)
    return collect.header(ctx), ctx.warnings


def _age(p, secs):
    t = time.time() - secs
    os.utime(p, (t, t))


# ----------------------------------------------------------------------------- defect 1: task binding

def test_local_no_session_pointer_never_guesses_a_task(tmp_path):
    # HOOK-CHANGE-TRIAGE 2026-12-22 verdict: TEST-WRONG -- collect._find_task_dir reads only `.sessions/<sid>.task`
    # when the transcript sid is known (task isolation, never the shared legacy file or the mtime guess); the old
    # assertions expected the mtime fallback with a sid present and failed on the branch base before WP15.
    root = _build(tmp_path, local=True)
    laiath = root / 'laiath'
    (laiath / '.laiath' / '.current-task').unlink()
    pointer = laiath / '.laiath' / '.sessions' / f'{mf.SID}.task'
    pointer.unlink()
    tj = laiath / '.laiath' / 'tasks' / mf.TASK / 'task.json'
    os.utime(tj, None)  # a task.json touched during this session is still never guessed when the sid has no pointer
    h, _ = _header(_local(root))
    assert h['task'] is None and h['cases_total'] == 0 and h['gate_clear'] is None and h['head_commit'] is None
    # no transcript (no session start) -> no mtime fallback either
    empty = root / 'home' / '.claude' / 'projects' / 'empty'
    empty.mkdir()
    assert _header(_local(root, pdir=empty))[0]['task'] is None
    # the session pointer wins regardless of task.json age; --task wins over everything
    pointer.write_text(f'.laiath/tasks/{mf.TASK}\n', encoding='utf-8')
    _age(tj, 7200)
    h, _ = _header(_local(root))
    assert h['task'] == mf.TASK and h['cases_total'] == 6
    other = tmp_path / 'other-task'
    other.mkdir()
    assert _header(_local(root, task_dir=str(other)))[0]['task'] == 'other-task'


def test_find_task_dir_without_sid_resolves_session_pointer(tmp_path):
    st = tmp_path / '.laiath'
    (st / '.sessions').mkdir(parents=True)
    (st / 'tasks' / 't-a').mkdir(parents=True)
    (st / 'tasks' / 't-b').mkdir(parents=True)
    (st / '.sessions' / 'sa.task').write_text('.laiath/tasks/t-a\n', encoding='utf-8')
    (st / '.sessions' / 'sb.task').write_text('.laiath/tasks/t-b\n', encoding='utf-8')
    _age(st / '.sessions' / 'sa.task', 100)
    d = collect._find_task_dir(tmp_path, {}, None)
    assert d is not None and d.name == 't-b'          # no legacy file: newest live session pointer
    (st / '.current-task').write_text('.laiath/tasks/t-a\n', encoding='utf-8')
    assert collect._find_task_dir(tmp_path, {}, None).name == 't-a'   # legacy still wins


def test_external_task_binding_by_resolve_start(tmp_path):
    root = _build(tmp_path, local=False)
    laiath = root / 'laiath'
    (laiath / '.laiath' / '.current-task').unlink()
    tj = laiath / '.laiath' / 'tasks' / mf.TASK / 'task.json'
    assert _header(_external_layout(root))[0]['task'] == mf.TASK  # task.json written after resolve_start
    _age(tj, 7200)
    assert _header(_external_layout(root))[0]['task'] is None
    (root / 'artifacts' / 'resolve_state.json').unlink()  # waiting: no resolve_start -> newest task (unchanged)
    assert _header(_external_layout(root))[0]['task'] == mf.TASK


def test_external_harness_created_task_predates_resolve_start(tmp_path):
    """Headless-launcher shape: the launcher creates the task dir (task.json, prd.md) ~0.12 s before it stamps
    resolve_start, and no .current-task exists -> the task, its committed validation rows still bind."""
    root = _build(tmp_path, local=False)
    laiath = root / 'laiath'
    (laiath / '.laiath' / '.current-task').unlink()
    start = json.loads((root / 'artifacts' / 'resolve_state.json').read_text(encoding='utf-8'))['resolve_start']
    td = laiath / '.laiath' / 'tasks' / mf.TASK
    for n in ('task.json', 'prd.md'):
        if (td / n).is_file():
            os.utime(td / n, (start - 0.12, start - 0.12))
    ctx = collect.load_ctx(_external_layout(root))
    assert collect.header(ctx)['task'] == mf.TASK
    v = collect.validation_rows(ctx)
    assert v['committed']['present'] and v['committed']['rows']
    os.utime(td / 'task.json', (start - 7200, start - 7200))  # a previous run's task stays unbound
    assert _header(_external_layout(root))[0]['task'] is None


# ----------------------------------------------------------------------------- defect 1: head semantics

def _git(repo, head, refs=None, packed=None):
    g = repo / '.git'
    g.mkdir(parents=True)
    (g / 'HEAD').write_text(head + '\n', encoding='utf-8')
    for ref, sha in (refs or {}).items():
        (g / ref).parent.mkdir(parents=True, exist_ok=True)
        (g / ref).write_text(sha + '\n', encoding='utf-8')
    if packed:
        (g / 'packed-refs').write_text('# pack-refs with: peeled\n' + ''.join(f'{s} {r}\n' for r, s in packed.items()),
                                       encoding='utf-8')
    return g


def test_git_head_forms(tmp_path):
    a = tmp_path / 'a'
    _git(a, 'ref: refs/heads/b', refs={'refs/heads/b': 'a' * 40})
    assert collect.git_head(a) == 'a' * 40
    b = tmp_path / 'b'
    _git(b, 'ref: refs/heads/b', packed={'refs/heads/b': 'b' * 40})
    assert collect.git_head(b) == 'b' * 40
    c = tmp_path / 'c'
    _git(c, 'c' * 40)
    assert collect.git_head(c) == 'c' * 40
    # linked worktree: .git file -> <main>/.git/worktrees/wt (HEAD there, refs in the common dir)
    wtg = a / '.git' / 'worktrees' / 'wt'
    wtg.mkdir(parents=True)
    (wtg / 'HEAD').write_text('ref: refs/heads/w\n', encoding='utf-8')
    (wtg / 'commondir').write_text('../..\n', encoding='utf-8')
    (a / '.git' / 'refs' / 'heads' / 'w').write_text('d' * 40 + '\n', encoding='utf-8')
    wt = tmp_path / 'wt'
    wt.mkdir()
    (wt / '.git').write_text(f'gitdir: {wtg}\n', encoding='utf-8')
    assert collect.git_head(wt) == 'd' * 40
    assert collect.git_head(tmp_path / 'none') is None


def test_git_head_matches_git_on_this_checkout():
    repo = HERE.parents[3]
    if not (repo / '.git').exists() or not shutil.which('git'):
        pytest.skip('no git checkout')
    r = subprocess.run(['git', '-C', str(repo), 'rev-parse', 'HEAD'], capture_output=True, text=True)
    assert collect.git_head(repo) == r.stdout.strip()


@pytest.mark.parametrize('local', [True, False])
def test_header_repo_head_vs_status_head(tmp_path, local):
    root = _build(tmp_path, local)
    _git(root / 'laiath', 'ref: refs/heads/x', refs={'refs/heads/x': SHA})
    h, _ = _header(_local(root) if local else _external_layout(root))
    assert h['repo_head'] == SHA and h['head_commit'] == 'abc124'  # status head stays the status file's own field


def _linked_worktree(tmp_path, host_gitdir_text):
    """Main clone with branch w at 'd'*40 and a worktree whose .git file reads `gitdir: <host_gitdir_text>`."""
    main = tmp_path / 'x'
    _git(main, 'ref: refs/heads/m', refs={'refs/heads/m': 'a' * 40, 'refs/heads/w': 'd' * 40})
    wtg = main / '.git' / 'worktrees' / 'w'
    wtg.mkdir(parents=True)
    (wtg / 'HEAD').write_text('ref: refs/heads/w\n', encoding='utf-8')
    (wtg / 'commondir').write_text('../..\n', encoding='utf-8')
    wt = tmp_path / 'wt'
    wt.mkdir()
    (wt / '.git').write_text(f'gitdir: {host_gitdir_text}\n', encoding='utf-8')
    return main, wtg, wt


def test_git_head_worktree_path_map(tmp_path):
    _, _, wt = _linked_worktree(tmp_path, '/host/x/.git/worktrees/w')
    pmap = f'/host/x={tmp_path / "x"}'
    assert collect.git_head(wt, pmap) == 'd' * 40
    assert collect.git_head(wt) is None
    assert collect.git_head(wt, '/other=/nowhere') is None


def test_git_dirs_forms(tmp_path):
    clone = tmp_path / 'c'
    g = _git(clone, 'c' * 40)
    assert collect.git_dirs(clone) == (g, g)
    assert collect.git_dirs(tmp_path / 'none') is None
    main, wtg, wt = _linked_worktree(tmp_path, str(tmp_path / 'x' / '.git' / 'worktrees' / 'w'))
    gd, cd = collect.git_dirs(wt)
    assert gd == wtg and cd.resolve() == (main / '.git').resolve()
    # absolute commondir that only exists under the mapped root
    (wtg / 'commondir').write_text('/host/x/.git\n', encoding='utf-8')
    assert collect.git_dirs(wt, f'/host/x={main}')[1] == main / '.git'
    assert collect.git_head(wt, f'/host/x={main}') == 'd' * 40


def test_git_dirs_this_worktree():
    repo = HERE.parents[3]
    if not (repo / '.git').is_file():
        pytest.skip('not a linked worktree')
    gd, cd = collect.git_dirs(repo)
    assert gd != cd and (cd / 'HEAD').is_file()
    assert cd.name == '.git' and cd.resolve() == Path(
        subprocess.run(['git', '-C', str(repo), 'rev-parse', '--git-common-dir'], capture_output=True, text=True,
                       cwd=str(repo)).stdout.strip()).resolve()


def test_header_repo_head_ci_path_map_worktree(tmp_path):
    root = _build(tmp_path, local=False)
    laiath = root / 'laiath'
    main = tmp_path / 'x'
    _git(main, 'ref: refs/heads/m', refs={'refs/heads/w': 'd' * 40})
    wtg = main / '.git' / 'worktrees' / 'w'
    wtg.mkdir(parents=True)
    (wtg / 'HEAD').write_text('ref: refs/heads/w\n', encoding='utf-8')
    (wtg / 'commondir').write_text('../..\n', encoding='utf-8')
    (laiath / '.git').write_text('gitdir: /host/x/.git/worktrees/w\n', encoding='utf-8')
    args = _external_layout(root)
    args.path_map += f',/host/x={main}'
    h, _ = _header(args)
    assert h['repo_head'] == collect.git_head(laiath, args.path_map) == 'd' * 40


# ----------------------------------------------------------------------------- defect 2: drift classification

def _own_tree(root, flow):
    """A LAIATH tree that `flow` was synced to: every anchor quote present, hashes written over it."""
    files = {}
    for a in flow_verify.iter_anchors(flow):
        files.setdefault(a['file'], []).append(a['quote'])
    for rel in set(flow_verify.SOURCES) | set(files):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(f'# {rel}\n' + '\n'.join(files.get(rel, [])) + '\n', encoding='utf-8', newline='\n')  # LF as committed
    flow_verify.write_hashes(flow, root)
    return root


def _flow():
    return json.loads((HM / 'flow.json').read_text(encoding='utf-8'))


def _copy(src, dst):
    shutil.copytree(src, dst)
    return dst


def test_assess_kinds(tmp_path):
    flow = _flow()
    own = _own_tree(tmp_path / 'own', flow)
    assert flow_verify.assess(flow, own, own) == dict(kind=None, severity=None, drift=[], nodes=[], basis=None)
    # older checkout without check_verdict.py (harness_test vs harness_monitor): skew, warn, names the node
    t = _copy(own, tmp_path / 't1')
    (t / '.laiath' / 'scripts' / 'check_verdict.py').unlink()
    a = flow_verify.assess(flow, t, own)
    assert a['kind'] == 'skew' and a['severity'] == 'warn' and 'fix_plan' in a['nodes']
    assert 'MISSING-FILE .laiath/scripts/check_verdict.py' in a['drift']
    # only a hash change (anchors all present): skew, info
    t = _copy(own, tmp_path / 't2')
    with open(t / '.claude' / 'agents' / 'debug.md', 'a', encoding='utf-8') as f:
        f.write('new optional field\n')
    a = flow_verify.assess(flow, t, own)
    assert a == dict(kind='skew', severity='info', drift=['CHANGED .claude/agents/debug.md'], nodes=[], basis='own-match')
    # monitor tree without workflow files (sparse checkout): cannot blame flow.json -> skew
    bare = tmp_path / 'bare'
    bare.mkdir()
    assert flow_verify.assess(flow, t, bare)['kind'] == 'skew'
    # flow.json differs from its own tree; these trees are not git repos, so the direction is unknown (L35 has the
    # git cases): neutral undecided
    a = flow_verify.assess(flow, t, t)
    assert (a['kind'], a['basis']) == ('undecided', 'no-git')
    own2 = _copy(t, tmp_path / 'own2')
    a = flow_verify.assess(flow, t, own2)
    assert (a['kind'], a['basis'], a['severity']) == ('undecided', 'no-git', 'info')


@pytest.mark.parametrize('local', [True, False])
def test_flow_section_skew_not_stale(tmp_path, monkeypatch, local):
    root = _build(tmp_path, local)
    flow = _flow()
    own = _own_tree(tmp_path / 'own', flow)
    hm = tmp_path / 'hm'
    hm.mkdir()
    (hm / 'flow.json').write_text(json.dumps(flow), encoding='utf-8')
    monkeypatch.setattr(collect, '_HERE', hm)
    monkeypatch.setattr(flow_verify, 'OWN', own)
    for rel in flow['sources']:  # monitored checkout = the own tree minus check_verdict.py
        dst = root / 'laiath' / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(own / rel, dst)
    (root / 'laiath' / '.laiath' / 'scripts' / 'check_verdict.py').unlink()
    snap = collect.build_snapshot(collect.load_ctx(_local(root) if local else _external_layout(root)))
    f = snap['flow']
    assert f['stale'] is False and f['drift_kind'] == 'skew' and f['drift_severity'] == 'warn'
    assert 'fix_plan' in f['drift_nodes'] and f['drift']
    shutil.copy(own / '.laiath' / 'scripts' / 'check_verdict.py', root / 'laiath' / '.laiath' / 'scripts')
    f = collect.build_snapshot(collect.load_ctx(_local(root) if local else _external_layout(root)))['flow']
    assert f['drift'] == [] and f['drift_kind'] is None and f['stale'] is False


_STUB_TAIL = "console.log(JSON.stringify({cls:ids.drift.children.map(c=>c.className),txt:ids.drift.textContent}));"


@pytest.mark.parametrize('flowpatch,cls,needle', [
    (dict(stale=False, drift_kind='skew', drift_severity='info', drift=['CHANGED .claude/agents/debug.md'],
          drift_nodes=[]), ['banner info'], 'another workflow version'),
    (dict(stale=False, drift_kind='skew', drift_severity='warn', drift=['MISSING-FILE x'], drift_nodes=['fix_plan']),
     ['banner'], 'may not apply: fix_plan'),
    (dict(stale=False, drift_kind='undecided', drift_severity='warn', drift=['MISSING-FILE x'], drift_nodes=['fix_plan']),
     ['banner'], 'cannot tell which is newer'),
    (dict(stale=False, drift_kind='undecided', drift_severity='info', drift=['CHANGED CLAUDE.md'], drift_nodes=[]),
     ['banner info'], 'cannot tell which is newer'),
    (dict(stale=True, drift_kind='stale', drift_severity='warn', drift=['CHANGED CLAUDE.md'], drift_nodes=[]),
     ['banner'], 're-sync flow.json'),
    (dict(stale=True, drift=['CHANGED CLAUDE.md']), ['banner'], 're-sync flow.json'),  # pre-drift_kind snapshot
    (dict(stale=False, drift=[], drift_kind=None), [], ''),
])
def test_page_drift_banner(tmp_path, flowpatch, cls, needle):
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    import test_harness_monitor_page as tp
    root = _build(tmp_path, local=False)
    out = tmp_path / 'out'
    subprocess.run([sys.executable, str(HM / 'server.py'), '--home', str(root / 'home'), '--laiath',
                    str(root / 'laiath'), '--artifacts', str(root / 'artifacts'), '--out', str(out), '--once',
                    '--path-map', f'/work/laiath={root / "laiath"},/work/home={root / "home"}'],
                   check=True, timeout=120)
    snap = json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))
    for k in ('drift_kind', 'drift_severity', 'drift_nodes'):
        snap['flow'].pop(k, None)
    snap['flow'].update(flowpatch)
    sp = tmp_path / 's.json'
    sp.write_text(json.dumps(snap), encoding='utf-8')
    page = tmp_path / 'p.html'
    subprocess.run([sys.executable, str(HM / 'render_static.py'), '--snapshot', str(sp), '--out', str(page)],
                   check=True, timeout=60)
    stub = tp._STUB[:tp._STUB.rindex('console.log(')] + _STUB_TAIL
    r = subprocess.run([node, '-e', stub, str(page)], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d['cls'] == cls and needle in d['txt']
    if 'undecided' == flowpatch.get('drift_kind'):
        assert 're-sync' not in d['txt']


# ----------------------------------------------------------------------------- defect 3: named agent type

def _meta(root, local, aid):
    sub = root / 'home' / '.claude' / 'projects' / (lm.project_slug(root / 'laiath') if local else mf.PROJ)
    return sub / mf.SID / 'subagents' / f'agent-{aid}.meta.json'


def _snap(root, local):
    return collect.build_snapshot(collect.load_ctx(_local(root) if local else _external_layout(root)))


def _states(snap):
    return {n['id']: n['state'] for n in snap['flow']['nodes']}


def test_agent_type_resolution_order():
    import hra_lib
    assert hra_lib.agent_type({'agentType': 'debug'}) == 'debug'  # old meta
    assert hra_lib.agent_type({'agentType': 'debug-hm', 'customAgentType': 'debug'}) == 'debug'
    assert hra_lib.agent_type({'agentType': 'debug-hm', 'customAgentType': 'x', 'spawnedAgentType': 'debug'}) == 'debug'
    assert hra_lib.agent_type({}) == '?' and hra_lib.agent_type(None) == '?'


@pytest.mark.parametrize('local', [True, False])
def test_named_subagent_type(tmp_path, local):
    root = _build(tmp_path, local)
    base = _snap(root, local)
    assert any(a['type'] == 'debug' for a in base['header']['current_agents'])  # unnamed (agentType only)
    mp = _meta(root, local, 'adbg2')
    m = json.loads(mp.read_text(encoding='utf-8'))
    m.update(agentType='debug-hm', name='debug-hm', customAgentType='debug', spawnedAgentType='debug')
    mp.write_text(json.dumps(m), encoding='utf-8')
    named = _snap(root, local)
    assert [a['type'] for a in named['header']['current_agents']] == [a['type'] for a in base['header']['current_agents']]
    assert _states(named) == _states(base)
    assert [r['agent_type'] for r in named['subtasks']['rows']] == [r['agent_type'] for r in base['subtasks']['rows']]
    assert [p.get('agent_id') for p in named['problems']] == [p.get('agent_id') for p in base['problems']]
    # control: the name alone (the old agentType-only read) loses the type
    del m['customAgentType'], m['spawnedAgentType']
    mp.write_text(json.dumps(m), encoding='utf-8')
    assert any(a['type'] == 'debug-hm' for a in _snap(root, local)['header']['current_agents'])


# ----------------------------------------------------------------------------- item 4: debug running, no graph

@pytest.mark.parametrize('local', [True, False])
def test_debug_graph_hint(tmp_path, local):
    root = _build(tmp_path, local)
    td = root / 'laiath' / '.laiath' / 'tasks' / mf.TASK
    assert _snap(root, local)['debug_graph']['hint'] is None  # graph present
    (td / 'debug-graph.json').unlink()
    dg = _snap(root, local)['debug_graph']
    assert dg['present'] is False and dg['hint'] == collect.DEBUG_NO_GRAPH_HINT  # adbg2 (debug) still running
    mp = _meta(root, local, 'adbg2')  # named spawn resolves to debug too
    m = json.loads(mp.read_text(encoding='utf-8'))
    m.update(agentType='debug-hm', spawnedAgentType='debug')
    mp.write_text(json.dumps(m), encoding='utf-8')
    assert _snap(root, local)['debug_graph']['hint'] == collect.DEBUG_NO_GRAPH_HINT
    _age(mp.with_suffix('').with_suffix('.jsonl'), 3 * collect.RUNNING_STALE_S)  # no longer running
    assert _snap(root, local)['debug_graph']['hint'] is None


@pytest.mark.parametrize('hint,needle', [(collect.DEBUG_NO_GRAPH_HINT, collect.DEBUG_NO_GRAPH_HINT),
                                         (None, 'no debug graph')])
def test_page_debug_graph_hint(tmp_path, hint, needle):
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    import test_harness_monitor_page as tp
    root = _build(tmp_path, local=False)
    snap = _snap(root, False)
    snap['debug_graph'] = dict(present=False, live=False, path=None, bug=None, nodes=[], graphs=[], selected=None,
                               hint=hint)
    snap['problems'] = []
    sp = tmp_path / 's.json'
    sp.write_text(json.dumps(snap, default=str), encoding='utf-8')
    page = tmp_path / 'p.html'
    subprocess.run([sys.executable, str(HM / 'render_static.py'), '--snapshot', str(sp), '--out', str(page)],
                   check=True, timeout=60)
    stub = tp._STUB[:tp._STUB.rindex('console.log(')] + "console.log(JSON.stringify({dg:ids.dg.textContent}));"
    r = subprocess.run([node, '-e', stub, str(page)], capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)['dg'] == needle
