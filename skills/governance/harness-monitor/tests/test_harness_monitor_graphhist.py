# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V07: stable problem ids, live graph latest content (D25/D27/D28, test first), graph-history writer (C-GHIST)."""
import hashlib
import importlib.util
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from argparse import Namespace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
NOW = 1_800_000_000.0
sys.path.insert(0, str(HM))
import collect  # noqa: E402
import problems  # noqa: E402
import server  # noqa: E402

spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)


def _args(root):
    return Namespace(home=root / 'home', laiath=root / 'laiath', artifacts=root / 'artifacts', dump=None, work=None,
                     path_map=f'/work/laiath={root / "laiath"},/work/home={root / "home"}', now=NOW, issue=123,
                     build=9, run_url='http://j/9', env='ptl-linux', model='m', timeout_h='2', cost_limit='50')


def _ctx(tmp_path):
    mf.build(tmp_path, 'debugging', NOW)
    return collect.load_ctx(_args(tmp_path))


def _graph(path, exps, pids=None, bug='bug', age=0):
    d = dict(bug=bug, experiments=[dict(id=e, status='done') for e in exps])
    if pids is not None:
        d['problem_ids'] = pids
    Path(path).write_text(json.dumps(d), encoding='utf-8')
    t = NOW - age
    os.utime(path, (t, t))


def _own(ctx, path, aid='adbg2'):
    """K8 `write` evidence: the running debug of the 'debugging' fixture wrote the graph at `path`."""
    a = ctx.run.agents[aid]
    tid = f'ev_{len(a.tu)}'
    inp = dict(file_path=str(path).replace('\\', '/'))
    a.seq.append((NOW - 1, 'Write', inp, tid))
    a.tu[tid] = ('Write', inp)
    a.results[tid] = (False, 'ok')


def _node_ids(g):
    return {n['id'] for n in g['nodes']}


def test_problem_ids_stable(tmp_path):
    ctx = _ctx(tmp_path)
    a = [p for p in problems.compute(ctx)['problems']]
    b = [p for p in problems.compute(ctx)['problems']]
    assert a and all(isinstance(p['id'], str) and p['id'] for p in a)
    assert [p['id'] for p in a] == [p['id'] for p in b]
    assert len({p['id'] for p in a}) == len(a)
    for p in a:
        assert p['id'] == (p['kind'] if p.get('kind') else p['agent_id'])
        assert p['graph_file'] is None


def test_live_graph_latest_content(tmp_path):
    """D25: not reproduced at base - every compute re-parses the graph files, the newest is selected."""
    ctx = _ctx(tmp_path)
    _graph(ctx.task_dir / 'debug-graph.json', ['e1'], age=20)
    g = problems.compute(ctx)['debug_graph']
    assert 'exp:e1' in _node_ids(g) and 'exp:e2' not in _node_ids(g)
    _graph(ctx.task_dir / 'debug-graph-2.json', ['e1', 'e2'], bug='newer', age=5)
    _own(ctx, ctx.task_dir / 'debug-graph-2.json')
    g = problems.compute(ctx)['debug_graph']
    assert g['bug'] == 'newer' and 'exp:e2' in _node_ids(g)


def test_graph_rewrite_in_place(tmp_path):
    """D27: not reproduced at base - the same path rewritten shows its new nodes on the next compute."""
    ctx = _ctx(tmp_path)
    gp = ctx.task_dir / 'debug-graph.json'
    _graph(gp, ['e1'], age=20)
    assert 'exp:e2' not in _node_ids(problems.compute(ctx)['debug_graph'])
    _graph(gp, ['e1', 'e2'], age=5)
    g = problems.compute(collect.load_ctx(_args(tmp_path)))['debug_graph']
    assert 'exp:e2' in _node_ids(g)


def test_workspace_graph_newer_repro(tmp_path):
    """D28: reproduced at base (the workspace glob was used only when the task dir held no graph, so a newer
    workspace graph was hidden); `_graph_paths` now adds workspace graphs newer than every task-dir graph."""
    ctx = _ctx(tmp_path)
    _graph(ctx.task_dir / 'debug-graph.json', ['e1'], age=100)
    ws = tmp_path / 'laiath' / '.laiath' / 'workspace' / 'dev'
    ws.mkdir(parents=True, exist_ok=True)
    _graph(ws / 'debug-graph-old.json', ['o1'], bug='older', age=200)
    _graph(ws / 'debug-graph-w.json', ['e1', 'w1'], bug='workspace', age=10)
    _own(ctx, ws / 'debug-graph-w.json')
    g = problems.compute(ctx)['debug_graph']
    assert g['path'].endswith('debug-graph-w.json') and 'exp:w1' in _node_ids(g)
    assert not any(x['path'].endswith('debug-graph-old.json') for x in g['graphs'])


def _state(tmp_path, with_graph=True):
    mf.build(tmp_path, 'debugging', time.time())
    ctx = collect.load_ctx(_args(tmp_path))
    gfile = ctx.task_dir / 'debug-graph.json'
    if with_graph:
        d = dict(bug='b', problem_ids=['C04'], experiments=[dict(id='e1', status='done')])
        gfile.write_text(json.dumps(d), encoding='utf-8')
    out = tmp_path / 'out'
    args = server.parse_args(['--home', str(tmp_path / 'home'), '--laiath', str(tmp_path / 'laiath'),
                              '--artifacts', str(tmp_path / 'artifacts'), '--out', str(out), '--issue', '123',
                              '--build', '9', '--run-url', 'http://j/9', '--env', 'ptl-linux', '--model', 'm',
                              '--timeout-h', '2', '--cost-limit', '50',
                              '--path-map', f'/work/laiath={tmp_path / "laiath"},/work/home={tmp_path / "home"}'])
    return server.State(args), gfile, None


def _tree(root):
    return sorted((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in Path(root).rglob('*') if p.is_file())


def _owner_row(snap):
    rows = [p for p in snap['problems'] if p.get('graph_file')]
    assert len(rows) == 1, [(p['id'], p.get('graph_file')) for p in snap['problems']]
    return rows[0]


def test_ghist_under_out_only(tmp_path):
    state, gfile, _ = _state(tmp_path)
    before = _tree(tmp_path / 'laiath') + _tree(tmp_path / 'home')
    snap = state.collect_once()
    assert _tree(tmp_path / 'laiath') + _tree(tmp_path / 'home') == before
    row = _owner_row(snap)
    f = tmp_path / 'out' / 'graph-history' / (row['id'] + '.json')
    assert row['graph_file'] == f'graph-history/{row["id"]}.json' and f.is_file()
    data = json.loads(f.read_text(encoding='utf-8'))
    assert data['problem_id'] == row['id'] and data['bug'] == 'b'
    assert data['source_sha256'] == hashlib.sha256(gfile.read_bytes()).hexdigest()
    assert [p.name for p in (tmp_path / 'out' / 'graph-history').iterdir()] == [row['id'] + '.json']


def test_ghist_stat_then_hash(tmp_path, monkeypatch):
    state, gfile, _ = _state(tmp_path)
    calls = []
    in_scope = []  # non-empty only while write_graph_history runs (the artifact store also hashes via server.hashlib)
    entered = []
    real = hashlib.sha256
    real_wgh = server.write_graph_history

    def wrapped(*a, **k):
        in_scope.append(1)
        entered.append(1)
        try:
            return real_wgh(*a, **k)
        finally:
            in_scope.pop()

    def counting_sha256(*a, **k):
        if in_scope:
            calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(server, 'write_graph_history', wrapped)
    monkeypatch.setattr(server, 'hashlib', Namespace(sha256=counting_sha256))
    snap = state.collect_once()
    f = tmp_path / 'out' / 'graph-history' / (_owner_row(snap)['id'] + '.json')
    assert len(calls) == 1
    w0 = json.loads(f.read_text(encoding='utf-8'))['written_at']
    state.collect_once()  # unchanged stat: no hash, no write
    assert len(calls) == 1 and json.loads(f.read_text(encoding='utf-8'))['written_at'] == w0
    time.sleep(0.02)
    os.utime(gfile, (NOW, NOW))  # same bytes, new mtime: hashed, not written
    state.collect_once()
    assert len(calls) == 2 and json.loads(f.read_text(encoding='utf-8'))['written_at'] == w0
    time.sleep(0.02)
    gfile.write_text(json.dumps(dict(bug='b2', problem_ids=['C04'], experiments=[dict(id='e1', status='done'),
                                                                                  dict(id='e2', status='done')])),
                     encoding='utf-8')
    state.collect_once()  # changed bytes: hashed and written
    data = json.loads(f.read_text(encoding='utf-8'))
    assert len(calls) == 3 and data['written_at'] != w0 and data['bug'] == 'b2'
    assert len(entered) == 4 and not in_scope  # the scoped counter did not pass vacuously


def test_ghist_first_observation_once(tmp_path):
    state, gfile, _ = _state(tmp_path)
    snap = state.collect_once()
    f = tmp_path / 'out' / 'graph-history' / (_owner_row(snap)['id'] + '.json')
    w0 = json.loads(f.read_text(encoding='utf-8'))['written_at']
    memo = {}  # a restarted monitor: empty memo, file already there with the same source
    server.write_graph_history(state.out, snap, memo, now=w0 + 999)
    assert json.loads(f.read_text(encoding='utf-8'))['written_at'] == w0
    assert list(memo)


def test_ghist_no_foreign_state(tmp_path):
    """RT-26: an older episode member (its graph's newest member is another problem) writes no file and gets None."""
    g = dict(path=str(tmp_path / 'g.json'), bug='b', nodes=[], problem='newer', live=False, live_by=None,
             problem_ids=[], now=None, evidence='write')
    Path(g['path']).write_text('{}', encoding='utf-8')
    snap = dict(debug_graph=dict(graphs=[g]),
                problems=[dict(id='older', graph=0, graph_file=None), dict(id='newer', graph=0, graph_file=None)])
    out = tmp_path / 'out'
    server.write_graph_history(out, snap, {})
    assert sorted(p.name for p in (out / 'graph-history').iterdir()) == ['newer.json']
    assert snap['problems'][0]['graph_file'] is None
    assert snap['problems'][1]['graph_file'] == 'graph-history/newer.json'
    assert json.loads((out / 'graph-history' / 'newer.json').read_text(encoding='utf-8'))['problem_id'] == 'newer'


def test_ghist_route(tmp_path):
    state, _, _ = _state(tmp_path)
    snap = state.collect_once()
    pid = _owner_row(snap)['id']
    httpd = server.ThreadingHTTPServer(('127.0.0.1', 0), server.make_handler(state))
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f'http://127.0.0.1:{port}'
        with urllib.request.urlopen(f'{base}/graph-history/{pid}.json') as r:
            assert r.status == 200 and json.load(r)['problem_id'] == pid
        for bad in ('/graph-history/nope.json', '/graph-history/..%2fsnapshot.json', '/graph-history/a/b.json'):
            try:
                urllib.request.urlopen(base + bad)
                raise AssertionError('expected 404: ' + bad)
            except urllib.error.HTTPError as e:
                assert e.code == 404
    finally:
        httpd.shutdown()


def _hsnap(tmp_path, ids):
    gs, ps = [], []
    for i, pid in enumerate(ids):
        g = dict(path=str(tmp_path / f'{pid}.src.json'), bug=pid, nodes=[], problem=pid, live=False, live_by=None,
                 problem_ids=[], now=None, evidence='write')
        Path(g['path']).write_text(json.dumps(dict(v=pid)), encoding='utf-8')
        gs.append(g)
        ps.append(dict(id=pid, graph=i, graph_file=None))
    return dict(debug_graph=dict(graphs=gs), problems=ps)


def test_ghist_replace_failure_retried(tmp_path, monkeypatch):
    """RT-09: a failed replace leaves no .tmp, other ids are written, the failed id is retried next round."""
    snap = _hsnap(tmp_path, ['a1', 'b2'])
    out, memo = tmp_path / 'out', {}
    real, calls = os.replace, []

    def flaky(src, dst):
        if Path(dst).name == 'a1.json' and not calls:
            calls.append(1)
            raise PermissionError('locked')
        return real(src, dst)

    monkeypatch.setattr(server.os, 'replace', flaky)
    server.write_graph_history(out, snap, memo)
    hist = out / 'graph-history'
    assert sorted(p.name for p in hist.iterdir()) == ['b2.json']
    assert 'a1' not in memo and snap['problems'][0]['graph_file'] is None
    Path(snap['debug_graph']['graphs'][0]['path']).write_text(json.dumps(dict(v='new')), encoding='utf-8')
    server.write_graph_history(out, snap, memo)
    assert sorted(p.name for p in hist.iterdir()) == ['a1.json', 'b2.json']
    assert snap['problems'][0]['graph_file'] == 'graph-history/a1.json'
    assert json.loads((hist / 'a1.json').read_text(encoding='utf-8'))['source_sha256'] == \
        hashlib.sha256(Path(snap['debug_graph']['graphs'][0]['path']).read_bytes()).hexdigest()


def test_render_static_embeds_problem_ids_only(tmp_path):
    """RT-10: only graph-history files whose stem is a row id are embedded; nothing is deleted."""
    import render_static
    out = tmp_path / 'out'
    (out / 'graph-history').mkdir(parents=True)
    (out / 'snapshot.json').write_text(json.dumps(dict(problems=[dict(id='a1')])), encoding='utf-8')
    (out / 'graph-history' / 'a1.json').write_text(json.dumps(dict(bug='A')), encoding='utf-8')
    (out / 'graph-history' / 'z9.json').write_text(json.dumps(dict(bug='Z')), encoding='utf-8')
    page = render_static.render_snapshot(out / 'snapshot.json')
    emb = json.loads(page.split('<script id="snapshot" type="application/json">')[1].split('</script>')[0])
    assert emb['graph_history'] == {'a1': dict(bug='A')}
    assert (out / 'graph-history' / 'z9.json').is_file()


def _own_graph(tmp_path, name, problem, evidence, path=None):
    p = path or str(tmp_path / name)
    if path is None:
        Path(p).write_text(json.dumps(dict(v=name)), encoding='utf-8')
    return dict(path=p, bug=name, nodes=[], problem=problem, live=False, live_by=None, problem_ids=[], now=None,
                evidence=evidence)


def test_history_only_owned_with_evidence(tmp_path):
    """R21: a file is written only for the graph's owner and only with evidence; the body carries the evidence."""
    g = _own_graph(tmp_path, 'X.json', 'A', 'write')
    snap = dict(debug_graph=dict(graphs=[g]), problems=[dict(id='A', graph=0, graph_file=None)])
    out = tmp_path / 'out1'
    server.write_graph_history(out, snap, {})
    assert snap['problems'][0]['graph_file'] == 'graph-history/A.json'
    assert json.loads((out / 'graph-history' / 'A.json').read_text(encoding='utf-8'))['evidence'] == 'write'
    # same graph, no evidence: no file, no graph_file
    g2 = dict(g, evidence=None)
    snap = dict(debug_graph=dict(graphs=[g2]), problems=[dict(id='A', graph=0, graph_file='stale')])
    out = tmp_path / 'out2'
    server.write_graph_history(out, snap, {})
    assert snap['problems'][0]['graph_file'] is None and not (out / 'graph-history' / 'A.json').exists()
    # graph owned by another problem: nothing for this pid
    g3 = dict(g, problem='B')
    snap = dict(debug_graph=dict(graphs=[g3]), problems=[dict(id='A', graph=0, graph_file=None)])
    out = tmp_path / 'out3'
    server.write_graph_history(out, snap, {})
    assert snap['problems'][0]['graph_file'] is None and not (out / 'graph-history' / 'A.json').exists()


_X_CONTAINER = '/work/laiath/.laiath/tasks/T/debug-graph-4.json'
_X_HOST = r'G:\x\.laiath\tasks\T\debug-graph-4.json'


@pytest.mark.parametrize('case', ['loaded-not-owned', 'no-evidence-key', 'source-gone-with-evidence',
                                  'loaded-other-form'])
def test_stale_history_ignored(tmp_path, monkeypatch, case):
    """R22: an old file for a row with no graph shows only when it has evidence and its source is not loaded."""
    out = tmp_path / 'out'
    hist = out / 'graph-history'
    hist.mkdir(parents=True)
    body = dict(problem_id='A', path=str(tmp_path / 'X.json'), bug='old')
    graphs = []
    if case == 'loaded-not-owned':
        body['evidence'] = 'write'
        graphs = [_own_graph(tmp_path, 'X.json', 'B', 'write')]
        expect = None
    elif case == 'no-evidence-key':
        expect = None
    elif case == 'source-gone-with-evidence':
        body['evidence'] = 'write'
        expect = 'graph-history/A.json'
    else:
        body.update(evidence='write', path=_X_CONTAINER)
        graphs = [_own_graph(tmp_path, 'unused', 'B', 'write', path=_X_HOST)]
        expect = None
    (hist / 'A.json').write_text(json.dumps(body), encoding='utf-8')
    problems_ = [dict(id='A', graph=None, graph_file=None)]
    if graphs:
        problems_.append(dict(id='B', graph=0, graph_file=None))
    snap = dict(debug_graph=dict(graphs=graphs), problems=problems_)
    memo = {}
    server.write_graph_history(out, snap, memo)
    assert snap['problems'][0]['graph_file'] == expect
    assert (hist / 'A.json').is_file()  # never deleted
    reads = []
    real = Path.read_text

    def counting(self, *a, **k):
        if self.name == 'A.json':
            reads.append(1)
        return real(self, *a, **k)

    monkeypatch.setattr(Path, 'read_text', counting)
    server.write_graph_history(out, snap, memo)
    assert snap['problems'][0]['graph_file'] == expect and not reads


def test_history_rewritten_when_evidence_missing(tmp_path):
    """L2-RT DA-67: a base-format file (no `evidence`) for an owned graph gains it; an unchanged state rewrites nothing."""
    g = _own_graph(tmp_path, 'X.json', 'A', 'write')
    sha = hashlib.sha256(Path(g['path']).read_bytes()).hexdigest()
    out = tmp_path / 'out'
    hist = out / 'graph-history'
    hist.mkdir(parents=True)
    dest = hist / 'A.json'
    dest.write_text(json.dumps(dict(problem_id='A', path=g['path'], bug='X.json', source_sha256=sha)),
                    encoding='utf-8')
    snap = dict(debug_graph=dict(graphs=[g]), problems=[dict(id='A', graph=0, graph_file=None)])
    memo = {}
    server.write_graph_history(out, snap, memo)
    assert json.loads(dest.read_text(encoding='utf-8'))['evidence'] == 'write'
    mt = dest.stat().st_mtime_ns
    time.sleep(0.02)
    server.write_graph_history(out, snap, memo)
    assert dest.stat().st_mtime_ns == mt
    snap = dict(debug_graph=dict(graphs=[]), problems=[dict(id='A', graph=None, graph_file=None)])
    server.write_graph_history(out, snap, memo)
    assert snap['problems'][0]['graph_file'] == 'graph-history/A.json'
