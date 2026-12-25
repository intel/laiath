# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V04: the artifact store served over HTTP, the collect_once order and the agent-return tick
(plan.md A6 / A7; D11 D12 D15 D16 D25 D29 D31; RT-2, RT-16).

Heavy tests use a real `git init` fixture repo (a fixed number of git calls, no loop re-invokes git) and a real
`ThreadingHTTPServer` on port 0 (one serve thread, shut down in `finally`). `test_notify_tick_captures` is light."""
import builtins
import contextlib
import hashlib
import json
import shutil
import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
sys.path.insert(0, str(HM))
sys.path.insert(0, str(HERE))
import collect  # noqa: E402
import harness_sim as hs  # noqa: E402
import server  # noqa: E402

heavy = pytest.mark.heavy
mf = hs.mf


def _put(p, text):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode('utf-8') if isinstance(text, str) else text)
    return p


def _git(repo, *a):
    r = subprocess.run(['git', '-c', 'user.name=t', '-c', 'user.email=t@t', '-c', 'commit.gpgsign=false',
                        '-c', 'core.autocrlf=false', *a], cwd=str(repo), capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


def _commit(repo, msg):
    _git(repo, 'add', '-A')
    _git(repo, 'commit', '-m', msg)
    return _git(repo, 'rev-parse', 'HEAD')


def _need_git():
    if not shutil.which('git'):
        pytest.skip('git binary not available')


@contextlib.contextmanager
def _serve(state):
    httpd = server.ThreadingHTTPServer(('127.0.0.1', 0), server.make_handler(state))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        yield f'http://127.0.0.1:{httpd.server_address[1]}'
    finally:
        httpd.shutdown()
        httpd.server_close()


def _get(base, path):
    """(status, body, content-type) of one GET; an HTTP error is returned, not raised."""
    try:
        with urllib.request.urlopen(base + path, timeout=15) as r:
            return r.status, r.read(), r.headers.get('Content-Type')
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers.get('Content-Type')


def _state(out):
    return server.State(server.parse_args(['--out', str(out)]))


def _src(tmp, **kw):
    td = tmp / 'task'
    files = [dict(rel=r, abs=td / r, versioned=v, owner=o) for r, v, o in
             (('plan.md', True, 'plan'), ('validation-status.json', False, 'smoke')) if (td / r).is_file()]
    src = dict(task_dir=td, task='task', files=files, repo=None, gitdir=None, head=None, base_sha=None, pin=None,
               tool_t=0.0, main_tx=None)
    src.update(kw)
    return src


def _stored(idx):
    """Every `stored` path an index references, read straight from its JSON."""
    out = {v['stored'] for e in idx['files'].values() for v in e['versions'] if v.get('stored')}
    g = idx['git']
    out |= {c['stored'] for c in g['commits'] if c.get('stored')}
    out |= {g[k]['stored'] for k in ('worktree', 'pin', 'build') if g.get(k) and g[k].get('stored')}
    return out


@heavy
def test_git_rows_real_repo(tmp_path):
    _need_git()
    repo = tmp_path / 'repo'
    repo.mkdir()
    _git(repo, 'init')
    _put(repo / 'a.txt', 'base\n')
    base = _commit(repo, 'base')
    shas = []
    for i in (1, 2):
        _put(repo / 'a.txt', f'v{i}\n')
        shas.append(_commit(repo, f'c{i}'))
    gd = repo / '.git'
    src = _src(tmp_path, repo=repo, gitdir=gd, head=shas[-1], base_sha=base)
    out, memo = tmp_path / 'out', {}
    idx = server.write_artifact_history(out, src, memo)
    g = idx['git']
    assert g['available'] is True
    assert [c['sha'] for c in g['commits']] == shas
    assert [c['subject'] for c in g['commits']] == ['c1', 'c2']
    for sha in shas:
        p = out / 'files' / 'commits' / f'{sha}.patch'
        assert p.is_file() and 'diff --git' in p.read_text(encoding='utf-8')
    bd = out / 'files' / 'build.diff'
    assert bd.is_file() and 'diff --git' in bd.read_text(encoding='utf-8') and g['build']['stored'] == 'build.diff'
    assert g['worktree'] is None
    _put(repo / 'a.txt', 'dirty\n')
    idx = server.write_artifact_history(out, dict(src, tool_t=5.0), memo)
    wt = idx['git']['worktree']
    assert wt and wt['stored'] == 'worktree.diff'
    assert '+dirty' in (out / 'files' / 'worktree.diff').read_text(encoding='utf-8')
    assert not (gd / 'index.lock').exists()
    on_disk = json.loads((out / 'files' / 'index.json').read_text(encoding='utf-8'))
    assert all((out / 'files' / s).is_file() for s in _stored(on_disk))


@heavy
def test_files_routes_404(tmp_path):
    td = tmp_path / 'task'
    _put(td / 'plan.md', 'plan v1\n')
    _put(td / 'validation-status.json', '{"a": 1}')
    out = tmp_path / 'out'
    state = _state(out)
    src = _src(tmp_path)
    state.last_src = src
    state.capture_artifacts(src, False)
    _put(out / 'snapshot.json', '{"secret": true}')
    _put(tmp_path / 'outside.txt', 'outside')
    idx = json.loads((out / 'files' / 'index.json').read_text(encoding='utf-8'))
    stored = idx['files']['plan.md']['versions'][-1]['stored']
    with _serve(state) as base:
        st, body, _ct = _get(base, '/files/' + stored)
        assert st == 200 and body == (td / 'plan.md').read_bytes()
        st, body, _ct = _get(base, '/files/current/plan.md')
        assert st == 200 and body == b'plan v1\n'
        assert _get(base, '/files/index.json')[0] == 200
        for bad in ('/files/../snapshot.json', '/files/%2e%2e%2fsnapshot.json', '/files/task/other.md/latest',
                    '/files//etc/passwd', '/files/current/other.md', '/files/current/../outside.txt',
                    '/files/current/%2e%2e%2foutside.txt', '/files/' + stored + '/../../../snapshot.json',
                    '/vendor/../server.py', '/vendor/%2e%2e%2fserver.py', '/vendor/..', '/vendor/nope.js'):
            assert _get(base, bad)[0] == 404, bad
    state2 = _state(out)  # restarted monitor: nothing published yet, the on-disk index answers
    with _serve(state2) as base:
        assert _get(base, '/files/' + stored)[0] == 200
        assert _get(base, '/files/current/plan.md')[0] == 404


@heavy
def test_vendor_route(tmp_path, monkeypatch):
    vd = tmp_path / 'vendor'
    names = {'diff.min.js': ('application/javascript', 'var d=1;'), 'd2h.min.css': ('text/css', '.a{b:c}'),
             'LICENSE.jsdiff': ('text/plain; charset=utf-8', 'BSD')}
    for n, (_ct, txt) in names.items():
        _put(vd / n, txt)
    monkeypatch.setattr(server, 'VENDOR', vd)
    with _serve(_state(tmp_path / 'out')) as base:
        for n, (ct, txt) in names.items():
            st, body, got = _get(base, '/vendor/' + n)
            assert (st, body, got) == (200, txt.encode('utf-8'), ct), n
        assert _get(base, '/vendor/missing.js')[0] == 404


@heavy
def test_graph_history_route_kept(tmp_path):
    out = tmp_path / 'out'
    _put(tmp_path / 'task' / 'plan.md', 'p\n')
    _put(out / 'graph-history' / 'p1.json', '{"problem_id": "p1"}')
    state = _state(out)
    state.capture_artifacts(_src(tmp_path), False)
    with _serve(state) as base:
        st, body, _ct = _get(base, '/graph-history/p1.json')
        assert st == 200 and json.loads(body)['problem_id'] == 'p1'
        assert _get(base, '/graph-history/nope.json')[0] == 404


def test_notify_tick_captures(tmp_path, monkeypatch):
    td = tmp_path / 'task'
    plan = _put(td / 'plan.md', 'plan v1\n')
    tx = _put(tmp_path / 'main.jsonl', '{"type":"user"}\n')
    out = tmp_path / 'out'
    state = _state(out)
    src = _src(tmp_path, main_tx=tx)
    state.last_src = src
    state.capture_artifacts(src, False)
    state.tx_off = tx.stat().st_size
    git_calls, reads, real_open = [], [], builtins.open
    monkeypatch.setattr(server, '_git', lambda *a, **k: git_calls.append(a))

    def spy_open(f, mode='r', *a, **k):
        if str(f) == str(tx):
            reads.append(mode)
        return real_open(f, mode, *a, **k)
    monkeypatch.setattr(server, 'open', spy_open, raising=False)
    assert server.notify_tick(state) is False and reads == []  # no append, no read
    _put(plan, 'plan v2 is longer\n')
    with real_open(tx, 'ab') as f:
        f.write(b'{"type":"user","text":"<task-notification> agentId abc"}\n')
    assert server.notify_tick(state) is True and len(reads) == 1
    assert git_calls == []  # files-only capture
    idx = json.loads((out / 'files' / 'index.json').read_text(encoding='utf-8'))
    assert [v['rev'] for v in idx['files']['plan.md']['versions']] == [1, 2]
    assert 'task/plan.md/r2' in state.files_allow()[0]
    with real_open(tx, 'ab') as f:
        f.write(b'{"type":"user","text":"nothing to see"}\n')
    assert server.notify_tick(state) is False and len(reads) == 2
    assert state.tx_off == tx.stat().st_size and git_calls == []


def test_notify_tick_captures_new_file(tmp_path, monkeypatch):
    """RT-19: a catalogued file created after the last collect is captured by the tick (task dir relisted, no git)."""
    td = tmp_path / 'task'
    _put(td / 'plan.md', 'plan v1\n')
    tx = _put(tmp_path / 'main.jsonl', '{"type":"user"}\n')
    out = tmp_path / 'out'
    state = _state(out)
    src = _src(tmp_path, main_tx=tx)
    state.last_src = src
    state.capture_artifacts(src, False)
    state.tx_off = tx.stat().st_size
    git_calls = []
    monkeypatch.setattr(server, '_git', lambda *a, **k: git_calls.append(a))
    _put(td / 'wp' / 'WP9.md', 'brief\n')
    with builtins.open(tx, 'ab') as f:
        f.write(b'{"type":"user","text":"<task-notification> agentId abc"}\n')
    assert server.notify_tick(state) is True
    idx = json.loads((out / 'files' / 'index.json').read_text(encoding='utf-8'))
    assert [v['rev'] for v in idx['files']['wp/WP9.md']['versions']] == [1]
    assert 'wp/WP9.md' in state.files_allow()[1] and git_calls == []


def _sim_git(sim):
    """git init in the Sim's laiath checkout; base commit, resolve_state.json base_sha = that commit. Returns base sha."""
    repo = sim.root / 'laiath'
    _git(repo, 'init')
    _put(repo / 'dirty.txt', 'clean\n')
    _put(sim.td / 'plan.md', 'plan v1\n')
    base = _commit(repo, 'base')
    mf._wjson(sim.art / 'resolve_state.json', dict(resolve_start=sim.start, before_sessions=[], base_sha=base))
    return base


@heavy
def test_store_snapshot_routes_join(tmp_path):
    """RT-2: every href the snapshot carries is `files/<stored>`, stored in index.json, on disk and served byte-equal."""
    _need_git()
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    sim.flush()
    base = _sim_git(sim)
    repo = sim.root / 'laiath'
    out = sim.root / 'out'
    args = server.parse_args(['--once', '--out', str(out), *sim.args()])
    memo = {}
    server.write_artifact_history(out, collect.artifact_sources(collect.load_ctx(args)), memo)
    _put(sim.td / 'plan.md', 'plan v2 is longer\n')
    _put(repo / 'second.txt', 'second\n')
    head = _commit(repo, 'second')
    _put(repo / 'dirty.txt', 'dirty now\n')
    src = collect.artifact_sources(collect.load_ctx(args))
    assert src['head'] == head and src['base_sha'] == base
    server.write_artifact_history(out, src, memo)
    idx = json.loads((out / 'files' / 'index.json').read_text(encoding='utf-8'))
    stored = _stored(idx)
    art = collect.build_snapshot(collect.load_ctx(args))['artifacts']
    plan = next(f for f in art['files'] if f['path'] == 'plan.md')
    hrefs = [v['href'] for v in plan['versions']]
    assert len(hrefs) == 2 and all(hrefs)
    assert len(art['commits']) == 1 and art['worktree'] and art['build_diff']
    hrefs += [c['href_patch'] for c in art['commits']] + [art['worktree']['href'], art['build_diff']['href']]
    for f in art['files']:
        hrefs += [v['href'] for v in f['versions'] if v['href']]
    state = _state(out)
    with _serve(state) as srv:
        for h in hrefs:
            assert h and h.startswith('files/') and h[len('files/'):] in stored, h
            assert (out / h).is_file(), h
            st, body, _ct = _get(srv, '/' + h)
            assert st == 200 and body == (out / h).read_bytes(), h


@heavy
def test_idle_collect_once_no_git(tmp_path, monkeypatch):
    """RT-16 / D31: a second collect_once with nothing changed spawns no process and hashes nothing."""
    _need_git()
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    sim.flush()
    _sim_git(sim)
    repo = sim.root / 'laiath'
    _put(repo / 'second.txt', 'second\n')
    _commit(repo, 'second')
    assert not (sim.td / 'validation-pending.jsonl').exists()
    state = server.State(server.parse_args(['--once', '--out', str(sim.root / 'out'), *sim.args()]))
    argvs, shas = [], []
    orig = subprocess.Popen.__init__

    def popen_spy(self, *a, **k):
        argvs.append(a[0] if a else k.get('args'))
        return orig(self, *a, **k)

    class _Hash:
        def __getattr__(self, name):
            return getattr(hashlib, name)

        def sha256(self, *a, **k):
            shas.append(1)
            return hashlib.sha256(*a, **k)

    monkeypatch.setattr(subprocess.Popen, '__init__', popen_spy)
    monkeypatch.setattr(server, 'hashlib', _Hash())
    state.collect_once()
    assert any('format-patch' in ' '.join(map(str, a)) for a in argvs if a) and shas  # the spies do see a first capture
    argvs.clear()
    shas.clear()
    state.collect_once()
    assert argvs == [] and shas == []


def test_num_not_shadowed_by_dur_num():
    assert collect._num('1.5') == 1.5
    assert collect._num(None) == 0.0
    assert collect._num('x', 7) == 7
    assert collect._dur_num('3') is None
    assert collect._dur_num(2.5) == 2.5
    assert collect._dur_num(True) is None
