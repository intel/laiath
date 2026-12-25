# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""L17: local-run launcher (interactive session on a dev box)."""
import hashlib
import importlib.util
import json
import os
import re
import shutil
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
sys.path.insert(0, str(HM))
import collect  # noqa: E402
import local_monitor as lm  # noqa: E402
import server  # noqa: E402

spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)


def _setup(tmp_path):
    root = tmp_path / 'fx'
    mf.build(root, 'debugging', time.time())
    home, repo = root / 'home', root / 'laiath'
    pdir = home / '.claude' / 'projects' / lm.project_slug(repo)
    shutil.copytree(home / '.claude' / 'projects' / mf.PROJ, pdir)
    td = repo / '.laiath' / 'tasks' / mf.TASK
    shutil.copy(home / '.claude' / 'harness_resolve' / 'subtasks_123.json', td / 'subtasks.json')
    return home, repo, pdir, td


class NS:
    def __init__(self, home, laiath, projects_dir, task_dir=None):
        self.projects_dir = projects_dir
        self.task_dir = task_dir
        self.home = home
        self.laiath = laiath
        self.path_map = None
        self.now = None
        self.dump = None
        self.artifacts = None


def _snap(home, repo, pdir, task_dir=None):
    ns = NS(str(home), str(repo), str(pdir), str(task_dir) if task_dir else None)
    return collect.build_snapshot(collect.load_ctx(ns))


def test_project_slug(tmp_path):
    assert re.sub(r'[^A-Za-z0-9]', '-', 'C:\\work\\repo') == 'C--work-repo'
    assert re.sub(r'[^A-Za-z0-9]', '-', '/home/u/x') == '-home-u-x'
    home = tmp_path / 'h'
    repo = tmp_path / 'r'
    repo.mkdir()
    slug = lm.project_slug(repo)
    (home / '.claude' / 'projects' / slug).mkdir(parents=True)
    assert lm.find_projects_dir(home, repo).name == slug
    # case-insensitive fallback
    home2 = tmp_path / 'h2'
    alt = slug.swapcase()
    (home2 / '.claude' / 'projects' / alt).mkdir(parents=True)
    assert lm.find_projects_dir(home2, repo).name.lower() == alt.lower()
    # missing -> exit 2
    home3 = tmp_path / 'h3'
    (home3 / '.claude' / 'projects' / 'other').mkdir(parents=True)
    with pytest.raises(SystemExit) as e:
        lm.find_projects_dir(home3, repo)
    assert e.value.code == 2


def test_local_layout_matrix(tmp_path):
    home, repo, pdir, td = _setup(tmp_path)
    base = _snap(home, repo, pdir)
    assert base['mode'] == 'local' and base['header']['task'] == mf.TASK
    assert len(base['subtasks']['rows']) == 13
    # newer jsonl in another project is ignored
    other = home / '.claude' / 'projects' / '-other'
    other.mkdir()
    zz = other / 'zzz.jsonl'
    zz.write_text('{"type":"user","timestamp":"2099-01-01T00:00:00.000Z","message":{"content":"x"}}\n')
    os.utime(zz, (time.time() + 100, time.time() + 100))
    # newer headless ledger is ignored
    hr = home / '.claude' / 'harness_resolve'
    nl = hr / 'subtasks_999.json'
    nl.write_text(json.dumps(dict(schema='laiath.subtasks/v1', next_id=2, items={})))
    os.utime(nl, (time.time() + 100, time.time() + 100))
    snap = _snap(home, repo, pdir)
    assert snap['header']['cost_usd'] == base['header']['cost_usd']
    assert len(snap['subtasks']['rows']) == 13 and snap['subtasks']['present']
    # backslash .current-task
    (repo / '.laiath' / '.current-task').write_text('.laiath\\tasks\\' + mf.TASK, encoding='utf-8')
    assert _snap(home, repo, pdir)['header']['task'] == mf.TASK
    # --task overrides
    td2 = tmp_path / 'other-task'
    td2.mkdir()
    snap = _snap(home, repo, pdir, td2)
    assert snap['header']['task'] == 'other-task' and snap['mode'] == 'local'


def test_local_cost_session_scoped(tmp_path):
    home, repo, pdir, td = _setup(tmp_path)
    base = _snap(home, repo, pdir)['header']
    assert base['cost_usd'] > 0
    ev = home / '.claude' / 'telemetry_local' / 'events.ndjson'
    orig = ev.read_text(encoding='utf-8')
    foreign = json.dumps(dict(event='api_request', attributes={
        'event.timestamp': '2026-01-01T00:00:00.000Z', 'prompt.id': 'foreign', 'cost_usd': 9.0,
        'input_tokens': 1, 'output_tokens': 1, 'cache_read_tokens': 0, 'cache_creation_tokens': 0,
        'model': 'm', 'duration_ms': 1, 'query_source': 'agent:custom'})) + '\n'
    ev.write_text(orig + foreign, encoding='utf-8')
    h = _snap(home, repo, pdir)['header']
    assert h['cost_usd'] == base['cost_usd'] and h['cost_usd_incl_aux'] == base['cost_usd_incl_aux']
    ev.write_text(''.join(ln for ln in orig.splitlines(True) if 'api_response_body' not in ln), encoding='utf-8')
    snap = _snap(home, repo, pdir)
    assert any('time-window fallback' in w for w in snap['warnings'])


def _tree_sha(root):
    h = {}
    for p in sorted(Path(root).rglob('*')):
        if p.is_file():
            h[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()
    return h


def test_local_once_html(tmp_path):
    home, repo, pdir, td = _setup(tmp_path)
    before = _tree_sha(tmp_path / 'fx')
    out = tmp_path / 'x.html'
    rc = lm.main(['--repo', str(repo), '--home', str(home), '--once', '--out', str(out),
                  '--state-dir', str(tmp_path / 'st')])
    assert rc == 0
    m = re.search(r'<script id="snapshot" type="application/json">(.*?)</script>', out.read_text(encoding='utf-8'),
                  re.S)
    snap = json.loads(m.group(1).replace('<\\/', '</'))
    assert snap['mode'] == 'local' and snap['header']['task'] == mf.TASK and snap['subtasks']['present']
    assert _tree_sha(tmp_path / 'fx') == before


def test_local_serve_ready(tmp_path):
    home, repo, pdir, td = _setup(tmp_path)
    urls = []
    ready = threading.Event()

    def cb(url):
        urls.append(url)
        ready.set()

    ns = type('N', (), dict(home=str(home), repo=str(repo), task=None, port=0, state_dir=str(tmp_path / 'st')))()
    argv = lm.build_argv(ns)
    t = threading.Thread(target=server.main, args=(argv,), kwargs=dict(on_ready=cb), daemon=True)
    t.start()
    try:
        assert ready.wait(30)
        assert urls[0].startswith('http://127.0.0.1:')
        with urllib.request.urlopen(urls[0] + 'api/health') as r:
            assert json.load(r)['ok'] is True
        deadline = time.time() + 30
        st = {}
        while time.time() < deadline:
            with urllib.request.urlopen(urls[0] + 'api/state') as r:
                st = json.load(r)
            if st['mode'] == 'local':
                break
            time.sleep(0.2)
        assert st['mode'] == 'local'
    finally:
        server.STOP.set()
        t.join(timeout=60)


def _worktree(tmp_path):
    main, wt = tmp_path / 'main', tmp_path / 'wt'
    w = main / '.git' / 'worktrees' / 'w'
    w.mkdir(parents=True)
    (main / '.git' / 'HEAD').write_text('ref: refs/heads/main\n')
    (w / 'HEAD').write_text('ref: refs/heads/w\n')
    (w / 'commondir').write_text('../..\n')
    (w / 'gitdir').write_text(str(wt / '.git') + '\n')
    wt.mkdir()
    (wt / '.git').write_text(f'gitdir: {w}\n')
    return main.resolve(), wt.resolve()


def _proj(home, repo, mtime=None):
    d = home / '.claude' / 'projects' / lm.project_slug(repo)
    d.mkdir(parents=True)
    if mtime is not None:
        f = d / 's.jsonl'
        f.write_text('{}\n')
        os.utime(f, (mtime, mtime))
    return d


def test_main_checkout(tmp_path):
    main, wt = _worktree(tmp_path)
    assert lm.main_checkout(wt) == main
    assert lm.main_checkout(main) is None
    plain = tmp_path / 'plain'
    (plain / '.git').mkdir(parents=True)
    assert lm.main_checkout(plain) is None
    assert lm.main_checkout(tmp_path / 'nogit') is None


def test_session_repo_matrix(tmp_path, capsys):
    main, wt = _worktree(tmp_path)
    t = time.time()
    h1 = tmp_path / 'h1'
    d = _proj(h1, main)
    assert lm.session_repo(h1, wt) == (main, d)
    ns = type('N', (), dict(home=str(h1), repo=str(wt), task='rel/task', port=0, state_dir=None))()
    argv = lm.build_argv(ns)
    assert argv[argv.index('--laiath') + 1] == str(main)
    assert argv[argv.index('--interval') + 1] == '5'
    assert str(main / 'rel' / 'task') in argv
    assert f'session repo: {main} (project dir {d.name})' in capsys.readouterr().err
    h2 = tmp_path / 'h2'
    d = _proj(h2, wt)
    assert lm.session_repo(h2, wt) == (wt, d)
    h3 = tmp_path / 'h3'
    dm, dw = _proj(h3, main, t), _proj(h3, wt, t - 100)
    assert lm.session_repo(h3, wt) == (main, dm)
    h4 = tmp_path / 'h4'
    dm, dw = _proj(h4, main, t - 100), _proj(h4, wt, t)
    assert lm.session_repo(h4, wt) == (wt, dw)
    h5 = tmp_path / 'h5'
    (h5 / '.claude' / 'projects' / 'other').mkdir(parents=True)
    with pytest.raises(SystemExit) as e:
        lm.session_repo(h5, wt)
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert lm.project_slug(main) in err and lm.project_slug(wt) in err


def test_session_repo_plain_clone(tmp_path):
    repo = tmp_path / 'plain'
    (repo / '.git').mkdir(parents=True)
    home = tmp_path / 'h'
    d = _proj(home, repo)
    assert lm.session_repo(home, repo) == (repo.resolve(), d)


def test_session_repo_real_worktree():
    here = Path(__file__).resolve().parents[4]
    main = lm.main_checkout(here)
    if main is None:
        pytest.skip('not a linked worktree')
    pm = lm._project_dir(Path.home(), main)
    pw = lm._project_dir(Path.home(), here)
    if pm is None or lm._newest_jsonl(pm) < (lm._newest_jsonl(pw) if pw else -1):
        pytest.skip('main checkout project dir does not hold the newest transcript')
    assert lm.session_repo(Path.home(), here)[0] == main


def _collector_home(tmp_path, data_line):
    home = tmp_path / 'h'
    (home / '.claude' / 'scripts').mkdir(parents=True)
    if data_line is not None:
        (home / '.claude' / 'scripts' / 'local_otel_collector.py').write_text(data_line + '\n', encoding='utf-8')
    return home


def test_local_events_follows_collector_data_dir(tmp_path):
    alt = tmp_path / 'alt'
    alt.mkdir()
    (alt / 'events.ndjson').write_text('{}\n', encoding='utf-8')
    home = _collector_home(tmp_path, f'DATA_DIR = Path("{alt.as_posix()}")')
    assert collect._local_events(home) == alt / 'events.ndjson'


def test_local_events_newest_of_home_and_collector_dir_wins(tmp_path):
    alt = tmp_path / 'alt'
    alt.mkdir()
    home = _collector_home(tmp_path, f'DATA_DIR = Path("{alt.as_posix()}")')
    tl = home / '.claude' / 'telemetry_local'
    tl.mkdir()
    old, new = tl / 'events.ndjson', alt / 'events.ndjson'
    old.write_text('{}\n', encoding='utf-8')
    new.write_text('{}\n', encoding='utf-8')
    os.utime(old, (1000, 1000))
    os.utime(new, (2000, 2000))
    assert collect._local_events(home) == new
    os.utime(old, (3000, 3000))
    assert collect._local_events(home) == old


def test_local_events_without_collector_script_uses_home_default(tmp_path):
    home = _collector_home(tmp_path, None)
    assert collect._local_events(home) is None
    tl = home / '.claude' / 'telemetry_local'
    tl.mkdir()
    (tl / 'events.ndjson').write_text('{}\n', encoding='utf-8')
    assert collect._local_events(home) == tl / 'events.ndjson'
    (home / '.claude' / 'scripts' / 'local_otel_collector.py').write_text('X = 1\n', encoding='utf-8')
    assert collect._local_events(home) == tl / 'events.ndjson'


def test_local_monitor_forwards_host_argument(tmp_path, monkeypatch):
    home, repo, _pdir, _td = _setup(tmp_path)
    captured = {}
    monkeypatch.setattr(lm, 'start_machine_watch', lambda *a, **kw: None)

    def fake_server_main(sargv, on_ready=None):
        captured['sargv'] = list(sargv)
        return 0

    monkeypatch.setattr(lm.server, 'main', fake_server_main)
    assert lm.main(['--repo', str(repo), '--home', str(home), '--host', '::1', '--port', '0']) == 0
    sargv = captured['sargv']
    assert sargv[sargv.index('--host') + 1] == '::1'
