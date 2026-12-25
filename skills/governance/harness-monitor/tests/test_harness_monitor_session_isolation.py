# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Conversation isolation of the monitor: transcript, task pointer, state dir, port pick and lock. No server starts."""
import os
import sys
import threading
import time
from argparse import Namespace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
sys.path.insert(0, str(HERE.parent))
import collect  # noqa: E402
import launch  # noqa: E402
import local_monitor as lm  # noqa: E402

OLD = 'aaaaaaaa-0000-0000-0000-000000000001'
NEW = 'bbbbbbbb-0000-0000-0000-000000000002'


def _transcript(d, sid, mtime):
    f = Path(d) / f'{sid}.jsonl'
    f.write_text('{"type":"user","timestamp":"2026-01-01T00:00:00Z","message":{"content":"hi"}}\n', encoding='utf-8')
    os.utime(f, (mtime, mtime))
    return f


def _two_sessions(tmp_path):
    pdir = tmp_path / 'projects'
    pdir.mkdir()
    now = time.time()
    _transcript(pdir, OLD, now - 600)
    _transcript(pdir, NEW, now)
    return pdir


def test_session_chain_starts_from_the_given_sid_not_the_newest_file(tmp_path):
    pdir = _two_sessions(tmp_path)
    assert [f.stem for f in collect.session_chain(pdir)] == [NEW]
    assert [f.stem for f in collect.session_chain(pdir, sid=OLD)] == [OLD]


def test_session_chain_unknown_sid_is_empty_with_a_warning(tmp_path):
    pdir = _two_sessions(tmp_path)
    warnings = []
    assert collect.session_chain(pdir, warnings, sid='cccccccc-0000-0000-0000-000000000003') == []
    assert warnings and 'no transcript' in warnings[0]


def test_live_layout_binds_the_older_session(tmp_path):
    pdir = _two_sessions(tmp_path)
    args = Namespace(projects_dir=str(pdir), session_id=OLD, home=None, laiath=None, artifacts=None, task_dir=None)
    lay, _ = collect._live_layout(args, {}, [])
    assert Path(lay['main_jsonl']).stem == OLD
    args.session_id = 'cccccccc-0000-0000-0000-000000000003'
    lay, _ = collect._live_layout(args, {}, [])
    assert lay['main_jsonl'] is None


def test_task_pointer_of_another_session_is_not_shown(tmp_path):
    laiath = tmp_path / 'repo'
    (laiath / '.laiath' / '.sessions').mkdir(parents=True)
    (laiath / '.laiath' / 'tasks' / 'mine').mkdir(parents=True)
    (laiath / '.laiath' / 'tasks' / 'theirs').mkdir(parents=True)
    (laiath / '.laiath' / '.sessions' / f'{NEW}.task').write_text('.laiath/tasks/theirs', encoding='utf-8')
    (laiath / '.laiath' / '.current-task').write_text('.laiath/tasks/theirs', encoding='utf-8')
    assert collect._session_task(laiath, {}, [OLD]) is None  # no legacy / newest-session fallback
    (laiath / '.laiath' / '.sessions' / f'{OLD}.task').write_text('.laiath/tasks/mine', encoding='utf-8')
    assert collect._session_task(laiath, {}, ['zz-compacted-head', OLD]).name == 'mine'


def test_local_sid_prefers_the_given_session_id():
    lay = {'main_jsonl': Path(f'{NEW}.jsonl')}
    assert collect._local_sid(lay, Namespace(session_id=OLD)) == OLD
    assert collect._local_sid(lay, Namespace(session_id=None)) == NEW


def _ns(repo, home, sid):
    return Namespace(repo=str(repo), home=str(home), state_dir=None, task=None, port=0, host='127.0.0.1',
                     session_id=sid)


def test_build_argv_state_dir_is_per_session(tmp_path):
    repo = tmp_path / 'repo'
    repo.mkdir()
    pdir = tmp_path / 'home' / '.claude' / 'projects' / lm.project_slug(repo)
    pdir.mkdir(parents=True)

    def out(sid):
        argv = lm.build_argv(_ns(repo, tmp_path / 'home', sid))
        return argv[argv.index('--out') + 1], argv

    a, argv_a = out(OLD)
    b, _ = out(NEW)
    none, argv_none = out(None)
    assert a != b and Path(a).name == OLD and Path(b).name == NEW
    assert Path(none).name == lm.project_slug(repo) and '--session-id' not in argv_none
    assert argv_a[argv_a.index('--session-id') + 1] == OLD


def test_session_repo_prefers_the_project_dir_holding_the_sid(tmp_path, monkeypatch):
    main, wt = tmp_path / 'main', tmp_path / 'wt'
    main.mkdir()
    wt.mkdir()
    proj = tmp_path / 'home' / '.claude' / 'projects'
    dm, dw = proj / lm.project_slug(main), proj / lm.project_slug(wt)
    dm.mkdir(parents=True)
    dw.mkdir(parents=True)
    now = time.time()
    _transcript(dm, OLD, now - 600)
    _transcript(dw, NEW, now)  # newest transcript lives in the worktree dir
    monkeypatch.setattr(lm, 'main_checkout', lambda r: main)
    assert lm.session_repo(tmp_path / 'home', wt)[1] == dw
    assert lm.session_repo(tmp_path / 'home', wt, OLD)[1] == dm


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setattr(launch, 'registry_dir', lambda: tmp_path / 'reg')
    for k in launch.SESSION_ENV:
        monkeypatch.delenv(k, raising=False)
    return tmp_path / 'reg'


def test_registry_name_uses_the_sanitised_sid(registry, monkeypatch):
    monkeypatch.setenv('LAIATH_SESSION_ID', 'a/b c')
    assert launch.registry_path().name == 'a_b_c.json'
    assert launch.registry_path().name == f'{collect._safe_sid("a/b c")}.json'


def test_port_lock_serialises_and_releases(registry):
    order = []

    def second():
        with launch.port_lock():
            order.append('second')

    with launch.port_lock():
        t = threading.Thread(target=second)
        t.start()
        time.sleep(0.4)
        order.append('first')
    t.join(5)
    assert order == ['first', 'second'] and not (registry / 'port.lock').exists()


def test_port_lock_takes_over_a_stale_lock(registry):
    registry.mkdir(parents=True)
    lock = registry / 'port.lock'
    lock.write_text('x')
    old = time.time() - launch.LOCK_STALE_S - 5
    os.utime(lock, (old, old))
    with launch.port_lock(timeout=2):
        assert lock.exists()
    assert not lock.exists()


class _Proc:
    def __init__(self, rc):
        self.returncode = rc
        self.pid = 1

    def poll(self):
        return self.returncode

    def terminate(self):
        self.returncode = -15


def _spawn_ns(port=None):
    return Namespace(repo='.', port=port, task=None, state_dir=None, open=False, no_wait=False, tls_cert=None, tls_key=None)


def test_spawn_retries_next_port_when_the_bind_lost_the_race(registry, tmp_path, monkeypatch):
    picked = []
    monkeypatch.setattr(launch, 'port_free', lambda p, host='127.0.0.1': True)
    monkeypatch.setattr(launch.subprocess, 'Popen', lambda cmd, **kw: (picked.append(cmd[cmd.index('--port') + 1]),
                                                                     _Proc(1 if len(picked) == 1 else None))[1])
    monkeypatch.setattr(launch, 'wait_bound_port',
                        lambda log, timeout, proc, offset: None if proc.returncode else int(picked[-1]))
    proc, port, _ = launch.spawn_monitor(Path('mon.py'), _spawn_ns(), '127.0.0.1', False, tmp_path, 'sid-1')
    assert picked == [str(launch.DEFAULT_PORT), str(launch.DEFAULT_PORT + 1)] and port == launch.DEFAULT_PORT + 1


def test_spawn_with_explicit_port_does_not_retry(registry, tmp_path, monkeypatch):
    monkeypatch.setattr(launch, 'port_free', lambda p, host='127.0.0.1': True)
    monkeypatch.setattr(launch.subprocess, 'Popen', lambda cmd, **kw: _Proc(1))
    monkeypatch.setattr(launch, 'wait_bound_port', lambda *a, **k: None)
    with pytest.raises(SystemExit):
        launch.spawn_monitor(Path('mon.py'), _spawn_ns(port=19000), '127.0.0.1', False, tmp_path, None)


def test_spawn_passes_the_session_id(registry, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(launch, 'port_free', lambda p, host='127.0.0.1': True)
    monkeypatch.setattr(launch.subprocess, 'Popen', lambda cmd, **kw: (seen.append(cmd), _Proc(None))[1])
    monkeypatch.setattr(launch, 'wait_bound_port', lambda *a, **k: launch.DEFAULT_PORT)
    launch.spawn_monitor(Path('mon.py'), _spawn_ns(), '127.0.0.1', False, tmp_path, 'sid-1')
    assert seen[0][seen[0].index('--session-id') + 1] == 'sid-1'


def test_task_cmds_hint_does_not_raise(capsys):
    scripts = HERE.parents[3] / '.laiath' / 'scripts'
    sys.path.insert(0, str(scripts))
    import task_cmds
    task_cmds._worktree_hint('12-23-demo', {'meta': {}})
    assert 'NEXT: worktree_create.py demo' in capsys.readouterr().out
