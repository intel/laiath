# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP3: server refresh interval, collect_ms scope, BELOW_NORMAL priority, single collect thread."""
import json
import re
import sys
import time
from pathlib import Path

import pytest

HM = Path(__file__).resolve().parent.parent / 'scripts'
sys.path.insert(0, str(HM))
import collect  # noqa: E402
import local_monitor  # noqa: E402
import server  # noqa: E402

BELOW_NORMAL, NORMAL = 0x4000, 0x20


def test_next_interval_cap():
    for args, want in [((5, 0.3), 60), ((5, 12), 120), ((5, 100), 150), ((60, 1), 60), ((600, 1), 600),
                       ((3600, 1), 3600)]:
        assert server.next_interval(*args) == want, args


def _fast(monkeypatch):
    monkeypatch.setattr(collect, 'load_ctx', lambda a: None)
    monkeypatch.setattr(collect, 'build_snapshot', lambda c: {'generated_at': 1.0, 'collect_ms': 0})


def test_local_monitor_refresh_60(tmp_path, monkeypatch):
    ns = local_monitor.argparse.Namespace(home=str(tmp_path), repo=str(tmp_path), task=None, port=0,
                                          state_dir=str(tmp_path / 'st'))
    monkeypatch.setattr(local_monitor, 'session_repo', lambda h, r, sid=None: (Path(r), Path(h)))
    args = server.parse_args(local_monitor.build_argv(ns))
    assert server.next_interval(args.interval, 0.3) == 60
    _fast(monkeypatch)
    snap = server.State(args).collect_once()
    assert snap['refresh_s'] == 60


def test_collect_ms_covers_load_ctx(tmp_path, monkeypatch):
    def slow(a):
        time.sleep(0.2)

    monkeypatch.setattr(collect, 'load_ctx', slow)
    monkeypatch.setattr(collect, 'build_snapshot', lambda c: {'generated_at': 1.0, 'collect_ms': 0})
    snap = server.State(server.parse_args(['--out', str(tmp_path)])).collect_once()
    assert snap['collect_ms'] >= 200
    assert json.loads((tmp_path / 'snapshot.json').read_text(encoding='utf-8'))['collect_ms'] >= 200


@pytest.mark.skipif(sys.platform != 'win32', reason='BELOW_NORMAL is Windows only')
def test_priority_at_first_collect(tmp_path, monkeypatch):
    import ctypes
    from ctypes import wintypes
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = wintypes.HANDLE
    k.GetPriorityClass.argtypes = [wintypes.HANDLE]
    k.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    seen = []

    def rec(a):
        seen.append(k.GetPriorityClass(k.GetCurrentProcess()))

    monkeypatch.setattr(collect, 'load_ctx', rec)
    monkeypatch.setattr(collect, 'build_snapshot', lambda c: {'generated_at': 1.0})
    monkeypatch.setattr(local_monitor, 'main_checkout', lambda r: None)
    monkeypatch.setattr(local_monitor, 'session_repo', lambda h, r, sid=None: (Path(r), Path(h)))
    monkeypatch.setattr(local_monitor.render_static, 'main', lambda a: 0)
    try:
        k.SetPriorityClass(k.GetCurrentProcess(), NORMAL)
        assert server.main(['--once', '--out', str(tmp_path / 'a')]) == 0
        k.SetPriorityClass(k.GetCurrentProcess(), NORMAL)
        assert local_monitor.main(['--repo', str(tmp_path), '--home', str(tmp_path), '--once',
                                   '--out', str(tmp_path / 'b'), '--state-dir', str(tmp_path / 'st')]) == 0
    finally:
        k.SetPriorityClass(k.GetCurrentProcess(), NORMAL)
    assert seen == [BELOW_NORMAL, BELOW_NORMAL]


def test_single_collect_thread():
    pat = re.compile(r'concurrent\.futures|ThreadPool|ProcessPool|multiprocessing|Executor')
    for f in ('server.py', 'collect.py'):
        assert not pat.search((HM / f).read_text(encoding='utf-8')), f


def test_final_collect_not_concurrent(tmp_path, monkeypatch):
    """RT-07: when the collect thread outlives the join, the final collect is skipped, never run beside it."""
    import threading
    ev, entered, lock = threading.Event(), threading.Event(), threading.Lock()
    cnt = {'cur': 0, 'max': 0}

    def blocking(self):
        with lock:
            cnt['cur'] += 1
            cnt['max'] = max(cnt['max'], cnt['cur'])
        entered.set()
        try:
            ev.wait(30)
        finally:
            with lock:
                cnt['cur'] -= 1

    class _FakeHTTPD:
        """Binds nothing (smoke tier forbids a server bind)."""
        daemon_threads = False

        def __init__(self, addr, handler):
            self.server_address = ('127.0.0.1', 0)
            self._ev = threading.Event()

        def serve_forever(self):
            self._ev.wait(30)

        def shutdown(self):
            self._ev.set()

    monkeypatch.setattr(server, 'ThreadingHTTPServer', _FakeHTTPD)
    monkeypatch.setattr(server.State, 'collect_once', blocking)
    monkeypatch.setattr(server, 'FINAL_JOIN_S', 0.3)
    monkeypatch.setattr(server, 'lower_priority', lambda: None)
    result = []
    t = threading.Thread(target=lambda: result.append(server.main(['--out', str(tmp_path), '--port', '0',
                                                                    '--host', '127.0.0.1'])), daemon=True)
    t.start()
    try:
        assert entered.wait(15)
        server.STOP.set()
        t.join(15)
        assert not t.is_alive() and result == [0]
        assert cnt['max'] == 1
        assert 'final collect skipped: collect thread still running' in (tmp_path / 'server.log').read_text(encoding='utf-8')
    finally:
        ev.set()
        server.STOP.set()
        t.join(10)
