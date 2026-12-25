# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V17 / DA-14: the `/capture/<root>/<rel path>` route (plan.md section K9, WP13b).

Real `ThreadingHTTPServer` on port 0 (one serve thread, shut down in `finally`); no process is spawned."""
import contextlib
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
import server  # noqa: E402

heavy = pytest.mark.heavy


def _put(p, text):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode('utf-8'))
    return p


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
    """(status, body) of one GET; an HTTP error is returned, not raised."""
    try:
        with urllib.request.urlopen(base + path, timeout=15) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _state(out):
    return server.State(server.parse_args(['--out', str(out)]))


def _src(td):
    files = [dict(rel='plan.md', abs=td / 'plan.md', versioned=True, owner='plan')]
    return dict(task_dir=td, task='task', files=files, repo=None, gitdir=None, head=None, base_sha=None, pin=None,
                tool_t=0.0, main_tx=None)


@heavy
def test_capture_route_serves_only_task_capture_dirs(tmp_path):
    td = tmp_path / 'task'
    _put(td / 'plan.md', 'plan\n')
    _put(td / 'runs' / 'V07-1-capture' / 'summary.json', '{"a": 1}')
    _put(td / 'runs' / 'V07-1-capture' / 'evidence-1' / 'summary.json', '{"b": 2}')
    _put(td / 'runs' / 'V07-1-capture' / 'evidence-1' / 'deep' / 'x.txt', 'deep')
    _put(td / 'runs' / 'plain-dir' / 'summary.json', '{"c": 3}')
    _put(td / 'runs' / 'V07-1.log', 'log')
    _put(td / 'secret.txt', 'secret')
    _put(tmp_path / 'task2' / 'runs' / 'Y-1-capture' / 'summary.json', '{"other": true}')
    out = tmp_path / 'out'
    state = _state(out)
    src = _src(td)
    state.last_src = src
    state.capture_artifacts(src, False)
    with _serve(state) as base:
        assert _get(base, '/capture/V07-1-capture/summary.json') == (200, b'{"a": 1}')
        assert _get(base, '/capture/V07-1-capture/evidence-1/summary.json') == (200, b'{"b": 2}')
        assert _get(base, '/capture/V07-1-capture/evidence-1/deep/x.txt') == (200, b'deep')
        for bad in ('/capture/V07-1-capture/../../secret.txt',
                    '/capture/V07-1-capture/..%2f..%2fsecret.txt',
                    '/capture/V07-1-capture/%2e%2e%2f%2e%2e%2fsecret.txt',
                    '/capture/V07-1-capture/%2e%2e/%2e%2e/secret.txt',
                    '/capture/V07-1-capture/..%5c..%5csecret.txt',
                    '/capture/V07-1-capture/../../V07-1.log',
                    '/capture/V07-1-capture/nope.json',
                    '/capture/V07-1-capture/evidence-1',
                    '/capture/plain-dir/summary.json',
                    '/capture/runs/V07-1-capture/summary.json',
                    '/capture/Y-1-capture/summary.json',
                    '/capture/..%2f..%2ftask2%2fruns%2fY-1-capture/summary.json',
                    '/capture/%2e%2e-capture/summary.json',
                    '/capture/V07-1-capture/',
                    '/capture/V07-1-capture'):
            assert _get(base, bad)[0] == 404, bad
    state2 = _state(out)  # restarted monitor, nothing published: the on-disk index has no task dir
    with _serve(state2) as base:
        assert _get(base, '/capture/V07-1-capture/summary.json')[0] == 404
