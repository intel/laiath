# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""L10/L11/L15/L16: harness-monitor server, static renderer, fixture smoke, dump replay."""
import importlib.util
import json
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import urllib.request
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HM = ROOT / 'scripts'
SERVER = HM / 'server.py'
RENDER = HM / 'render_static.py'

sys.path.insert(0, str(HM))
import server  # noqa: E402

spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)


def _cli(root, out, *extra):
    return [sys.executable, str(SERVER), '--home', str(root / 'home'), '--laiath', str(root / 'laiath'),
            '--artifacts', str(root / 'artifacts'), '--out', str(out), '--issue', '123', '--build', '9',
            '--run-url', 'http://j/9', '--env', 'ptl-linux', '--model', 'm', '--timeout-h', '2',
            '--cost-limit', '50',
            '--path-map', f'/work/laiath={root / "laiath"},/work/home={root / "home"}', *extra]


def _once(tmp_path, scenario):
    root = tmp_path / scenario
    mf.build(root, scenario, time.time())
    out = root / 'out'
    r = subprocess.run(_cli(root, out, '--once'), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return json.loads((out / 'snapshot.json').read_text(encoding='utf-8')), root


def test_max_hours_default():
    assert server.default_max_hours(2.5) == 6.5
    assert server.default_max_hours(0) == 12.0
    assert server.default_max_hours(2.5, 1.0) == 1.0
    assert server.parse_args(['--out', 'x', '--timeout-h', '2.5']).max_hours == 6.5


def test_adaptive_interval():
    assert server.next_interval(60, 1) == 60
    assert server.next_interval(60, 30) == 150  # capped below the page STALE bound
    assert server.next_interval(10, 0) == 60


def test_api_state_and_health(tmp_path):
    mf.build(tmp_path, 'debugging', time.time())
    args = server.parse_args(_cli(tmp_path, tmp_path / 'out')[2:])
    state = server.State(args)
    httpd = server.ThreadingHTTPServer(('127.0.0.1', 0), server.make_handler(state))
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        base = f'http://127.0.0.1:{port}'
        # before the first collect: placeholder snapshot, health ok
        with urllib.request.urlopen(base + '/api/state') as r:
            assert json.load(r)['schema'] == 'harness-monitor/v1'
        state.collect_once()
        with urllib.request.urlopen(base + '/api/state') as r:
            assert r.headers['Cache-Control'] == 'no-store'
            snap = json.load(r)
        assert snap['flow']['active_groups'] == ['debug']
        with urllib.request.urlopen(base + '/api/health') as r:
            h = json.load(r)
        assert h['ok'] is True and h['generated_at'] == snap['generated_at'] and 'collect_ms' in h
        with urllib.request.urlopen(base + '/') as r:
            assert b'id="snapshot"' in r.read()
        assert (tmp_path / 'out' / 'snapshot.json').is_file()
        assert not list((tmp_path / 'out').glob('snapshot.json*.tmp'))
    finally:
        httpd.shutdown()


def test_once_writes_snapshot(tmp_path):
    snap, root = _once(tmp_path, 'debugging')
    assert snap['schema'] == 'harness-monitor/v1' and snap['mode'] == 'live'
    assert snap['refresh_s'] == 60


def test_refresh_s_interval_and_placeholder(tmp_path, monkeypatch):
    root = tmp_path / 'fx'
    mf.build(root, 'debugging', time.time())
    out = root / 'out'
    # refresh_s = max(interval, 10 * wall collect s): an interval far above 10x any collect keeps the CLI check exact
    r = subprocess.run(_cli(root, out, '--interval', '3600', '--once'), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))['refresh_s'] == 3600
    st = server.State(server.parse_args(['--out', str(tmp_path / 'o2'), '--interval', '5']))
    assert json.loads(st.placeholder())['refresh_s'] == 5.0
    monkeypatch.setattr(server.time, 'time', iter([100.0, 101.0]).__next__)
    monkeypatch.setattr(server.collect, 'load_ctx', lambda a: None)
    monkeypatch.setattr(server.collect, 'build_snapshot', lambda c: {'generated_at': 0})
    assert st.collect_once()['refresh_s'] == 60.0  # 10 x 1 s, floored at 60 s


@pytest.mark.skipif(sys.platform == 'win32', reason='SIGTERM semantics')
def test_sigterm_writes_snapshot(tmp_path):
    mf.build(tmp_path, 'debugging', time.time())
    out = tmp_path / 'out'
    p = subprocess.Popen(_cli(tmp_path, out, '--port', '0', '--interval', '3600'), stdout=subprocess.PIPE, text=True)
    try:
        p.stdout.readline()
        time.sleep(1.0)
        (out / 'snapshot.json').unlink(missing_ok=True)
        p.send_signal(signal.SIGTERM)
        assert p.wait(timeout=60) == 0
    finally:
        if p.poll() is None:
            p.kill()
    assert json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))['schema'] == 'harness-monitor/v1'


def test_render_static_embeds_snapshot(tmp_path):
    snap = tmp_path / 's.json'
    snap.write_text(json.dumps({'schema': 'harness-monitor/v1', 'x': '</script><b>'}), encoding='utf-8')
    out = tmp_path / 'final' / 'index.html'
    subprocess.run([sys.executable, str(RENDER), '--snapshot', str(snap), '--out', str(out)], check=True)
    page = out.read_text(encoding='utf-8')
    m = re.search(r'<script id="snapshot" type="application/json">(.*?)</script>', page, re.S)
    assert m and '<\\/script>' in m.group(1)
    assert json.loads(m.group(1).replace('<\\/', '</'))['x'] == '</script><b>'


def test_fixture_smoke(tmp_path):
    snap, _ = _once(tmp_path, 'debugging')
    assert snap['flow']['active_groups'] == ['debug']
    rows = snap['subtasks']['rows']
    assert [r['id'] for r in rows if r['status'] == 'in_progress'] == ['t11']
    assert snap['validation']['running_case'] == 'C04'
    assert any(r['running'] for r in snap['validation']['pending']['rows'])  # C04 has a pending record
    assert not any(r['running'] for r in snap['validation']['committed']['rows'])
    assert any(r['status'] == 'pending' for r in rows)
    snap, _ = _once(tmp_path, 'finished')
    assert snap['flow']['active_groups'] == []
    assert {n['id']: n['state'] for n in snap['flow']['nodes']}['finish'] == 'done'
    assert snap['debug_graph']['live'] is False


@pytest.mark.skipif(sys.version_info < (3, 12), reason='tar filter=data needs Python >= 3.12 (D10)')
def test_dump_replay_once(tmp_path):
    src = tmp_path / 'src'
    paths = mf.build(src, 'finished', time.time())
    dump = tmp_path / 'dump'
    art = dump / 'artifacts'
    art.mkdir(parents=True)
    for n in ('resolve_meta.json', 'resolve_state.json'):
        shutil.copy(Path(paths['artifacts']) / n, art / n)
    shutil.copy(paths['main'], art / 'resolve_session.jsonl')
    shutil.copytree(paths['task_dir'], art / 'validation' / Path(paths['task_dir']).name)
    sd = Path(paths['main']).with_suffix('') / 'subagents'
    with tarfile.open(art / 'resolve_session_full.tar.gz', 'w:gz') as tf:
        for f in sorted(sd.iterdir()):
            tf.add(f, arcname=f'proj/sess/subagents/{f.name}')
    tl = src / 'home' / '.claude' / 'telemetry_local'
    with tarfile.open(art / 'telemetry_local.tar.gz', 'w:gz') as tf:
        for f in sorted(tl.iterdir()):
            tf.add(f, arcname=f'telemetry_local/{f.name}')
    out = tmp_path / 'out'
    r = subprocess.run([sys.executable, str(SERVER), '--dump', str(dump), '--work', str(tmp_path / 'work'),
                        '--out', str(out), '--once'], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    snap = json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))
    assert snap['mode'] == 'dump'
    assert snap['validation']['committed']['present'] is True
    assert snap['flow']['nodes'], snap['warnings']


def test_snapshot_tmp_removed_on_replace_failure(tmp_path, monkeypatch):
    st = server.State(server.parse_args(['--out', str(tmp_path / 'o')]))
    monkeypatch.setattr(server.collect, 'load_ctx', lambda a: None)
    monkeypatch.setattr(server.collect, 'build_snapshot', lambda c: {'generated_at': 0})

    def boom(src, dst):
        raise OSError('replace failed')
    monkeypatch.setattr(server.os, 'replace', boom)
    with pytest.raises(OSError):
        st.collect_once()
    assert not list((tmp_path / 'o').glob('snapshot.json*'))


def test_sweep_stale_tmp_keeps_fresh_and_own(tmp_path):
    import os
    import time
    stale = tmp_path / 'snapshot.json.111.tmp'
    fresh = tmp_path / 'snapshot.json.222.tmp'
    own = tmp_path / f'snapshot.json.{os.getpid()}.tmp'
    other = tmp_path / 'snapshot.json'
    for p in (stale, fresh, own, other):
        p.write_text('x')
    old = time.time() - 3600
    os.utime(stale, (old, old))
    os.utime(own, (old, old))
    server.sweep_stale_tmp(tmp_path)
    assert not stale.exists()
    assert fresh.exists() and own.exists() and other.exists()


def test_snap_in_process_matches_server_once(tmp_path):
    """position._snap (in-process server.main --once) writes the same snapshot as the `server.py --once` subprocess."""
    import harness_sim as hs
    import test_harness_monitor_position as tpos
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.runner(f'{hs.TASKRUN} --tier smoke', handback='smoke FAIL', results='err')
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    sim.agent('implement', f'SUBTASK: t9\nWP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP-BUILD-ULT.md',
              [('Edit', dict(file_path='b.rs'))], handback='stage done')
    sim.runner(f'{hs.TASKRUN} C04', prompt='FIX-VERIFY: C04', handback='C04 PASS')
    sim.flush()
    a = tmp_path / 'a'
    r = subprocess.run([sys.executable, str(hs.SERVER), '--once', '--out', str(a), *sim.args()],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    sa = json.loads((a / 'snapshot.json').read_text(encoding='utf-8'))
    sim.flush = lambda: None  # same tree for both: a second flush would append another user 'end' message
    _p, sb = tpos._snap(sim, tmp_path / 'b')
    assert set(sa) == set(sb)
    for s in (sa, sb):
        assert s['flow']['nodes'] and s['flow']['edges']
    nodes = [[(n['id'], n['state'], n['runs']) for n in s['flow']['nodes']] for s in (sa, sb)]
    edges = [[(e['from'], e['to'], e['count']) for e in s['flow']['edges']] for s in (sa, sb)]
    assert nodes[0] == nodes[1] and edges[0] == edges[1]
    assert [p.get('id') for p in sa.get('problems', [])] == [p.get('id') for p in sb.get('problems', [])]


def test_host_defaults_to_loopback_and_supports_ipv6_ready_url(tmp_path, capsys):
    assert server.parse_args(['--out', 'x']).host == '127.0.0.1'
    mf.build(tmp_path, 'debugging', time.time())
    urls = []
    out = tmp_path / 'out6'
    th = threading.Thread(
        target=server.main,
        args=(['--out', str(out), '--home', str(tmp_path / 'home'), '--laiath', str(tmp_path / 'laiath'),
               '--host', '::1', '--port', '0', '--max-hours', '0.0002'],),
        kwargs={'on_ready': urls.append},
        daemon=True,
    )
    th.start()
    deadline = time.time() + 10
    while not urls and time.time() < deadline:
        time.sleep(0.05)
    server.STOP.set()
    th.join(timeout=5)
    assert urls and urls[0].startswith('http://[::1]:'), urls
    # Non-loopback bind without TLS is refused (exit 2, message names the flags); see test_harness_monitor_tls.py
    rc = server.main(['--out', str(tmp_path / 'out_any'), '--home', str(tmp_path / 'home'),
                      '--laiath', str(tmp_path / 'laiath'), '--host', '0.0.0.0', '--port', '0'])
    err = capsys.readouterr().err
    assert rc == 2 and '--tls-cert' in err and '--tls-key' in err
