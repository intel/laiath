# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP-PERF-KOMIRROR: throttled read-only box copy of a remote kernel_optimizer run (M1-M4).

M1 `due`, M2 `fetch` (incl. RT-115 links, caps; RT-116 atomic swap; RT-117 pid-named stamp temp), M3 `_ko_locate` /
`_ko_runs` / `refresh_all`, M4 server args. No ssh is ever started: the runner is a fake.
"""
import base64
import gzip
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
REPO = HERE.parents[3]
sys.path.insert(0, str(HM))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / '.laiath' / 'scripts'))
import ko_mirror  # noqa: E402
import laiath_tmp  # noqa: E402
import perf_fixtures  # noqa: E402
import perf_view  # noqa: E402
import server  # noqa: E402

TASK = perf_fixtures.TASK
ET = {'ssh_host': 'h', 'ko_root': '/r o'}
MT = 1700000000


def _tar(members, links=()):
    """base64 of a gz tar: members = [(name, bytes)], links = [(name, type, linkname)]."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tf:
        for name, data in members:
            ti = tarfile.TarInfo(name)
            ti.size, ti.mtime = len(data), MT
            tf.addfile(ti, io.BytesIO(data))
        for name, typ, ln in links:
            ti = tarfile.TarInfo(name)
            ti.type, ti.linkname, ti.mtime = typ, ln, MT
            tf.addfile(ti)
    return base64.b64encode(buf.getvalue()).decode()


def _runner(out, rc=0, err='', calls=None):
    def run(argv, text, timeout_s):
        if calls is not None:
            calls.append((argv, text, timeout_s))
        return rc, out, err
    return run


def _loc(now=None, absent='x', et=ET, run_id='run1', age=0):
    now = time.time() if now is None else now
    return dict(args={'exec_target': et} if et else {}, run_id=run_id, launched_at=now - age, absent=absent)


def _stamp(now, ago, finished=False, files=2, error=None):
    return dict(fetched_at=ko_mirror._iso(now - ago), finished=finished, files=files, error=error)


def _root():
    return Path(laiath_tmp.mkdtemp(prefix='komirror-'))


def test_due_rules():
    now = time.time()
    loc = _loc(now)
    assert ko_mirror.due(loc, None, now, 120, 86400) is True
    assert ko_mirror.due(loc, _stamp(now, 60), now, 120, 86400) is False
    assert ko_mirror.due(loc, _stamp(now, 130), now, 120, 86400) is True
    assert ko_mirror.due(loc, _stamp(now, 130, error='x', files=0), now, 120, 86400) is True
    assert ko_mirror.due(loc, _stamp(now, 30, error='x', files=0), now, 120, 86400) is False
    assert ko_mirror.due(loc, _stamp(now, 999, finished=True), now, 120, 86400) is False
    assert ko_mirror.due(_loc(now, absent=None), None, now, 120, 86400) is False
    assert ko_mirror.due(_loc(now, et=None), None, now, 120, 86400) is False
    assert ko_mirror.due(_loc(now, et={'ssh_host': 'h'}), None, now, 120, 86400) is False
    assert ko_mirror.due(_loc(now, age=90000), None, now, 120, 86400) is False
    assert ko_mirror.due(loc, None, now, 0, 86400) is False
    assert ko_mirror.due(_loc(now, run_id='a/../b'), None, now, 120, 86400) is False
    # the mirror in use hides `absent`; `local_absent` still says the run is remote
    used = dict(_loc(now, absent=None), local_absent='x')
    assert ko_mirror.due(used, _stamp(now, 130), now, 120, 86400) is True


def _read_mirror(root, rid='run1'):
    d = ko_mirror.mirror_dir(root, 't', rid)
    return d, json.loads((d / '.mirror.json').read_text(encoding='utf-8'))


def test_fetch_whitelist_finish_and_errors(monkeypatch):
    root = _root()
    loc = _loc()
    calls = []
    good = _tar([('memory/nodes/1.json', b'{"node_id": 1}'), ('trace/9_integration_agent_input.json', b'{}'),
                 ('scratch/big.bin', b'zz'), ('../evil.json', b'{}')])
    seen = []
    real = os.replace
    monkeypatch.setattr(os, 'replace', lambda a, b: (seen.append(str(a)), real(a, b))[1])
    st = ko_mirror.fetch(loc, root, 't', 30, runner=_runner(good, calls=calls))
    d, doc = _read_mirror(root)
    assert st['files'] == 2 and doc['files'] == 2 and doc['finished'] is False and doc['error'] is None
    assert doc['host'] == 'h' and doc['run_id'] == 'run1'
    assert (d / 'memory' / 'nodes' / '1.json').is_file() and (d / 'trace' / '9_integration_agent_input.json').is_file()
    assert not list(root.rglob('big.bin')) and not list(root.rglob('evil.json'))
    assert int((d / 'trace' / '9_integration_agent_input.json').stat().st_mtime) == MT
    argv, text, tmo = calls[0]
    assert argv == ['bash', (root / ko_mirror._KO_EXEC).as_posix(), 'run', 'h', ''] and tmo == 30
    assert "cd '/r o'/workflow/.runs/run1 || exit 3" in text and 'base64' in text and 'tar czf' in text
    assert any(s.endswith(f'.mirror.json.{os.getpid()}.tmp') for s in seen)  # RT-117
    # an integration agent output without report.html does not finish the run; it stays due
    integ = _tar([('trace/09_integration_agent_output.json', b'{}'), ('trace/10_report_agent_input.json', b'{}')])
    now = time.time()
    st = ko_mirror.fetch(loc, root, 't', 30, runner=_runner(integ), now=now)
    assert st['finished'] is False
    assert ko_mirror.due(_loc(now), ko_mirror.read_stamp(d), now + 130, 120, 86400) is True
    # a report.html finishes the run
    rep = _tar([('report.html', b'<html></html>'), ('memory/nodes/1.json', b'{"node_id": 1}')])
    ko_mirror.fetch(loc, root, 't', 30, runner=_runner(rep))
    _d, doc = _read_mirror(root)
    assert doc['finished'] is True and doc['files'] == 5
    assert ko_mirror.due(_loc(now), ko_mirror.read_stamp(d), now + 9999, 120, 86400) is False
    # rc != 0 and a timeout keep the files
    ko_mirror.fetch(loc, root, 't', 30, runner=_runner('', rc=255, err='x'))
    _d, doc = _read_mirror(root)
    assert doc['error'] == 'x' and doc["files"] == 5 and (d / 'report.html').is_file()

    def boom(argv, text, timeout_s):
        raise subprocess.TimeoutExpired(argv, timeout_s)
    ko_mirror.fetch(loc, root, 't', 30, runner=boom)
    _d, doc = _read_mirror(root)
    assert doc['error'] == 'timeout' and doc["files"] == 5


def test_fetch_refuses_links_caps_and_bad_archive():
    root = _root()
    loc = _loc()
    # RT-115: link members are refused; nothing outside the mirror dir changes
    victim = root / '.claude' / 'settings.json'
    victim.parent.mkdir(parents=True)
    victim.write_text('orig', encoding='utf-8')
    links = _tar([('memory/nodes/1.json', b'{"node_id": 1}')],
                 links=[('memory/x.json', tarfile.SYMTYPE, '../../../../.claude/settings.json'),
                        ('memory/y.json', tarfile.LNKTYPE, 'memory/nodes/1.json')])
    ko_mirror.fetch(loc, root, 't', 30, runner=_runner(links))
    d, doc = _read_mirror(root)
    assert not (d / 'memory' / 'x.json').exists() and not (d / 'memory' / 'y.json').exists()
    assert doc['files'] == 1 and doc['error'] is None
    assert victim.read_text(encoding='utf-8') == 'orig'
    # size cap: a 17 MB member header with a short body trips the cap (or the short read) -> error, files kept
    ti = tarfile.TarInfo('trace/big.json')
    ti.size = 17 * 1024 * 1024
    big = base64.b64encode(gzip.compress(ti.tobuf() + b'x' * 512 + b'\0' * 1024)).decode()
    ko_mirror.fetch(loc, root, 't', 30, runner=_runner(big))
    _d, doc = _read_mirror(root)
    assert doc['error'] and doc['files'] == 1 and (d / 'memory' / 'nodes' / '1.json').is_file()
    # RT-116: a good archive, then one whose last member is cut short -> the first copy is unchanged, no temp dir left
    ko_mirror.fetch(loc, root, 't', 30, runner=_runner(_tar([('memory/nodes/1.json', b'{"node_id": 7}')])))
    assert (d / 'memory' / 'nodes' / '1.json').read_bytes() == b'{"node_id": 7}'
    ok = tarfile.TarInfo('memory/nodes/1.json')
    ok.size = 5
    cut = tarfile.TarInfo('memory/nodes/2.json')
    cut.size = 1000
    raw = ok.tobuf() + b'abcde'.ljust(512, b'\0') + cut.tobuf() + b'0123456789'
    ko_mirror.fetch(loc, root, 't', 30, runner=_runner(base64.b64encode(gzip.compress(raw)).decode()))
    _d, doc = _read_mirror(root)
    assert doc['error'] and (d / 'memory' / 'nodes' / '1.json').read_bytes() == b'{"node_id": 7}'
    assert not (d / 'memory' / 'nodes' / '2.json').exists()
    assert not [p for p in d.parent.iterdir() if '.tmp-' in p.name]
    # garbage output
    ko_mirror.fetch(loc, root, 't', 30, runner=_runner('not base64 tar'))
    assert _read_mirror(root)[1]['error'].startswith('bad archive')


def _remote_layout(name='awaiting-run-result', local=False):
    pf = perf_fixtures
    root = _root()
    child = pf.build_loop(root, name)
    run = pf.ko_run(root, TASK, 'r_rem', 'k_rem', [], launch_sub='ko-r8', local=local, exec_target=ET)
    if local:
        (run / 'agent_transcripts').mkdir()
    return root, child


def _live_tar():
    nodes = [(f"memory/nodes/{n['node_id']}.json", json.dumps(n).encode())
             for n in (perf_fixtures.ko_base(0.5), perf_fixtures.ko_node(1, ms=0.4, speedup=1.25))]
    tr = [(f'trace/0{i}_{role}_output.json', json.dumps({'role': role, 'step': i, 'meta': m}).encode())
          for i, (role, m) in enumerate((perf_fixtures._ACC, perf_fixtures._REF))]
    return _tar(nodes + tr + [('trace/02_integration_agent_input.json', b'{}')])


def test_locate_uses_mirror_and_reports_failure():
    root, child = _remote_layout()
    sec = perf_view.build(child.parent / 'ep', child)
    assert sec['workflow']['present'] is False and 'not copied back' in sec['workflow']['reason']
    loc, _ = perf_view._ko_locate(root / '.laiath' / 'tasks' / TASK, root)
    ko_mirror.fetch(loc, root, TASK, 30, runner=_runner(_live_tar()))
    sec = perf_view.build(child.parent / 'ep', child)
    wf = sec['workflow']
    assert wf['present'] is True and wf['run_id'] == 'r_rem' and wf['mirror_at']
    assert wf['stages']['engine'] == 'active'
    tu = sec['inprogress']['open_round']['tuning']
    assert tu['mirror_at'] == wf['mirror_at'] and tu['mirror_error'] is None
    assert [r['run_id'] for r in sec['kernels']['runs']] == ['r_rem']
    # an error stamp with no files names the failure in the absent reason
    root2, child2 = _remote_layout()
    loc2, _ = perf_view._ko_locate(root2 / '.laiath' / 'tasks' / TASK, root2)
    ko_mirror.fetch(loc2, root2, TASK, 30, runner=_runner('', rc=255, err='ssh: no route'))
    wf2 = perf_view.build(child2.parent / 'ep', child2)['workflow']
    assert wf2['present'] is False and 'box copy failed: ssh: no route' in wf2['reason']
    # a trace-less local run dir does not hide the mirror; the run is listed once
    root3, child3 = _remote_layout(local=True)
    loc3, _ = perf_view._ko_locate(root3 / '.laiath' / 'tasks' / TASK, root3)
    assert loc3['absent'] and loc3['local_absent']
    ko_mirror.fetch(loc3, root3, TASK, 30, runner=_runner(_live_tar()))
    sec3 = perf_view.build(child3.parent / 'ep', child3)
    assert sec3['workflow']['present'] is True and sec3['workflow']['mirror_at']
    assert [r['run_id'] for r in sec3['kernels']['runs']] == ['r_rem']


def test_refresh_all_fetches_once_inside_interval():
    root, _child = _remote_layout(local=True)
    calls = []
    out = ko_mirror.refresh_all(root, 120, 30, 86400, runner=_runner(_live_tar(), calls=calls))
    assert len(out) == 1 and out[0][0] == TASK and out[0][1] == 'r_rem' and len(calls) == 1
    assert ko_mirror.refresh_all(root, 120, 30, 86400, runner=_runner(_live_tar(), calls=calls)) == [] and len(calls) == 1
    assert ko_mirror.refresh_all(root, 0, 30, 86400, now=time.time() + 9999, runner=_runner('', calls=calls)) == []
    assert len(calls) == 1
    boom = ko_mirror.refresh_all(root, 120, 30, 86400, now=time.time() + 500,
                                 runner=lambda *a: (_ for _ in ()).throw(RuntimeError('x')))
    assert len(boom) == 1  # a runner fault becomes an error stamp, never an exception
    assert ko_mirror.refresh_all(_root(), 120, 30, 86400) == []  # no .laiath/tmp


def _launch_file(path, run_id, mtime):
    path.parent.mkdir(parents=True, exist_ok=True)
    args = {'input_contract': {'kernel': {'name': 'k_new', 'combination': 'fixed'}, 'meta': {}},
            'workflow_dir': 'ko/workflow', 'run_id': run_id, 'exec_target': ET}
    path.write_text(json.dumps({'args': args}), encoding='utf-8')
    os.utime(path, (mtime, mtime))


def test_locate_reads_task_scratch_launch_args():
    root = _root()
    td = root / '.laiath' / 'tasks' / TASK
    new = td / 'scratch' / 'ko-r1' / 'kernel_optimizer_launch_args_r_new.json'
    _launch_file(new, 'r_new', time.time() - 100)
    loc, why = perf_view._ko_locate(td, root)
    assert loc is not None and loc['run_id'] == 'r_new', why
    out = ko_mirror.refresh_all(root, 120, 30, 86400, runner=_runner(_live_tar()))
    assert len(out) == 1 and out[0][0] == TASK and out[0][1] == 'r_new'
    assert perf_view._ko_launch_contracts(root / '.laiath' / 'tmp').get('r_new')
    # both places hold a file: the newest mtime wins
    old = root / '.laiath' / 'tmp' / TASK / 'kernel_optimizer_launch_args.json'
    _launch_file(old, 'r_old', time.time() - 500)
    assert perf_view._ko_locate(td, root)[0]['run_id'] == 'r_new'
    _launch_file(old, 'r_old', time.time() + 500)
    assert perf_view._ko_locate(td, root)[0]['run_id'] == 'r_old'
    # neither place: the absent reason names both
    _loc_none, why2 = perf_view._ko_locate(root / '.laiath' / 'tasks' / 'nope', _root())
    assert '.laiath/tmp/nope/' in why2 and 'scratch/ko-r*/' in why2


def test_server_args_defaults_and_off(monkeypatch):
    a = server.parse_args(['--out', 'o'])
    assert (a.ko_mirror_s, a.ko_mirror_timeout_s, a.ko_mirror_max_age_h) == (120.0, 30.0, 24.0)
    assert server.parse_args(['--out', 'o', '--ko-mirror-s', '0']).ko_mirror_s == 0
    root, _child = _remote_layout(local=True)
    calls = []
    assert ko_mirror.refresh_all(root, 0, 30, 86400, runner=_runner(_live_tar(), calls=calls)) == [] and not calls


def test_server_mirror_tick(monkeypatch):
    root = _root()
    rec = []
    monkeypatch.setattr(server.ko_mirror, 'refresh_all',
                        lambda *a: (rec.append(a), [('t', 'r', 'ok files=1 finished=False')])[1])
    logs = []

    class _S:
        def log(self, m):
            logs.append(m)
    args = server.parse_args(['--out', 'o', '--laiath', str(root), '--ko-mirror-s', '0'])
    server._ko_mirror_tick(_S(), args)
    assert rec == [(Path(root).resolve(), 0, 30.0, 86400.0)]
    assert logs == ['ko-mirror t r: ok files=1 finished=False']
    rec.clear()
    logs.clear()
    server._ko_mirror_tick(_S(), server.parse_args(['--out', 'o']))
    assert rec == [] and logs == []


def test_kernels_order_local_with_nodes_wins():
    root, child = _remote_layout(local=True)
    loc, _ = perf_view._ko_locate(root / '.laiath' / 'tasks' / TASK, root)
    ko_mirror.fetch(loc, root, TASK, 30, runner=_runner(_live_tar()))
    ep = child.parent / 'ep'
    runs = perf_view.build(ep, child)['kernels']['runs']
    assert [r['run_id'] for r in runs] == ['r_rem'] and [a['node'] for a in runs[0]['attempts']] == [1]
    local = root / 'ko' / 'workflow' / '.runs' / 'r_rem' / 'memory' / 'nodes'
    local.mkdir(parents=True)
    for n in (perf_fixtures.ko_base(0.5), perf_fixtures.ko_node(1, ms=0.4, speedup=1.25),
              perf_fixtures.ko_node(2, ms=0.35, speedup=1.4)):
        (local / f"{n['node_id']}.json").write_text(json.dumps(n), encoding='utf-8')
    runs = perf_view.build(ep, child)['kernels']['runs']
    assert [r['run_id'] for r in runs] == ['r_rem'] and [a['node'] for a in runs[0]['attempts']] == [1, 2]


def test_default_runner_timeout_kills_tree():
    child = ("import subprocess, sys, time\n"
             "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'], "
             "stdout=sys.stdout, stderr=sys.stderr, close_fds=False)\n"
             "time.sleep(30)\n")
    t0 = time.time()
    try:
        ko_mirror._default_runner([sys.executable, '-c', child], '', 2)
        raised = False
    except subprocess.TimeoutExpired:
        raised = True
    assert raised and time.time() - t0 < 8
    if os.name == 'nt' and shutil.which('bash'):
        t0 = time.time()
        try:
            ko_mirror._default_runner(['bash', '-c', 'exec sleep 15'], '', 2)
        except subprocess.TimeoutExpired:
            pass
        assert time.time() - t0 < 8
    rc, out, err = ko_mirror._default_runner([sys.executable, '-c', 'import sys; print(sys.stdin.read())'], 'hi', 20)
    assert (rc, out, err) == (0, 'hi\n', '')


def test_mirror_script_has_no_carriage_return():
    """HG-017: the remote script goes to the box as LF bytes (a text-mode pipe made it `base64: invalid wrap size: 0\\r`)."""
    seen = {}

    def fake(argv, script, timeout_s):
        seen['script'] = script
        return 1, '', 'stop'
    loc = {'args': {'exec_target': ET}, 'run_id': 'r1'}
    ko_mirror.fetch(loc, Path(laiath_tmp.mkdtemp(prefix='komir-')), TASK, 5, runner=fake)
    assert '\r' not in seen['script'] and seen['script'].endswith('\n')
    # the real runner: CRLF in, LF bytes out (a child that echoes the byte count of CR)
    code = 'import sys;d=sys.stdin.buffer.read();sys.stdout.write(str(d.count(b"\\r"))+","+str(len(d)))'
    rc, out, err = ko_mirror._default_runner([sys.executable, '-c', code], 'a\r\nb\n', 30)
    assert rc == 0 and out == '0,4', (rc, out, err)
