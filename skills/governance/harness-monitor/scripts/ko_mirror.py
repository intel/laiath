# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Throttled read-only copy of a remote kernel_optimizer run into the monitor's own mirror dir (WP-PERF-KOMIRROR).

The remote script only reads. The tar is read member by member: only regular files whose names match the run's small
result files are written, never an absolute or `..` path, never a link. perf_view only reads the mirror; only this
module writes it."""
import base64
import fnmatch
import io
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import tarfile
import time
from datetime import datetime, timezone
from pathlib import Path

_RUN_ID = re.compile(r'^[A-Za-z0-9._-]+$')
MAX_MEMBERS = 2000
MAX_BYTES = 16 * 1024 * 1024
_KO_EXEC = Path('skills') / 'optimization' / 'kernel_optimizer' / 'tools' / 'ko_exec.sh'


def mirror_dir(root, task_name, run_id):
    return Path(root) / '.laiath' / 'tmp' / task_name / 'ko-mirror' / run_id


def _iso(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def _epoch(s):
    try:
        return datetime.strptime(s, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc).timestamp()
    except (TypeError, ValueError):
        return None


def read_stamp(mdir):
    try:
        with open(Path(mdir) / '.mirror.json', 'r', encoding='utf-8') as f:
            d = json.load(f)
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def due(loc, stamp, now, every_s, max_age_s):
    if not every_s or every_s <= 0 or not isinstance(loc, dict):
        return False
    if not loc.get('local_absent', loc.get('absent')):
        return False
    args = loc.get('args') if isinstance(loc.get('args'), dict) else {}
    et = args.get('exec_target') if isinstance(args.get('exec_target'), dict) else {}
    if not et.get('ssh_host') or not et.get('ko_root'):
        return False
    rid = loc.get('run_id')
    if not isinstance(rid, str) or not _RUN_ID.match(rid) or rid in ('.', '..'):
        return False
    if now - loc['launched_at'] > max_age_s:
        return False
    if stamp is None:
        return True
    if stamp.get('finished'):
        return False
    at = _epoch(stamp.get('fetched_at'))
    return at is None or now - at >= every_s


def _allowed(name):
    if not isinstance(name, str) or not name or name.startswith(('/', '\\')) or '\\' in name or ':' in name:
        return False
    parts = name.split('/')
    if any(p in ('', '.', '..') for p in parts):
        return False
    if len(parts) == 1:
        return fnmatch.fnmatchcase(parts[0], '*.json') or parts[0] == 'report.html'
    if len(parts) == 2:
        return parts[0] in ('memory', 'trace') and fnmatch.fnmatchcase(parts[1], '*.json')
    return len(parts) == 3 and parts[0] == 'memory' and parts[1] == 'nodes' and fnmatch.fnmatchcase(parts[2], '*.json')


def _default_runner(argv, input_text, timeout_s):
    # `ko_exec.sh run` does `exec ssh`; under MSYS the ssh survives a kill of bash and keeps the pipe open, so
    # subprocess.run(timeout=) would block in communicate() long after the timeout. Kill the whole tree instead.
    kw = {} if os.name == 'nt' else {'start_new_session': True}
    p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kw)
    try:
        data = input_text.replace(chr(13) + chr(10), chr(10)).encode('utf-8') if isinstance(input_text, str) else input_text
        out, err = p.communicate(data, timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            if os.name == 'nt':
                subprocess.run(['taskkill', '/F', '/T', '/PID', str(p.pid)], capture_output=True, timeout=10)
                p.kill()
            else:
                os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, OSError, subprocess.SubprocessError):
            pass
        try:
            p.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        raise subprocess.TimeoutExpired(argv, timeout_s)
    crlf = chr(13) + chr(10)
    return p.returncode, out.decode('utf-8', 'replace').replace(crlf, chr(10)), err.decode('utf-8', 'replace').replace(crlf, chr(10))


def _count_files(mdir):
    n = 0
    try:
        for dp, _dn, fns in os.walk(mdir):
            n += sum(1 for fn in fns if not fn.startswith('.mirror.json'))
    except OSError:
        pass
    return n


def _write_stamp(mdir, run_id, host, now, finished, error):
    mdir = Path(mdir)
    mdir.mkdir(parents=True, exist_ok=True)
    doc = dict(run_id=run_id, host=host, fetched_at=_iso(now), finished=bool(finished), files=_count_files(mdir),
               error=error)
    tmp = mdir / f'.mirror.json.{os.getpid()}.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(doc, f)
    os.replace(tmp, mdir / '.mirror.json')
    return doc


def _read_archive(blob):
    """-> [(name, bytes, mtime)] of the accepted members; ValueError/tarfile errors on a bad archive."""
    out = []
    total = 0
    with tarfile.open(fileobj=io.BytesIO(blob), mode='r:gz') as tf:
        seen = 0
        for m in tf:
            seen += 1
            if seen > MAX_MEMBERS:
                raise ValueError('too many members')
            if not m.isreg() or not _allowed(m.name):
                continue
            total += m.size
            if total > MAX_BYTES:
                raise ValueError('archive too large')
            f = tf.extractfile(m)
            data = f.read() if f is not None else b''
            if len(data) != m.size:
                raise ValueError('short member')
            out.append((m.name, data, m.mtime))
    return out


def fetch(loc, root, task_name, timeout_s, runner=None, now=None):
    """One read-only copy of the remote run's small files; -> the stamp dict. Never raises on a box/archive fault."""
    now = time.time() if now is None else now
    runner = runner or _default_runner
    args = loc['args']
    et = args['exec_target']
    run_id = loc['run_id']
    host = et['ssh_host']
    container = et.get('container') if isinstance(et.get('container'), str) else ''
    mdir = mirror_dir(root, task_name, run_id)
    script = (f"cd {shlex.quote(et['ko_root'])}/workflow/.runs/{shlex.quote(run_id)} || exit 3\n"
              "ls -d *.json memory/*.json memory/nodes/*.json trace/*.json report.html 2>/dev/null"
              " | tar czf - -T - | base64 -w0\n")
    argv = ['bash', (Path(root) / _KO_EXEC).as_posix(), 'run', host, container]
    try:
        rc, out, err = runner(argv, script, timeout_s)
    except subprocess.TimeoutExpired:
        return _write_stamp(mdir, run_id, host, now, False, 'timeout')
    except Exception as ex:  # an OSError spawning bash, etc.
        return _write_stamp(mdir, run_id, host, now, False, f'{type(ex).__name__}: {ex}'[:200])
    if rc != 0:
        return _write_stamp(mdir, run_id, host, now, False, ((err or '').strip() or f'rc {rc}')[:200])
    try:
        members = _read_archive(base64.b64decode((out or '').strip()))
    except Exception as ex:
        return _write_stamp(mdir, run_id, host, now, False, f'bad archive: {type(ex).__name__}: {ex}'[:200])
    tmp = Path(str(mdir) + f'.tmp-{os.getpid()}')
    try:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
        for name, data, mtime in members:
            p = tmp / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            os.utime(p, (mtime, mtime))
        for name, _d, _m in members:
            dst = mdir / name
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.replace(tmp / name, dst)
    except OSError as ex:
        return _write_stamp(mdir, run_id, host, now, False, f'write failed: {ex}'[:200])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    names = {n for n, _d, _m in members}
    finished = 'report.html' in names
    return _write_stamp(mdir, run_id, host, now, finished, None)


def refresh_all(root, every_s, timeout_s, max_age_s, now=None, runner=None):
    """Fetch every due remote run of the tasks whose launch args sit under `.laiath/tmp/<task>/` or
    `.laiath/tasks/<task>/scratch/ko-r*/`. -> [(task_name, run_id, outcome)]; never raises."""
    results = []
    if not every_s or every_s <= 0:
        return results
    try:
        import perf_view
        now = time.time() if now is None else now
        tmp = Path(root) / '.laiath' / 'tmp'
        tasks = Path(root) / '.laiath' / 'tasks'
        names = set(p.name for p in tmp.iterdir() if p.is_dir()) if tmp.is_dir() else set()
        if tasks.is_dir():
            names.update(p.name for p in tasks.iterdir() if (p / 'scratch').is_dir())
        for name in sorted(names):
            d = tmp / name
            td = tasks / name
            if not td.is_dir() or not (any(d.glob('kernel_optimizer_launch_args*.json'))
                                       or any(d.glob('*/kernel_optimizer_launch_args*.json'))
                                       or any((td / 'scratch').glob('ko-r*/kernel_optimizer_launch_args*.json'))):
                continue
            run_id = None
            try:
                loc, _why = perf_view._ko_locate(td, root)
                if loc is None:
                    continue
                run_id = loc.get('run_id')
                if not isinstance(run_id, str) or not _RUN_ID.match(run_id):
                    continue
                stamp = read_stamp(mirror_dir(root, name, run_id))
                if not due(loc, stamp, now, every_s, max_age_s):
                    continue
                st = fetch(loc, root, name, timeout_s, runner=runner, now=now)
                results.append((name, run_id, f"error: {st['error']}" if st.get('error')
                                else f"ok files={st['files']} finished={st['finished']}"))
            except Exception as ex:
                results.append((name, run_id, f'{type(ex).__name__}: {ex}'))
    except Exception as ex:
        results.append(('', None, f'{type(ex).__name__}: {ex}'))
    return results
