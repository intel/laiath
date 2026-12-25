# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""harness-monitor server: stdlib HTTP around collect.load_ctx + build_snapshot (read-only on inputs).

Writes only `<out>/snapshot.json` (atomic, via the per-process `snapshot.json.<pid>.tmp`; at start it deletes other pids' `snapshot.json.*.tmp` older than 10 minutes), `<out>/server.log`, `<out>/graph-history/<problem id>.json` and the artifact store under `<out>/files/`.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))
import artifacts  # noqa: E402
import collect  # noqa: E402
import flow_verify  # noqa: E402
import ko_mirror  # noqa: E402

INDEX = _HERE / 'static' / 'index.html'
_HIST_ID = re.compile(r'^[A-Za-z0-9_.-]+$')
_HIST_ROUTE = re.compile(r'^/graph-history/([A-Za-z0-9_.-]+)\.json$')
_FILES_ROUTE = re.compile(r'^/files/(.+)$')
_VENDOR_ROUTE = re.compile(r'^/vendor/([A-Za-z0-9_.-]+)$')
_CAPTURE_ROUTE = re.compile(r'^/capture/([^/]+)/(.+)$')
_VENDOR_NAME = re.compile(r'^[A-Za-z0-9_.-]+$')
VENDOR = INDEX.parent / 'vendor'
_PAGE_META = b'<meta name="monitor-page-sha" content="">'
_page_cache = (None, None)  # ((INDEX path, mtime_ns, size), sha): one tuple so a reader never sees a torn pair


def default_max_hours(timeout_h, max_hours=None):
    """`--max-hours` default: timeout_h + 4 when timeout_h > 0, else 12 (plan 4.3, D6)."""
    if max_hours is not None:
        return float(max_hours)
    try:
        t = float(timeout_h)
    except (TypeError, ValueError):
        t = 0.0
    return t + 4.0 if t > 0 else 12.0


WAIT_CAP_S = 150.0  # below the page's STALE bound (index.html STALE_S = 180)


def next_interval(interval, last_collect_s):
    """Refresh period: 10x the collect cost, floor 60 s, cap WAIT_CAP_S (a larger explicit --interval wins)."""
    i = float(interval)
    return min(max(60.0, i, 10.0 * float(last_collect_s or 0.0)), max(WAIT_CAP_S, i))


def backoff_cost(cpu_hist):
    """Collect cost for the back-off: median CPU seconds of the last 3 collects, the cold first one excluded."""
    h = sorted(list(cpu_hist[1:])[-3:])
    return h[len(h) // 2] if h else 0.0


def lower_priority():
    """Run the monitor below the work it watches: BELOW_NORMAL on Windows, nice 10 elsewhere."""
    try:
        if sys.platform == 'win32':
            import ctypes
            from ctypes import wintypes
            k = ctypes.windll.kernel32
            k.GetCurrentProcess.restype = wintypes.HANDLE  # default c_int truncates the pseudo-handle
            k.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            k.SetPriorityClass(k.GetCurrentProcess(), 0x4000)
        elif hasattr(os, 'nice'):
            os.nice(10)
    except Exception:
        pass


def parse_args(argv=None, post_parse=None):
    """`post_parse(args)`: optional caller hook that may set extra attributes (e.g. `extra_links`) on the namespace."""
    ap = argparse.ArgumentParser(description='harness monitor server')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--projects-dir', dest='projects_dir')
    ap.add_argument('--task-dir', dest='task_dir')
    ap.add_argument('--session-id', dest='session_id', help='Claude Code session id this monitor is bound to')
    ap.add_argument('--home')
    ap.add_argument('--laiath')
    ap.add_argument('--artifacts')
    ap.add_argument('--out', required=True)
    ap.add_argument('--dump')
    ap.add_argument('--work')
    ap.add_argument('--issue')
    ap.add_argument('--build')
    ap.add_argument('--run-url', dest='run_url')
    ap.add_argument('--env')
    ap.add_argument('--model')
    ap.add_argument('--timeout-h', dest='timeout_h', type=float, default=0.0)
    ap.add_argument('--cost-limit', dest='cost_limit')
    ap.add_argument('--path-map', dest='path_map')
    ap.add_argument('--interval', type=float, default=60.0)
    ap.add_argument('--max-hours', dest='max_hours', type=float, default=None)
    ap.add_argument('--artifact-history', dest='artifact_history', choices=('on', 'off'), default='on')
    ap.add_argument('--artifact-history-max-mb', dest='artifact_history_max_mb', type=float, default=200.0)
    ap.add_argument('--ko-mirror-s', dest='ko_mirror_s', type=float, default=120.0,
                    help='copy a remote kernel_optimizer run to the monitor every N s (0 = off)')
    ap.add_argument('--ko-mirror-timeout-s', dest='ko_mirror_timeout_s', type=float, default=30.0)
    ap.add_argument('--ko-mirror-max-age-h', dest='ko_mirror_max_age_h', type=float, default=24.0)
    ap.add_argument('--once', action='store_true')
    ap.add_argument('--tls-cert', dest='tls_cert', help='PEM certificate chain: serve HTTPS (needs --tls-key)')
    ap.add_argument('--tls-key', dest='tls_key', help='PEM private key for --tls-cert')
    a = ap.parse_args(argv)
    if bool(a.tls_cert) != bool(a.tls_key):
        ap.error('--tls-cert and --tls-key must be given together')
    a.max_hours = default_max_hours(a.timeout_h, a.max_hours)
    if post_parse:
        post_parse(a)
    return a


LOOPBACK_HOSTS = ('127.0.0.1', '::1', 'localhost')


def _ko_mirror_tick(state, args):
    if not args.laiath:
        return
    for tn, rid, outcome in ko_mirror.refresh_all(Path(args.laiath).resolve(), args.ko_mirror_s,
                                                  args.ko_mirror_timeout_s, args.ko_mirror_max_age_h * 3600.0):
        state.log(f'ko-mirror {tn} {rid}: {outcome}')


def make_tls_context(cert, key):
    """Server TLS context: TLS >= 1.2 (1.3 preferred by the library), no compression or renegotiation, ECDHE+AESGCM for
    TLS 1.2 (TLS 1.3 suites are the library defaults; `set_ciphers` does not reorder them)."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.options |= ssl.OP_NO_COMPRESSION | getattr(ssl, 'OP_NO_RENEGOTIATION', 0)
    ctx.set_ciphers('ECDHE+AESGCM')
    ctx.load_cert_chain(cert, key)
    return ctx


def _stat_sig(path):
    """(size, mtime_ns) of `path`; raises OSError."""
    st = os.stat(path)
    return (st.st_size, st.st_mtime_ns)


def _atomic_write(dest, data):
    """Write `data` (str as UTF-8, or bytes) to `dest` via `<dest>.tmp` + os.replace; a failed write leaves no tmp."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + '.tmp')
    try:
        tmp.write_bytes(data.encode('utf-8') if isinstance(data, str) else data)
        os.replace(tmp, dest)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _gpath_key(path):
    """(parent dir name lower, file name lower) of a graph path after `\\` -> `/` (the basis of `problems._cites`), so a
    container `/work/laiath/...` and a host `G:\\...` form of one graph compare equal; None for a non-path."""
    if not isinstance(path, str) or not path:
        return None
    parts = [x for x in path.replace('\\', '/').split('/') if x]
    if not parts:
        return None
    return (parts[-2].lower() if len(parts) > 1 else '', parts[-1].lower())


def write_graph_history(out, snap, memo, now=None):
    """One `<out>/graph-history/<problem id>.json` per problem that OWNS a graph, rewritten with its latest graph.

    Ownership (plan K8): a file is written only when `g['problem'] == id` (the episode's newest member) AND
    `g['evidence']` is set; the body carries `evidence`. The source is stat-checked first and hashed only when
    (size, mtime_ns) changed; the file is rewritten when the sha256 changed, or its `evidence` key is missing or
    differs (a file written before ownership gains it). `graph_file` is set when the row owns its graph and the file
    exists, or when the row has no graph (`graph` None), the file exists, its `evidence` is non-empty and no loaded
    graph is the file's `path` (source not loaded: a file kept from an earlier owner state). A file whose source is
    loaded and owned by another problem, or without `evidence`, is ignored (never shown) and never deleted. The dest
    JSON is read once per (size, mtime_ns), memo key `('dest', id)`."""
    graphs = (snap.get('debug_graph') or {}).get('graphs') or []
    hist = Path(out) / 'graph-history'
    loaded_keys = None
    for p in snap.get('problems') or []:
        pid, k = p.get('id'), p.get('graph')
        if not isinstance(pid, str) or not _HIST_ID.match(pid) or pid.startswith('.'):
            continue
        dest = hist / (pid + '.json')
        g = graphs[k] if isinstance(k, int) and 0 <= k < len(graphs) else None
        gpath = g.get('path') if g is not None else None
        owned = g is not None and g.get('problem') == pid and bool(g.get('evidence')) and bool(gpath)
        if owned:
            ev = g['evidence']
            m = memo.get(pid)
            try:
                sig = _stat_sig(gpath)
                if m is None or m.get('sig') != sig or m.get('evidence') != ev or not dest.is_file():
                    if m is None and dest.is_file():
                        try:
                            od = json.loads(dest.read_text(encoding='utf-8'))
                            old, old_ev = od.get('source_sha256'), od.get('evidence')
                        except (OSError, ValueError, AttributeError):
                            old, old_ev = None, None
                    else:
                        old, old_ev = (m or {}).get('sha'), (m or {}).get('evidence')
                    sha = hashlib.sha256(Path(gpath).read_bytes()).hexdigest()
                    if sha != old or old_ev != ev or not dest.is_file():
                        body = json.dumps(dict(g, problem_id=pid, source_sha256=sha,
                                               written_at=time.time() if now is None else now), ensure_ascii=False)
                        _atomic_write(dest, body)
                    memo[pid] = dict(sig=sig, sha=sha, evidence=ev)
            except OSError:
                pass
            p['graph_file'] = f'graph-history/{pid}.json' if dest.is_file() else None
            continue
        p['graph_file'] = None
        if k is None and dest.is_file():
            try:
                dsig = _stat_sig(dest)
            except OSError:
                continue
            dm = memo.get(('dest', pid))
            if dm is None or dm[0] != dsig:
                try:
                    d = json.loads(dest.read_text(encoding='utf-8'))
                    dm = (dsig, d.get('path'), d.get('evidence'))
                except (OSError, ValueError, AttributeError):
                    dm = (dsig, None, None)
                memo[('dest', pid)] = dm
            if dm[2]:
                if loaded_keys is None:
                    loaded_keys = {_gpath_key(x.get('path')) for x in graphs}
                if dm[1] is None or _gpath_key(dm[1]) not in loaded_keys:
                    p['graph_file'] = f'graph-history/{pid}.json'


# --- artifact history (plan.md section A2 / A7) ---
_INDEX_SCHEMA = 'harness-monitor-files/v1'
_HEX = re.compile(r'^[0-9a-fA-F]+$')


def _git(gitdir, repo, *args):
    """stdout text of one read-only git call (log / format-patch / diff only), or None on any error (DA-1)."""
    argv = ['git', '-c', 'safe.directory=*', '--git-dir', str(gitdir), '--work-tree', str(repo), *args]
    try:
        r = subprocess.run(argv, env={**os.environ, 'GIT_OPTIONAL_LOCKS': '0'}, timeout=30, capture_output=True)
    except (OSError, subprocess.SubprocessError):
        return None
    if getattr(r, 'returncode', 0) != 0:
        return None
    out = r.stdout
    return out.decode('utf-8', 'replace') if isinstance(out, (bytes, bytearray)) else (out or '')


class _Store:
    """Writes under `<out>/files/` and keeps `index['bytes']` equal to the on-disk size of every referenced file."""

    def __init__(self, root, index):
        self.root, self.index = root, index

    def _size(self, stored):
        try:
            return (self.root / stored).stat().st_size
        except OSError:
            return 0

    def drop(self, stored):
        if not stored:
            return
        n = self._size(stored)
        try:
            (self.root / stored).unlink()
        except OSError:
            return
        self.index['bytes'] = max(0, self.index['bytes'] - n)

    def put(self, stored, data):
        """True when `data` was written to `stored`. Off or capped history (or a write that would pass the cap, which
        makes history `capped`, sticky) writes nothing and removes a stale earlier file at that path."""
        old = self._size(stored)
        idx = self.index
        if idx['history'] == 'on' and idx['bytes'] - old + len(data) > idx['cap_mb'] * 2 ** 20:
            idx['history'] = 'capped'
        if idx['history'] != 'on':
            self.drop(stored)
            return False
        _atomic_write(self.root / stored, data)
        idx['bytes'] += len(data) - old
        return True


def _no_git(base_sha):
    return dict(available=False, head_seen=None, tool_t_seen=0.0, index_sig=None, base_sha=base_sha, commits=[],
                worktree=None, pin=None, build=None)


def _dump(index):
    return json.dumps(index, ensure_ascii=False, sort_keys=True)


def _load_index(path):
    try:
        d = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    if (isinstance(d, dict) and d.get('schema') == _INDEX_SCHEMA and isinstance(d.get('files'), dict)
            and isinstance(d.get('git'), dict) and isinstance(d.get('bytes'), int)):
        return d
    return None


def _capture_files(store, index, src, now):
    files = index['files']
    for f in src.get('files') or []:
        rel, ap = f['rel'], f['abs']
        ent = files.get(rel)
        try:
            sig = list(_stat_sig(ap))
        except OSError:
            continue
        if ent is not None and ent.get('sig') == sig:
            ent['versioned'], ent['owner'] = bool(f['versioned']), f['owner']
            continue
        try:
            data = Path(ap).read_bytes()
        except OSError:
            continue
        sha = hashlib.sha256(data).hexdigest()
        if ent is None:
            ent = files[rel] = dict(versioned=bool(f['versioned']), owner=f['owner'], sig=sig, versions=[])
        ent['versioned'], ent['owner'], ent['sig'] = bool(f['versioned']), f['owner'], sig
        vers = ent['versions']
        if vers and vers[-1].get('sha256') == sha:
            continue
        rev = (vers[-1]['rev'] if vers else 0) + 1
        stored = f'task/{rel}/' + (f'r{rev}' if ent['versioned'] else 'latest')
        v = dict(rev=rev, sha256=sha, size=len(data), binary=b'\0' in data[:8192],
                 captured_at=time.time() if now is None else now, stored=None)
        if store.put(stored, data):
            v['stored'] = stored
        if ent['versioned']:
            vers.append(v)
        else:
            ent['versions'] = [v]


def _git_reset(store, g, base_sha):
    for c in g.get('commits') or []:
        store.drop(c.get('stored'))
    for k in ('worktree', 'pin', 'build'):
        store.drop((g.get(k) or {}).get('stored'))
    g.clear()
    g.update(_no_git(base_sha))


def _diff_row(store, stored, text):
    added, deleted = artifacts.parse_counts(text)
    return dict(added=added, deleted=deleted, stored=stored if store.put(stored, text.encode('utf-8')) else None)


def _capture_git(store, index, src, memo):
    """plan section A7 "Git states": D6 configuration states reset; an unreadable head changes nothing; a git failure
    keeps every prior row and stored file (phase 1 runs all git calls and holds the outputs, phase 2 applies them)."""
    g = index['git']
    gitdir, repo, head, base = src.get('gitdir'), src.get('repo'), src.get('head'), src.get('base_sha')
    if not (gitdir and repo and base and not str(base).startswith('-') and shutil.which('git')):
        memo.pop('git_fail', None)
        _git_reset(store, g, base)
        return
    if not head or str(head).startswith('-'):
        return
    try:
        isig = list(_stat_sig(Path(gitdir) / 'index'))
    except OSError:
        isig = None
    tool_t = src.get('tool_t') or 0.0
    key = (head, base, tool_t, isig, src.get('pin'))
    if (memo.get('git_fail') or {}).get('key') == key:
        return

    def fail(cmd):
        memo['git_fail'] = dict(key=key, cmd=cmd)

    head_changed = head != g.get('head_seen') or base != g.get('base_sha')
    plan, build_text = None, None
    if head_changed:
        log = _git(gitdir, repo, 'log', '--reverse', '--format=%x1e%H%x1f%ct%x1f%s', f'{base}..{head}')
        if log is None:
            return fail('log')
        old = {c['sha']: c for c in g.get('commits') or []}
        plan = []
        for rec in log.split('\x1e'):
            parts = rec.strip().split('\x1f', 2)
            if len(parts) != 3 or not _HEX.match(parts[0]):
                continue
            sha = parts[0]
            if sha in old:
                plan.append((old.pop(sha), None))
                continue
            patch = _git(gitdir, repo, 'format-patch', '-1', '--stdout', sha)
            if patch is None:
                return fail('format-patch')
            try:
                t = float(parts[1])
            except ValueError:
                t = 0.0
            plan.append((dict(sha=sha, subject=parts[2], time=t), patch))
        build_text = _git(gitdir, repo, 'diff', base, head)
        if build_text is None:
            return fail('diff')
    work_text = None
    do_work = head_changed or tool_t > (g.get('tool_t_seen') or 0.0) or isig != g.get('index_sig')
    if do_work:
        work_text = _git(gitdir, repo, 'diff', 'HEAD')
        if work_text is None:
            return fail('diff')
    memo.pop('git_fail', None)
    if head_changed:
        rows = []
        for row, patch in plan:
            if patch is not None:
                a, d = artifacts.parse_counts(patch)
                stored = f"commits/{row['sha']}.patch"
                row.update(added=a, deleted=d, stored=stored if store.put(stored, patch.encode('utf-8')) else None)
            rows.append(row)
        for c in old.values():
            store.drop(c.get('stored'))
        g['commits'] = rows
        store.drop((g.get('build') or {}).get('stored'))
        g['build'] = _diff_row(store, 'build.diff', build_text)
    if do_work:
        store.drop((g.get('worktree') or {}).get('stored'))
        g['worktree'] = _diff_row(store, 'worktree.diff', work_text) if work_text.strip() else None
        g['tool_t_seen'], g['index_sig'] = tool_t, isig
    g['available'], g['head_seen'], g['base_sha'] = True, head, base
    _capture_pin(store, g, src, memo, gitdir, repo)


def _capture_pin(store, g, src, memo, gitdir, repo):
    s = src.get('pin')
    cur = g.get('pin')
    if cur and cur.get('sha') == s:
        return
    if cur:
        store.drop(cur.get('stored'))
        g['pin'] = None
    failed = memo.setdefault('pin_failed', set())
    if not s or s in failed or not _HEX.match(str(s)):
        return
    patch = _git(gitdir, repo, 'format-patch', '-1', '--stdout', s)
    if patch is None:
        failed.add(s)
        return
    stored = f'pin/{s}.patch'
    g['pin'] = dict(sha=s, stored=stored if store.put(stored, patch.encode('utf-8')) else None)


def write_artifact_history(out, src, memo, history='on', cap_mb=200.0, now=None, git=True):
    """Capture the task's catalogued files and the repo's git patches under `<out>/files/`; returns the index it wrote.

    `memo` (owned by State) caches the index and is rebuilt from `files/index.json` when empty. Files are stat-checked
    first and hashed only when (size, mtime_ns) changed; git runs only under plan section A7's conditions, so an idle
    poll hashes, reads and spawns nothing. `git=False` skips the git rows (files-only capture)."""
    root = Path(out) / 'files'
    if 'index' not in memo:
        loaded = _load_index(root / 'index.json')
        memo['index'] = loaded or dict(schema=_INDEX_SCHEMA, history='on', bytes=0, cap_mb=cap_mb, files={},
                                       git=_no_git(src.get('base_sha')))
        memo['dump'] = _dump(loaded) if loaded else None
    index = memo['index']
    index['cap_mb'] = float(cap_mb)
    index['history'] = 'off' if history == 'off' else ('capped' if index.get('history') == 'capped' else 'on')
    store = _Store(root, index)
    task = src.get('task')
    if task:  # the store is bound to one task: a rebinding drops the old task's stored files (RT-11)
        if index.get('task') not in (None, task):
            for ent in index['files'].values():
                for v in ent.get('versions') or []:
                    store.drop(v.get('stored'))
            index['files'] = {}
        index['task'] = task
    _capture_files(store, index, src, now)
    if git:
        _capture_git(store, index, src, memo)
    d = _dump(index)
    if d != memo.get('dump') or not (root / 'index.json').is_file():
        _atomic_write(root / 'index.json', d)
        memo['dump'] = d
    return index


class State:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out)
        self.lock = threading.Lock()
        self.body = None
        self.generated_at = None
        self.collect_ms = 0
        self.last_collect_s = 0.0
        self.cpu_hist = []  # CPU seconds per collect (process_time delta), for backoff_cost
        self.log_f = None
        self.ghist = {}
        self.ahist = {}
        self.git_fail_logged = None  # key of the last `artifact git capture failed` line
        self.last_src = None  # artifact_sources of the last collect (D15 tick)
        self.tx_off = 0  # main transcript size seen by the last capture / tick
        self.pub = None  # (stored paths, index keys, task_dir) published for the /files/ route

    def log(self, msg):
        line = time.strftime('%Y-%m-%d %H:%M:%S ') + str(msg)
        try:
            if self.log_f is None:
                self.out.mkdir(parents=True, exist_ok=True)
                self.log_f = open(self.out / 'server.log', 'a', encoding='utf-8')
            self.log_f.write(line + '\n')
            self.log_f.flush()
        except Exception:
            pass

    def placeholder(self):
        snap = dict(schema=collect.SCHEMA, generated_at=time.time(), collect_ms=0,
                    mode='dump' if self.args.dump else ('local' if self.args.projects_dir else 'live'), warnings=['first collect pending'],
                    refresh_s=float(self.args.interval))
        for k, fn in collect.DEFAULTS.items():
            snap[k] = fn(None)
        return json.dumps(snap).encode('utf-8')

    def capture_artifacts(self, src, git):
        """One write_artifact_history call with the CLI settings, then publish the /files/ allow-set (loop thread only)."""
        idx = write_artifact_history(self.out, src, self.ahist, history=getattr(self.args, 'artifact_history', 'on'),
                                     cap_mb=getattr(self.args, 'artifact_history_max_mb', 200.0), git=git)
        gf = self.ahist.get('git_fail')
        if gf is None:
            self.git_fail_logged = None
        elif gf['key'] != self.git_fail_logged:
            self.git_fail_logged = gf['key']
            self.log(f"artifact git capture failed: {gf['cmd']}")
        with self.lock:
            self.pub = _allow_set(idx) + (src.get('task_dir'),)

    def files_allow(self):
        """(stored paths, index keys, task_dir) copied under the lock; before the first capture, from files/index.json."""
        with self.lock:
            pub = self.pub
        if pub is not None:
            return pub
        idx = _load_index(self.out / 'files' / 'index.json')
        return _allow_set(idx) + (None,) if idx else (frozenset(), frozenset(), None)

    def backoff_s(self):
        return backoff_cost(self.cpu_hist)

    def collect_once(self):
        t = time.time()
        c0 = time.process_time()
        ctx = collect.load_ctx(self.args)
        if ctx is not None:
            ctx.final = bool(getattr(self.args, 'once', False))  # final render only: pr_section may run the git fallback
        if ctx is not None:  # plan.md section A7 steps 2-3: capture before the snapshot reads the index
            try:
                src = collect.artifact_sources(ctx)
                with self.lock:
                    self.last_src = src
                try:
                    if src.get('main_tx'):
                        self.tx_off = Path(src['main_tx']).stat().st_size
                except OSError:
                    pass
                self.capture_artifacts(src, True)
            except Exception as e:
                self.log(f'artifact history failed: {type(e).__name__}: {e}')
        snap = collect.build_snapshot(ctx)
        self.last_collect_s = time.time() - t
        self.cpu_hist = (self.cpu_hist + [time.process_time() - c0])[-4:]
        snap['collect_ms'] = int(self.last_collect_s * 1000)
        snap['refresh_s'] = next_interval(self.args.interval, self.backoff_s())
        self.log('collect %d ms (cpu %d ms), wait %d s' % (snap['collect_ms'], int(self.cpu_hist[-1] * 1000), snap['refresh_s']))
        try:
            write_graph_history(self.out, snap, self.ghist)
        except Exception as e:
            self.log(f'graph-history failed: {type(e).__name__}: {e}')
        body = json.dumps(snap, ensure_ascii=False).encode('utf-8')
        self.out.mkdir(parents=True, exist_ok=True)
        tmp = self.out / f'snapshot.json.{os.getpid()}.tmp'
        try:
            with open(tmp, 'wb') as f:
                f.write(body)
            os.replace(tmp, self.out / 'snapshot.json')
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise
        with self.lock:
            self.body = body
            self.generated_at = snap.get('generated_at')
            self.collect_ms = snap.get('collect_ms', 0)
        return snap

    def safe_collect(self):
        try:
            self.collect_once()
        except Exception as e:
            self.log(f'collect failed: {type(e).__name__}: {e}')


def _allow_set(idx):
    """(every `stored` path, every file key) the index references."""
    stored = {v['stored'] for e in idx['files'].values() for v in e.get('versions') or [] if v.get('stored')}
    g = idx['git']
    stored.update(c['stored'] for c in g.get('commits') or [] if c.get('stored'))
    stored.update(r['stored'] for r in (g.get('worktree'), g.get('pin'), g.get('build')) if r and r.get('stored'))
    return frozenset(stored), frozenset(idx['files'])


def _ctype(name, data):
    """Content-Type of a served file: JS / CSS / JSON by suffix, octet-stream for binary, else UTF-8 text."""
    if name.endswith('.js'):
        return 'application/javascript'
    if name.endswith('.css'):
        return 'text/css'
    if b'\0' in data[:8192]:
        return 'application/octet-stream'
    return 'application/json' if name == 'index.json' else 'text/plain; charset=utf-8'


NOTIFY_READ_MAX = 8 * 2 ** 20  # D15: at most this many appended transcript bytes are scanned per tick


def notify_tick(state):
    """D15: scan only the main-transcript bytes appended since the last look; on an agent-return needle run a
    files-only capture (no git, no snapshot rebuild). True when a capture ran."""
    with state.lock:
        src = state.last_src
    tx = src.get('main_tx') if src else None
    if not tx:
        return False
    try:
        size = Path(tx).stat().st_size
        off = state.tx_off if state.tx_off <= size else 0
        if size == off:
            state.tx_off = size
            return False
        start = max(off, size - NOTIFY_READ_MAX)
        with open(tx, 'rb') as f:
            f.seek(start)
            data = f.read(size - start)
        state.tx_off = size
        if not any(n in data for n in collect._NOTIFY_NEEDLES):
            return False
        # last_src.files predates the agent's return: relist the task dir (listdir only, no hashing) so a new file is seen
        state.capture_artifacts(dict(src, files=artifacts.catalogue(src.get('task_dir'))), False)
        return True
    except Exception as e:
        state.log(f'notify tick failed: {type(e).__name__}: {e}')
        return False


def _page_sha():
    """First 12 hex of sha256 over the raw INDEX bytes (cached by path, mtime_ns and size); None when INDEX is unreadable."""
    global _page_cache
    try:
        st = INDEX.stat()
        key = (str(INDEX), st.st_mtime_ns, st.st_size)
        if _page_cache[0] != key:
            _page_cache = (key, hashlib.sha256(INDEX.read_bytes()).hexdigest()[:12])
        return _page_cache[1]
    except OSError:
        return None


def make_handler(state):
    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *a):
            state.log('http ' + fmt % a)

        def _send(self, code, body, ctype, nostore=False, served_at=False, page_sha=None):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            if nostore:
                self.send_header('Cache-Control', 'no-store')
            if served_at:  # server clock at send time: the page ages generated_at on this clock, not the viewer's
                self.send_header('X-Served-At', f'{time.time():.3f}')
            if page_sha:  # the page code the server would serve now; a tab whose meta differs reloads itself
                self.send_header('X-Page-Sha', page_sha)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split('?', 1)[0]
            if path in ('/', '/index.html'):
                try:
                    body = INDEX.read_bytes()
                    sha = hashlib.sha256(body).hexdigest()[:12]
                    body = body.replace(_PAGE_META, b'<meta name="monitor-page-sha" content="' + sha.encode() + b'">', 1)
                    self._send(200, body, 'text/html; charset=utf-8', True)
                except OSError:
                    self._send(404, b'index.html missing', 'text/plain')
            elif path == '/api/state':
                with state.lock:
                    body = state.body
                self._send(200, body or state.placeholder(), 'application/json', True, served_at=True, page_sha=_page_sha())
            elif path == '/api/health':
                with state.lock:
                    h = dict(ok=True, generated_at=state.generated_at, collect_ms=state.collect_ms,
                             session_id=getattr(state.args, 'session_id', None))
                self._send(200, json.dumps(h).encode('utf-8'), 'application/json', True)
            elif _HIST_ROUTE.match(path):
                f = state.out / 'graph-history' / (_HIST_ROUTE.match(path).group(1) + '.json')
                try:
                    self._send(200, f.read_bytes(), 'application/json', True)
                except OSError:
                    self._send(404, b'not found', 'text/plain')
            elif _FILES_ROUTE.match(path):
                self._serve_files(urllib.parse.unquote(_FILES_ROUTE.match(path).group(1)))
            elif _VENDOR_ROUTE.match(path):
                self._serve_vendor(urllib.parse.unquote(_VENDOR_ROUTE.match(path).group(1)))
            elif _CAPTURE_ROUTE.match(path):
                m = _CAPTURE_ROUTE.match(path)
                self._serve_capture(urllib.parse.unquote(m.group(1)), urllib.parse.unquote(m.group(2)))
            else:
                self._send(404, b'not found', 'text/plain')

        def _serve_file(self, f, root):
            """200 with `f`'s bytes when its resolved path lies inside `root`, else 404 (DA-3)."""
            try:
                rp = f.resolve()
                if not (rp.is_file() and rp.is_relative_to(root.resolve())):
                    raise OSError('outside')
                data = rp.read_bytes()
            except (OSError, ValueError):
                self._send(404, b'not found', 'text/plain')
                return
            self._send(200, data, _ctype(rp.name, data), True)

        def _serve_files(self, p):
            if p == 'index.json':
                self._serve_file(state.out / 'files' / 'index.json', state.out / 'files')
                return
            stored, rels, task_dir = state.files_allow()
            if p.startswith('current/'):
                rel = p[len('current/'):]
                if rel in rels and task_dir is not None:
                    self._serve_file(Path(task_dir) / rel, Path(task_dir))
                    return
            elif p in stored:
                self._serve_file(state.out / 'files' / p, state.out / 'files')
                return
            self._send(404, b'not found', 'text/plain')

        def _serve_capture(self, root, rel):
            """DA-14: a file below `<task_dir>/runs/<root>` (any depth), `<root>` ending `-capture`; else 404."""
            task_dir = state.files_allow()[2]
            if (task_dir is None or not root.endswith('-capture') or root in ('.', '..')
                    or '/' in root or '\\' in root or '\x00' in root or '\x00' in rel):
                self._send(404, b'not found', 'text/plain')
                return
            runs = Path(task_dir) / 'runs'
            croot = runs / root
            try:
                if croot.resolve().parent != runs.resolve():
                    raise OSError('outside')
            except (OSError, ValueError):
                self._send(404, b'not found', 'text/plain')
                return
            self._serve_file(croot / rel, croot)

        def _serve_vendor(self, name):
            if _VENDOR_NAME.match(name) and not name.startswith('.'):
                self._serve_file(VENDOR / name, VENDOR)
            else:
                self._send(404, b'not found', 'text/plain')

    return H


def sweep_stale_tmp(out, max_age_s=600):
    """Delete snapshot temp files left by killed monitors (not ours, older than max_age_s; best effort)."""
    own = f'snapshot.json.{os.getpid()}.tmp'
    try:
        for p in Path(out).glob('snapshot.json.*.tmp'):
            try:
                if p.name != own and time.time() - p.stat().st_mtime > max_age_s:
                    p.unlink()
            except OSError:
                pass
    except OSError:
        pass


FINAL_JOIN_S = 120  # how long main waits for the collect thread before skipping the final collect


# set by main(); a caller on another thread may .set() it to stop the server (no SIGINT on Windows threads)
STOP = threading.Event()


def main(argv=None, on_ready=None, post_parse=None):
    args = parse_args(argv, post_parse)
    state = State(args)
    sweep_stale_tmp(state.out)
    lower_priority()
    if args.once:
        state.collect_once()
        return 0
    if args.laiath and Path(args.laiath).is_dir():
        try:
            flow = json.loads((_HERE / 'flow.json').read_text(encoding='utf-8'))
            a = flow_verify.assess(flow, args.laiath)
            for d in a['drift']:
                state.log(f"flow drift ({a['kind']}, {a['severity']}): " + d)
        except Exception as e:
            state.log(f'flow verify failed: {e}')
    stop = STOP
    stop.clear()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, lambda *_: stop.set())
        except ValueError:  # not the main thread
            pass
    bind_host = args.host.strip('[]') if args.host else '127.0.0.1'
    tls = bool(args.tls_cert and args.tls_key)
    if bind_host not in LOOPBACK_HOSTS and not tls:
        print(f'error: refusing to bind harness monitor to non-loopback address {bind_host} without TLS; '
              'pass --tls-cert and --tls-key', file=sys.stderr, flush=True)
        return 2
    tls_ctx = None
    if tls:
        try:
            tls_ctx = make_tls_context(args.tls_cert, args.tls_key)
        except (ssl.SSLError, OSError, ValueError) as e:
            print(f'error: cannot load TLS cert/key ({args.tls_cert}, {args.tls_key}): {e}', file=sys.stderr, flush=True)
            return 2

    class _TLSMixin:
        # The handshake runs per connection in its own thread (not in accept), so one bad client never blocks or kills the server.
        def get_request(self):
            sock, addr = super().get_request()
            if tls_ctx is None:
                return sock, addr
            sock.settimeout(10.0)
            try:
                return tls_ctx.wrap_socket(sock, server_side=True, do_handshake_on_connect=False), addr
            except OSError:
                sock.close()
                raise

        def finish_request(self, request, client_address):
            if tls_ctx is not None:
                try:
                    request.do_handshake()
                except (ssl.SSLError, OSError) as e:
                    print(f'TLS handshake failed from {client_address[0]}: {e}', file=sys.stderr, flush=True)
                    return
            super().finish_request(request, client_address)

    class _HTTPServer(_TLSMixin, ThreadingHTTPServer):
        pass

    if ':' in bind_host:
        class _V6HTTPServer(_HTTPServer):
            address_family = socket.AF_INET6
        srv_cls = _V6HTTPServer
    else:
        srv_cls = _HTTPServer
    httpd = srv_cls((bind_host, args.port), make_handler(state))
    httpd.daemon_threads = True
    state.log(f'listening on {httpd.server_address[1]} max_hours={args.max_hours}')
    print(f'listening on {httpd.server_address[1]}', flush=True)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    if on_ready is not None:
        url_host = f'[{bind_host}]' if ':' in bind_host else bind_host
        on_ready(f'{"https" if tls else "http"}://{url_host}:{httpd.server_address[1]}/')
    deadline = time.time() + args.max_hours * 3600.0

    def loop():
        while not stop.is_set():
            state.safe_collect()
            try:
                _ko_mirror_tick(state, args)
            except Exception as e:
                state.log(f'ko-mirror failed: {type(e).__name__}: {e}')
            end = time.monotonic() + next_interval(args.interval, state.backoff_s())
            while end - time.monotonic() > 0:  # D15: wait in slices of at most 5 s, scanning the transcript tail between
                if stop.wait(min(5.0, end - time.monotonic())):
                    return
                notify_tick(state)

    th = threading.Thread(target=loop, daemon=True)
    th.start()
    while not stop.is_set() and time.time() < deadline:
        stop.wait(1.0)
    stop.set()
    th.join(timeout=FINAL_JOIN_S)
    if th.is_alive():
        state.log('final collect skipped: collect thread still running')
    else:
        state.safe_collect()
    httpd.shutdown()
    state.log('exit')
    return 0


if __name__ == '__main__':
    sys.exit(main())
