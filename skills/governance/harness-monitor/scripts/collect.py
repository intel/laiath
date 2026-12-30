# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""harness-monitor collector core (read-only): Ctx, layout, transcript helpers, header section.

Every input is opened `r`/`rb`; `hra_lib.find_layout` is called only in dump mode.
Section builders never raise: failures are appended to `ctx.warnings`.
"""
import json
import os
import re
import sys
import time
from collections import Counter
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

_HERE = Path(__file__).resolve().parent
_HRA = str(_HERE.parents[1] / 'harness-run-analysis' / 'scripts')
if _HRA not in sys.path:
    sys.path.append(_HRA)
import hra_lib  # noqa: E402
import llm_backend  # noqa: E402
import pr_lines  # noqa: E402
import pricing  # noqa: E402

SCHEMA = 'harness-monitor/v1'
# Auxiliary telemetry source list (kept in sync with the external analyzer's telemetry module).
AUX_SOURCES = {"generate_session_title", "quota", "haiku_summary"}
RUNNING_STALE_S = 600
PROGRESS_WARN_S = 1200
PROGRESS_STALL_S = 2700
RECOVER_STALE_S = 540  # 420 recover budget + 60 + 60
# External run: the run harness creates the task dir (`task.py create`) just BEFORE it stamps
# resolve_start, so the harness's own task.json predates resolve_start by a fraction of a second (#59: 0.12 s).
TASK_PRESTART_SLACK_S = 300


@dataclass
class Ctx:
    args: object
    layout: dict
    run: object
    task_dir: object
    now: float
    path_map: list
    warnings: list = field(default_factory=list)
    resolve_start: float = None
    mode: str = 'live'
    cache: dict = field(default_factory=dict)
    final: bool = False  # server.py --once (final render): lets pr_section use the local git fallback


# ----------------------------------------------------------------------------- paths

def parse_path_map(spec):
    """'A=B,C=D' (or a list of pairs) -> [(A, B), ...] with '/' separators."""
    if not spec:
        return []
    if isinstance(spec, str):
        spec = [s.split('=', 1) for s in spec.split(',') if '=' in s]
    return [(str(a).replace('\\', '/').rstrip('/'), str(b)) for a, b in spec]


def map_path(p, path_map):
    """Rewrite a recorded container path through the path map; unmatched paths pass through."""
    s = str(p).replace('\\', '/')
    for src, dst in parse_path_map(path_map):
        if s == src or s.startswith(src + '/'):
            return Path(dst.rstrip('/\\') + s[len(src):])
    return Path(str(p))


# ----------------------------------------------------------------------------- loading

def _rjson(p):
    try:
        if p is None or not Path(p).is_file():
            return None
        with open(p, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def _mtime(p):
    try:
        return Path(p).stat().st_mtime
    except Exception:
        return None


def _local_events(home):
    """events.ndjson of the local OTEL collector: the home default, else the DATA_DIR its script declares."""
    cands = [home / '.claude' / 'telemetry_local']
    try:
        txt = (home / '.claude' / 'scripts' / 'local_otel_collector.py').read_text(encoding='utf-8')
        m = re.search(r'''^DATA_DIR\s*=\s*Path\(["']([^"']+)["']\)''', txt, re.M)
        if m:
            cands.append(Path(m.group(1)).expanduser())
    except OSError:
        pass
    found = [(t, f) for d in cands for f in [d / 'events.ndjson'] for t in [_mtime(f)] if t is not None]
    return max(found)[1] if found else None


def _norm_cwd(c):
    return str(c).replace(chr(92), '/').casefold()


def _chain_facts(p):
    """Cached per-file facts (fold key 'chainfacts'): continued-in targets, first cwd, first compact_boundary parent, first timestamp."""
    def init():
        return dict(targets=set(), cwd=None, parent=None, ts=None)

    def step(st, rec, i):
        if rec.get('type') == 'continued-in' and rec.get('continuedInSessionId'):
            st['targets'].add(rec['continuedInSessionId'])
        if st['cwd'] is None and rec.get('cwd'):
            st['cwd'] = rec['cwd']
        if st['ts'] is None and isinstance(rec.get('timestamp'), str):
            st['ts'] = rec['timestamp']
        if st['parent'] is None and rec.get('subtype') == 'compact_boundary':
            st['parent'] = rec.get('logicalParentUuid') or ''
    return hra_lib.fold_lines([p], 'chainfacts', init, step)


def _has_uuid(p, uuid):
    def step(st, rec, i):
        if rec.get('uuid') == uuid:
            st['found'] = True
    return hra_lib.fold_lines([p], 'chainuuid:' + uuid, lambda: {'found': False}, step,
                              needles=[uuid.encode('utf-8')])['found']


def chain_link(a, b):
    """True when session file `a` continues into `b`: (1) a's continued-in names b and b is a file, (2) b's first
    compact_boundary logicalParentUuid is a uuid in a, (3) same first cwd. Strict on purpose (plan C-CHAIN)."""
    a, b = Path(a), Path(b)
    if not b.is_file() or not a.is_file():
        return False
    fa = _chain_facts(a)
    if b.stem not in fa['targets']:
        return False
    fb = _chain_facts(b)
    if not fb['parent'] or not _has_uuid(a, fb['parent']):
        return False
    return bool(fa['cwd'] and fb['cwd'] and _norm_cwd(fa['cwd']) == _norm_cwd(fb['cwd']))


def _epoch(ts):
    try:
        return hra_lib._ts(ts) if ts else None
    except ValueError:
        return None


def session_chain(pdir, warnings=None, sid=None):
    """Session files of one project chained across compact, oldest first (plan C-CHAIN). The walk starts from
    `<pdir>/<sid>.jsonl` when `sid` is given (no file yet: empty chain, never another session's file), else from the
    newest-mtime file."""
    files = {f.stem: f for f in Path(pdir).glob('*.jsonl') if _mtime(f) is not None}
    if not files:
        return []
    if sid:
        if str(sid) not in files:
            if warnings is not None:
                warnings.append(f'session {sid}: no transcript in {pdir} yet; showing nothing from other sessions')
            return []
        cur = files[str(sid)]
    else:
        cur = max(files.values(), key=lambda f: (_mtime(f), f.name))
    seen = {cur}
    while True:  # forward to the true head
        nxt = [files[t] for t in sorted(_chain_facts(cur)['targets']) if t in files and files[t] not in seen
               and chain_link(cur, files[t])]
        if not nxt:
            break
        cur = nxt[0]
        seen.add(cur)
    chain = [cur]
    seen = {cur}
    while True:  # backward over valid predecessors
        t0 = _epoch(_chain_facts(cur)['ts'])
        preds = [f for f in files.values() if f not in seen
                 and (m := _mtime(f)) is not None and (t0 is None or m >= t0)
                 and cur.stem in _chain_facts(f)['targets'] and chain_link(f, cur)]
        if len(preds) != 1:
            if preds and warnings is not None:
                warnings.append(f'session chain: {len(preds)} predecessors of {cur.stem}; chain stops there')
            break
        cur = preds[0]
        seen.add(cur)
        chain.insert(0, cur)
    return chain


def main_paths(ctx):
    """Transcript files holding MAIN content, oldest first."""
    ch = ctx.layout.get('main_chain')
    if ch:
        return [Path(p) for p in ch]
    m = ctx.layout.get('main_jsonl')
    return [Path(m)] if m else []


def _epic_run_dir(art):
    """external epic run: the per-session files (resolve_state / resolve_meta / run_config.json) live in
    <artifacts>/epic/sessions/s<k>/, not in <artifacts>. Returns the active session's dir: the `running` session of
    epic/epic_status.json, else the highest-k non-pending one whose dir exists. None for a non-epic layout (a top-level
    resolve_state.json exists, or no epic/epic_status.json)."""
    if art is None or (art / 'resolve_state.json').is_file():
        return None
    st = _rjson(art / 'epic' / 'epic_status.json')
    if not isinstance(st, dict):
        return None
    best = None
    for s in st.get('sessions') or []:
        if not isinstance(s, dict) or not isinstance(s.get('k'), int) or s.get('state') == 'pending':
            continue
        d = art / 'epic' / 'sessions' / f's{s["k"]}'
        if not d.is_dir():
            continue
        if s.get('state') == 'running':
            return d
        if best is None or s['k'] > best[0]:
            best = (s['k'], d)
    return best[1] if best else None


def _live_layout(args, pmap, warnings):
    home = Path(args.home) if getattr(args, 'home', None) else None
    laiath = Path(args.laiath) if getattr(args, 'laiath', None) else None
    art = Path(args.artifacts) if getattr(args, 'artifacts', None) else None
    run = _epic_run_dir(art) or art  # where this run's resolve_state / resolve_meta / run_config.json live
    lay = dict(main_jsonl=None, subagent_dir=None, events=None, resolve_meta=None, run_config=None, task_dir=None, artifacts=art,
               run_dir=run)
    state = _rjson(run / 'resolve_state.json') if run else None
    start = state.get('resolve_start') if isinstance(state, dict) else None
    before = set()
    for b in (state or {}).get('before_sessions') or []:
        before.add(str(map_path(b, pmap)).replace('\\', '/'))
        before.add(str(b).replace('\\', '/'))
    if run and (run / 'resolve_meta.json').is_file():
        lay['resolve_meta'] = run / 'resolve_meta.json'
    if run and (run / 'run_config.json').is_file():
        lay['run_config'] = run / 'run_config.json'
    pdir = getattr(args, 'projects_dir', None)
    if pdir:  # local layout: newest transcript of one project, no resolve_state filter
        sid = getattr(args, 'session_id', None)
        cands = [(m, f) for f in Path(pdir).glob('*.jsonl') for m in [_mtime(f)] if m is not None]
        chain = session_chain(pdir, warnings, sid=sid) if cands else []
        if chain:
            main = chain[-1]
            lay['main_jsonl'] = main
            sd = main.with_suffix('') / 'subagents'
            lay['subagent_dir'] = sd if sd.is_dir() else None
            lay['main_chain'] = chain
            lay['subagent_dirs'] = [d for d in (p.with_suffix('') / 'subagents' for p in chain) if d.is_dir()]
        if home is not None:
            lay['events'] = _local_events(home)
            lay['events_window'] = True  # the shared collector file: fold only from the transcripts' start
    elif home is not None:
        cands = []
        # a finished resolve names its session: later claude runs in the same home (the report step) are not it
        sid = (_rjson(lay['resolve_meta']) or {}).get('session_id') if lay['resolve_meta'] else None
        for f in (home / '.claude' / 'projects').glob('*/*.jsonl'):
            m = _mtime(f)
            if m is None or str(f).replace('\\', '/') in before:
                continue
            if start is not None and m < start:
                continue
            if sid and f.stem == sid:
                cands = [(m, f)]
                break
            cands.append((m, f))
        else:
            if sid and cands:
                warnings.append(f'resolve_meta session {sid} has no transcript; using the newest one')
        if cands:
            main = max(cands)[1]
            lay['main_jsonl'] = main
            sd = main.with_suffix('') / 'subagents'
            lay['subagent_dir'] = sd if sd.is_dir() else None
        lay['events'] = _local_events(home)
        lay['events_window'] = True
    tdo = getattr(args, 'task_dir', None)
    if pdir and tdo:
        lay['task_dir'] = Path(tdo)
        if not lay['task_dir'].is_dir():
            warnings.append(f'task dir does not exist: {tdo}')
    elif tdo:  # --task-dir binds only in local mode; say so instead of rendering an unbound page silently
        warnings.append(f'--task-dir ignored without --projects-dir (no task bound): {tdo}')
    if laiath is not None and not pdir:  # local: load_ctx binds the task once the session start is known
        lay['task_dir'] = _find_task_dir(laiath, pmap, start, slack=TASK_PRESTART_SLACK_S)
    return lay, start


def _abs_dir(txt, base, pmap):
    """Resolve a recorded git path: relative -> under `base`; absolute but missing -> through the path map."""
    p = Path(txt)
    if not (p.is_absolute() or txt.startswith(('/', chr(92)))):
        return Path(os.path.normpath(base / p))
    return p if p.exists() else map_path(txt, pmap)


def git_dirs(repo, pmap=None):
    """(gitdir, commondir) of `repo` from .git files (no git binary), else None; commondir == gitdir without a commondir file."""
    try:
        repo = Path(repo)
        g = repo / '.git'
        if g.is_file():  # worktree / submodule: `gitdir: <path>`
            txt = g.read_text(encoding='utf-8').strip()
            if not txt.startswith('gitdir:'):
                return None
            g = _abs_dir(txt[len('gitdir:'):].strip(), repo, pmap)
        if not g.is_dir():
            return None
        c = g
        if (g / 'commondir').is_file():
            c = _abs_dir((g / 'commondir').read_text(encoding='utf-8').strip(), g, pmap)
        return g, c
    except Exception:
        return None


def git_head(repo, pmap=None):
    """Commit sha of `repo`'s checked-out HEAD, read from .git files (no git binary; worktrees, packed-refs); else None."""
    try:
        gd = git_dirs(repo, pmap)
        if gd is None:
            return None
        g, c = gd
        head = (g / 'HEAD').read_text(encoding='utf-8').strip()
        if not head.startswith('ref:'):
            return head or None
        ref = head[len('ref:'):].strip()
        dirs = [g] if c == g else [g, c]
        for d in dirs:
            if (d / ref).is_file():
                return (d / ref).read_text(encoding='utf-8').strip() or None
        for d in dirs:
            if (d / 'packed-refs').is_file():
                for ln in (d / 'packed-refs').read_text(encoding='utf-8').splitlines():
                    p = ln.split()
                    if len(p) == 2 and p[1] == ref:
                        return p[0]
    except Exception:
        pass
    return None


def _state_dir(root):
    """`<root>/.laiath`."""
    return Path(root) / '.laiath'


def _safe_sid(sid):
    """Same mapping as `_task_pointer._safe` (hooks): [^A-Za-z0-9_-] -> `_`, 64 chars."""
    return re.sub(r'[^A-Za-z0-9_-]', '_', str(sid))[:64]


def _read_pointer_dir(laiath, pmap, cur):
    try:
        if cur.is_file():
            with open(cur, 'r', encoding='utf-8') as f:
                txt = f.read().strip()
            if txt:
                t = txt.replace('\\', '/')
                d = map_path(t, pmap) if (t.startswith('/') or (len(t) > 1 and t[1] == ':')) else laiath / t
                if d.is_dir():
                    return d
    except Exception:
        pass
    return None


def _newest_session_task(laiath, pmap):
    """Task of the most recently written live session pointer `.sessions/*.task` (None when none resolves)."""
    best = None
    for f in (_state_dir(laiath) / '.sessions').glob('*.task'):
        m = _mtime(f)
        d = _read_pointer_dir(laiath, pmap, f)
        if m is not None and d is not None and (best is None or m > best[0]):
            best = (m, d)
    return best[1] if best else None


def _find_task_dir(laiath, pmap, start, bounded=False, slack=0.0, sid=None):
    """The session's pointer `.sessions/<sid>.task` when `sid` is known (never the shared legacy file, never the mtime
    guess: another session's task must not show up); without a sid: legacy `.current-task`, else the newest task.json
    modified at/after `start - slack` (`bounded`: no start -> no fallback)."""
    if sid:
        return _read_pointer_dir(laiath, pmap, _state_dir(laiath) / '.sessions' / (_safe_sid(sid) + '.task'))
    d = _read_pointer_dir(laiath, pmap, _state_dir(laiath) / '.current-task')
    if d is not None:
        return d
    d = _newest_session_task(laiath, pmap)   # session-bound tasks (no legacy pointer in a worktree flow)
    if d is not None:
        return d
    if bounded and start is None:
        return None
    best = None
    for tj in (_state_dir(laiath) / 'tasks').glob('*/task.json'):
        m = _mtime(tj)
        if m is None or (start is not None and m < start - slack):
            continue
        if best is None or m > best[0]:
            best = (m, tj.parent)
    return best[1] if best else None


def _session_task(laiath, pmap, sids):
    """Task of the first session id in `sids` (newest first) that has a live pointer; never a legacy or newest-task fallback."""
    for sid in sids:
        d = _find_task_dir(laiath, pmap, None, sid=sid)
        if d is not None:
            return d
    return None


def _local_sid(lay, args=None):
    """Session id of the monitored session: `args.session_id`, else the main transcript stem when UUID-like, else the env sid, else None (the legacy file and mtime guess then apply)."""
    given = getattr(args, 'session_id', None)
    if given:
        return str(given)
    mj = lay.get('main_jsonl')
    stem = Path(mj).stem if mj else ''
    if re.fullmatch(r'[0-9a-fA-F-]{32,40}', stem or ''):
        return stem
    for k in ('CLAUDE_CODE_SESSION_ID', 'CLAUDE_SESSION_ID', 'LAIATH_SESSION_ID'):   # no transcript stem: the env sid of the calling session
        v = os.environ.get(k, '').strip()
        if v:
            return v
    return None


def _scratch_root():
    """Scratch dir of the monitor: `<LAIATH_TMP_ROOT or <checkout>/.laiath/tmp>/harness-monitor` when this file sits
    in a checkout, else the OS temp dir (a copy of the skill outside a checkout). Created on demand."""
    import tempfile
    base = os.environ.get('LAIATH_TMP_ROOT')
    if not base and (_HERE.parents[3] / '.laiath').is_dir():
        base = str(_HERE.parents[3] / '.laiath' / 'tmp')
    root = Path(base) / 'harness-monitor' if base else Path(tempfile.gettempdir())
    root.mkdir(parents=True, exist_ok=True)
    return root


def default_work(dump):
    """Stable temp extraction dir for a dump when --work is not given."""
    import hashlib
    dump = Path(dump)
    found = None
    try:
        found = hra_lib._find_artifacts(dump)
    except Exception:
        pass
    dirs = [found] if found else [dump, dump / 'artifacts']
    ident = [str(dump.resolve())]
    for name in ('resolve_session_full.tar.gz', 'telemetry_local.tar.gz'):
        for d in dirs:
            try:
                st = (Path(d) / name).stat()
                ident.append(f'{name}:{st.st_size}:{st.st_mtime_ns}')
                break
            except OSError:
                continue
        else:
            ident.append(f'{name}:absent')
    h = hashlib.sha1('|'.join(ident).encode('utf-8')).hexdigest()[:10]
    return str(_scratch_root() / f'harness_monitor_work_{h}')


def _clean_old_work(dump, work):
    """Remove sibling default work dirs of the same dump (stale archive identities)."""
    import shutil
    work = Path(work)
    try:
        want = str(Path(dump).resolve())
        (work / '.hm_dump').write_text(want, encoding='utf-8')
        for d in sorted(work.parent.glob('harness_monitor_work_*'), key=lambda x: '.partial-' not in x.name):
            if d == work or not d.is_dir():
                continue
            owner = work.parent / d.name.split('.partial-')[0]
            try:
                if (owner / '.hm_dump').read_text(encoding='utf-8') == want:
                    shutil.rmtree(d, ignore_errors=True)
            except (OSError, ValueError):
                continue
    except (OSError, ValueError):
        pass


def load_ctx(args):
    warnings = []
    pmap = parse_path_map(getattr(args, 'path_map', None))
    now = getattr(args, 'now', None)
    now = float(now) if now is not None else time.time()
    dump = getattr(args, 'dump', None)
    start = None
    mode = 'live'
    lay = {}
    try:
        if dump:
            mode = 'dump'
            explicit_work = getattr(args, 'work', None)
            work = explicit_work or default_work(dump)
            try:
                lay = hra_lib.find_layout(dump, work, extract=True)
                if not explicit_work:
                    _clean_old_work(dump, work)
            except Exception as e:
                warnings.append(f'layout: {type(e).__name__}: {e}')
                lay = hra_lib.find_layout(dump, work, extract=False)
            art = lay.get('artifacts')
            state = _rjson(Path(art) / 'resolve_state.json') if art else None
            start = state.get('resolve_start') if isinstance(state, dict) else None
        else:
            lay, start = _live_layout(args, pmap, warnings)
            if getattr(args, 'projects_dir', None):
                mode = 'local'
                if getattr(args, 'task_dir', None):
                    warnings.append('local mode: flow/header come from the latest session in the projects dir; '
                                    '--task only selects subtasks/validation')
    except Exception as e:
        warnings.append(f'layout: {type(e).__name__}: {e}')
    run = None
    try:
        run = hra_lib.load_run(lay)
    except Exception as e:
        warnings.append(f'load_run: {type(e).__name__}: {e}')
    mark_notified(run, lay.get('main_chain') or lay.get('main_jsonl'))
    if mode == 'dump' and not lay.get('main_jsonl') and not lay.get('subagent_dir'):
        warnings.append('dump: no transcripts found (cost/problems/flow will be empty)')
    if mode == 'local' and not getattr(args, 'task_dir', None) and getattr(args, 'laiath', None):
        # no --task: the session pointer (sid of the transcript), else legacy .current-task, else only a task.json touched since this session started (never an older task)
        t0 = run.t0 if lay.get('main_jsonl') and run is not None and run.t0 else None
        sid = _local_sid(lay, args)
        if getattr(args, 'session_id', None):  # bound monitor: chain stems newest to oldest, then the launching sid
            stems = [Path(p).stem for p in reversed(lay.get('main_chain') or [])]
            lay['task_dir'] = _session_task(Path(args.laiath), pmap, stems + [sid])
        else:
            lay['task_dir'] = _find_task_dir(Path(args.laiath), pmap, t0, bounded=True, sid=sid)
        if run is not None:
            run.task_dir = lay['task_dir']
        if lay['task_dir'] is not None and not sid and _find_task_dir(Path(args.laiath), pmap, None, bounded=True) is None:
            warnings.append(f"task: no session pointer; {lay['task_dir'].name} = newest task.json modified this session")
    td = lay.get('task_dir')
    if start is None and run is not None and run.t0:
        start = run.t0
    return Ctx(args=args, layout=lay, run=run, task_dir=Path(td) if td else None, now=now, path_map=pmap,
               warnings=warnings, resolve_start=start, mode=mode)


# ----------------------------------------------------------------------------- transcript helpers

def agent_path(ctx, aid):
    """Transcript path of an agent (MAIN = main jsonl); None when absent."""
    if aid == 'MAIN':
        p = ctx.layout.get('main_jsonl')
    else:
        for sd in reversed(ctx.layout.get('subagent_dirs') or [ctx.layout.get('subagent_dir')]):
            p = Path(sd) / f'agent-{aid}.jsonl' if sd else None
            if p and p.is_file():
                return p
        return None
    return Path(p) if p and Path(p).is_file() else None


_FP_CACHE = {}


def _text_blocks(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return '\n'.join(b.get('text', '') for b in content if isinstance(b, dict) and b.get('type') == 'text')
    return ''


def first_prompt(path):
    """Text of the first `user` record of a transcript ('' when absent); cached per (path, size)."""
    if path is None:
        return ''
    try:
        key = (str(path), Path(path).stat().st_size)
    except Exception:
        return ''
    if key in _FP_CACHE:
        return _FP_CACHE[key]
    out = ''
    try:
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if d.get('type') == 'user':
                    out = _text_blocks((d.get('message') or {}).get('content'))
                    break
    except Exception:
        out = ''
    _FP_CACHE[key] = out
    return out


def handback(agent):
    """`message` input of the last SubagentHandback tool_use, else None."""
    for _t, name, inp, _mid in reversed(agent.seq):
        if name == 'SubagentHandback':
            return (inp or {}).get('message') or ''
    return None


def _texts_step(st, d, _i):
    if d.get('type') == 'assistant':
        ts = (_its(d['timestamp']) or 0) if d.get('timestamp') else None
        st.append((ts, _text_blocks((d.get('message') or {}).get('content'))))


def agent_texts(path):
    """[(epoch or None, raw text)] of every assistant record of a transcript, in file order (empty texts and records
    without a timestamp included); one incremental fold per path (plan C-TEXT). Read-only for callers."""
    try:
        return hra_lib.fold_lines([path], 'texts', list, _texts_step)
    except Exception:
        return []


def last_text(path):
    """Last assistant text block of a transcript ('' when absent); fallback for agents with no SubagentHandback."""
    for _ts, txt in reversed(agent_texts(path)):
        if txt.strip():
            return txt.strip()
    return ''


def text_before(path, t):
    """All assistant text blocks of a transcript stamped before epoch `t` (an agent's messages while it was still working)."""
    return chr(10).join(txt for ts, txt in agent_texts(path) if ts is not None and ts < t)


RUNNING_PENDING_TOOL_S = 1260  # one foreground Bash (<= 600 s cap) can outlast the transcript-quiet window twice over


NOTIFY_SLACK_S = 2.0
_NOTIFY_RE = re.compile(r'<task-id>\s*([0-9A-Za-z]+)\s*</task-id>(.*?)(?:</task-notification>|$)', re.S)
_STATUS_RE = re.compile(r'<status>\s*([A-Za-z_-]+)\s*</status>')
_AGENT_ID_RE = re.compile(r'agentId:\s*([0-9A-Za-z]+)')


_STOPPED_RE = re.compile(r'\d+ background agents? (?:was|were) stopped by the user: ')


def _mark_stopped(run, txt, t):
    """`N background agents were stopped by the user: "<desc>", ...` -> notified_at on every unnotified agent of
    those descriptions that started before the record."""
    m = _STOPPED_RE.match(txt)
    if not m:
        return
    descs = set(re.findall(r'"([^"]*)"', txt[m.end():].split('\n', 1)[0]))
    for a in run.agents.values():
        if a.desc in descs and a.t0 and a.t0 < t and getattr(a, 'notified_at', None) is None:
            a.notified_at = t


def _notify_step(acts, d, _i):
    """Fold step: the finish signals of one main-transcript record, as ('stop', text, t) / ('done', agent id, t)."""
    if not d.get('timestamp'):
        return
    t = _its(d['timestamp'])
    if d.get('type') == 'attachment':
        att = d.get('attachment') or {}
        pr = att.get('prompt') if att.get('type') == 'queued_command' else None
        pr = _text_blocks(pr) if isinstance(pr, list) else pr
        if isinstance(pr, str) and t is not None:
            acts.append(('stop', pr, t))
        return
    if d.get('type') != 'user':
        return
    c = (d.get('message') or {}).get('content')
    texts = []
    if isinstance(c, str):
        texts.append((c, False))
    elif isinstance(c, list):
        for b in c:
            if not isinstance(b, dict):
                continue
            if b.get('type') == 'text':
                texts.append((str(b.get('text') or ''), False))
            elif b.get('type') == 'tool_result':
                texts.append((_text_blocks(b.get('content')), True))
    for txt, is_res in texts:
        if t is None:
            continue
        if is_res:
            m = _AGENT_ID_RE.search(txt)
            if m and 'Async agent launched' not in txt[:200]:
                acts.append(('done', m.group(1), t))
        elif _STOPPED_RE.match(txt.lstrip()):
            acts.append(('stop', txt.lstrip(), t))
        elif '<task-notification>' in txt:
            for m in _NOTIFY_RE.finditer(txt):
                sm = _STATUS_RE.search(m.group(2))
                if sm and sm.group(1).lower() != 'running':
                    acts.append(('done', m.group(1), t))


_NOTIFY_NEEDLES = (b'agentId', b'task-notification', b'stopped by the user')


def mark_notified(run, main_path):
    """Set `notified_at` on agents the main transcript reports as finished: a <task-notification> whose status is not
    running, or an Agent tool_result carrying `agentId:` that is not the async-launch ack. The transcript is folded once
    (C-FOLD, key 'notify'); the recorded signals are replayed onto `run` in file order every round."""
    if run is None or not main_path:
        return
    try:
        paths = [main_path] if isinstance(main_path, (str, Path)) else list(main_path)
        acts = hra_lib.fold_lines(paths, 'notify', list, _notify_step, needles=_NOTIFY_NEEDLES)
        for kind, v, t in acts:
            if kind == 'stop':
                _mark_stopped(run, v, t)
            elif v in run.agents:
                run.agents[v].notified_at = t
    except Exception:
        pass


def resolve_ended(ctx):
    """True once the resolve finished (resolve_meta written): nothing is running any more. Local mode: False."""
    return bool(ctx.layout.get('resolve_meta'))


def agent_running(agent, path, now, ended=False):
    if ended or handback(agent) is not None or path is None or getattr(agent, 'closed', False):
        return False  # a closed SUBTASK segment (plan K6) was resumed later: it is over
    if getattr(agent, 'turn_ended', False) and all(tid in agent.results for tid in agent.tu):
        return False  # last assistant record is end_turn with no tool_use after it: headless agents never hand back
    na = getattr(agent, 'notified_at', None)
    if na is not None and (getattr(agent, 't1', None) is None or agent.t1 <= na + NOTIFY_SLACK_S):
        return False  # the main transcript saw this agent finish (task-notification / sync Agent tool_result)
    m = _mtime(path)
    if m is None:
        return False
    age = now - m
    if age < RUNNING_STALE_S:
        return True
    pending = any(tid not in agent.results for tid in agent.tu)
    return pending and age < RUNNING_PENDING_TOOL_S


BG_PENDING_MAX_S = 6 * 3600  # a background command older than this with no notification is treated as lost
_BG_LAUNCH_RE = re.compile(r'Command running in background with ID: ([0-9A-Za-z]+)')
_BG_DONE_RE = re.compile(r'<task-id>\s*([0-9A-Za-z]+)\s*</task-id>')


def _bg_step(st, d, _i):
    """Fold step: background-command launches ({id: epoch}) and completion notifications (ids) of one transcript."""
    if d.get('type') != 'user':
        return
    t = _its(d['timestamp']) if d.get('timestamp') else None
    c = (d.get('message') or {}).get('content')
    blocks = [c] if isinstance(c, str) else (c if isinstance(c, list) else [])
    for b in blocks:
        if isinstance(b, str):
            txt = b
        elif isinstance(b, dict) and b.get('type') == 'tool_result':
            # the launch ack is the whole tool_result; a quoted ack (a transcript read or grepped) never starts it
            m = _BG_LAUNCH_RE.match(_text_blocks(b.get('content')).lstrip())
            if m and t is not None:
                st['launched'].setdefault(m.group(1), t)
            continue
        elif isinstance(b, dict):
            txt = str(b.get('text') or '')
        else:
            continue
        if '<task-notification>' in txt:
            st['done'].update(_BG_DONE_RE.findall(txt))


def bg_pending(path, now):
    """True when the transcript launched a background command (`run_in_background`) whose completion notification
    has not arrived yet and that is younger than BG_PENDING_MAX_S: the agent's work is still running after its turn
    ended (and after autoclose marked its item completed)."""
    if not path:
        return False
    try:
        st = hra_lib.fold_lines([path], 'bgjobs', lambda: {'launched': {}, 'done': set()}, _bg_step,
                                needles=(b'running in background with ID', b'<task-id>'))
    except Exception:
        return False
    return any(i not in st['done'] and now - t < BG_PENDING_MAX_S for i, t in st['launched'].items())


def is_main(agent):
    return agent.aid == 'MAIN'


# ----------------------------------------------------------------------------- header

def _num(v, default=0.0):
    try:
        return float(v)
    except Exception:
        return default


def _entries(status):
    for slugs in ((status or {}).get('taxonomy') or {}).values():
        for entries in (slugs or {}).values():
            for e in entries or []:
                yield e


def _count_lines(p):
    try:
        with open(p, 'r', encoding='utf-8') as f:
            return sum(1 for ln in f if ln.strip())
    except Exception:
        return 0


_UUID_RE = re.compile(r'^[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}$')


def _main_session_id(ctx):
    """Main session id: transcript stem when UUID-like, else resolve_meta / first sessionId."""
    mj = ctx.layout.get('main_jsonl')
    if not mj:
        return None
    stem = Path(mj).stem
    if _UUID_RE.match(stem):
        return stem
    sid = (_rjson(ctx.layout.get('resolve_meta')) or {}).get('session_id')
    if sid:
        return str(sid)
    try:
        st = hra_lib.fold_lines([mj], 'sid', dict, _sid_step, needles=(b'"sessionId"',))
        return st.get('sid')
    except Exception:
        return None


def _sid_step(st, d, _i):
    if 'sid' not in st and isinstance(d.get('sessionId'), str) and d['sessionId']:
        st['sid'] = d['sessionId']


def _cost_step(sid, cut=None, exclude=None):
    def step(st, d, _i):
        a = d.get('attributes') or {}
        if d.get('event') != 'api_request' or a.get('session.id') != sid:
            return
        if exclude is not None and a.get('model') == exclude:  # hybrid: a local-model request is not billed
            return
        if cut is not None and (_its(a.get('event.timestamp')) or 0) < cut:
            return
        c = _num(a.get('cost_usd'))
        st['n'] += 1
        st['all'] += c
        if a.get('query_source') not in AUX_SOURCES:
            st['real'] += c
    return step


_COST_SKIP = hra_lib.event_skip(('api_request',))


def _chain_session_ids(ctx):
    """Session ids of every chained main transcript (the newest one first resolved by _main_session_id)."""
    ch = ctx.layout.get('main_chain')
    if not ch:
        sid = _main_session_id(ctx)
        return [sid] if sid else []
    ids = [Path(p).stem for p in ch if _UUID_RE.match(Path(p).stem)]
    if len(ids) != len(ch):
        sid = _main_session_id(ctx)
        ids = [sid] if sid else []
    return ids


def _events_since(ctx, t):
    """`since` for a fold of the shared events file: `t` (a transcript start, epoch s) when the layout windows the
    events file and `t` is known, else None (fold the whole file)."""
    if not ctx.layout.get('events_window') or not isinstance(t, (int, float)) or t <= 0:
        return None
    return float(t)


# The cost folds read a telemetry events file that is never trimmed (13.5 GB seen). A fold held only in memory is
# redone from its `since` offset by every new process (a monitor restart, each --once run): minutes of cold reads
# before the first snapshot. They are kept in <--out>/events-fold-cache.json and resumed from the saved offset.
_FOLD_CACHE_PREFIXES = ('cost:', 'epiccost:')
_FOLD_CACHE_VERSION = 1  # bump when a cost fold's step or state changes
_FOLD_CACHE_LOADED = set()


def _fold_cache_path(ctx):
    out = getattr(getattr(ctx, 'args', None), 'out', None)
    return Path(out) / 'events-fold-cache.json' if out else None


def _fold_cache_load(ctx):
    p = _fold_cache_path(ctx)
    if p is None or str(p) in _FOLD_CACHE_LOADED:
        return
    _FOLD_CACHE_LOADED.add(str(p))
    d = _rjson(p)
    if isinstance(d, dict) and d.get('version') == _FOLD_CACHE_VERSION:
        hra_lib.fold_import(d.get('entries'))


def _fold_cache_save(ctx):
    p = _fold_cache_path(ctx)
    if p is None:
        return
    tmp = p.with_name('%s.%d.tmp' % (p.name, os.getpid()))
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_text(json.dumps({'version': _FOLD_CACHE_VERSION,
                                   'entries': hra_lib.fold_export(_FOLD_CACHE_PREFIXES)}), encoding='utf-8')
        os.replace(tmp, p)
    except (OSError, TypeError, ValueError):
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _session_cost(ctx, cut=None):
    """(real, incl_aux) USD of api_request events whose session.id is a main session of the chain (at or after `cut`
    when given); None when unknown. The events file is a needle fold keyed by the session id and cut (C-FOLD)."""
    ev = ctx.layout.get('events')
    sids = _chain_session_ids(ctx)
    if not ev or not sids:
        return None
    n = 0
    real = tot = 0.0
    lid = llm_backend.hybrid_local_id(_run_config(ctx))
    since = _events_since(ctx, getattr(ctx.run, 't0', None) if getattr(ctx, 'run', None) is not None else None)
    _fold_cache_load(ctx)
    for sid in sids:
        key = 'cost:%s:%s' % (sid, cut) + ('' if lid is None else ':%s' % lid)
        try:
            st = hra_lib.fold_lines([ev], key, lambda: {'n': 0, 'all': 0.0, 'real': 0.0}, _cost_step(sid, cut, lid),
                                    needles=(sid.encode('ascii', 'ignore'),), skip=_COST_SKIP, since=since)
            n += st['n']
            real += st['real']
            tot += st['all']
        except Exception:
            return None
    _fold_cache_save(ctx)
    return (round(real, 4), round(tot, 4)) if n else None


def default_header(ctx=None):
    a = getattr(ctx, 'args', None)
    g = lambda k, d=None: getattr(a, k, d) if a is not None else d  # noqa: E731
    return dict(build=g('build'), run_url=g('run_url'), env=g('env'), issue=g('issue'), model=g('model'),
                task=None, resolve_state='waiting', elapsed_s=0, stop_reason=None, cost_usd=0.0,
                cost_usd_incl_aux=0.0, cost_source=None, cost_unpriced=[], cost_limit_usd=_num(g('cost_limit')), timeout_h=_num(g('timeout_h')),
                plan_review_fail=0, code_review_fail=0, result_review_fail=0, problems_fixed=0, problems_open=0,
                cases_pass=0, cases_total=0, gate_clear=None, head_commit=None, repo_head=None, main_model=None,
                current_agents=[], last_activity_age_s=None, compactions=0, pending_records=0,
                ctx_main_pct=None, ctx_main_tokens=None, ctx_main_window=None, ctx_main_compact_window=None,
                ctx_main_compact_source=None, ctx_main_compact_pct=None, ctx_sub=None,
                compactions_main=0, compactions_sub=0, compactions_sub_by={},
                infra=None, progress_age_s=None, progress_what=None, progress_level=None,
                token_efficiency=None, cost_per_gate_case=None, scope=None, liveness=None, machines=None, waiting=[])


def _stop_reason(m):
    if m.get('stop_reason'):
        return str(m['stop_reason'])
    if m.get('infra_abort'):
        return 'infra_abort'
    if m.get('timed_out'):
        return 'timeout'
    if m.get('cost_limit_exceeded'):
        return 'cost_limit'
    if m.get('result_subtype'):
        return str(m['result_subtype'])
    rc = m.get('returncode')
    return f'rc={rc}' if rc not in (None, 0) else None


def cost_reqs(ctx):
    """(reqs, source, unpriced): scoped telemetry requests, else transcript-usage estimate, else none."""
    return _cached(ctx, 'cost_reqs', lambda: _cost_reqs(ctx))


def task_scoped(ctx):
    """The task cut when header-level aggregates are scoped to the task: a local session (it may run several tasks)
    with a bound task that has a cut; else None (an external run is one task per session)."""
    if getattr(ctx, 'mode', None) != 'local' or getattr(ctx, 'task_dir', None) is None:
        return None
    return task_cut(ctx)


def _cost_reqs(ctx):
    run = ctx.run
    if run is None:
        return [], None, []
    has_main = bool(ctx.layout.get('main_jsonl'))
    no_tel = has_main and not ctx.layout.get('events')
    reqs = [] if no_tel else run.reqs
    cut = task_scoped(ctx)
    if cut is not None:
        reqs = [r for r in reqs if (r.t or 0) >= cut]
    if ctx.mode == 'local':
        pids = {r.pid for r in reqs if r.agent is not None}
        if pids:
            reqs = [r for r in reqs if r.pid in pids]
        elif not no_tel:
            ctx.warnings.append('cost: no attributed requests; time-window fallback')
            reqs = [r for r in reqs if r.t >= (run.t0 or 0)]
    lid = llm_backend.hybrid_local_id(_run_config(ctx))  # hybrid: a local-model request is free (DA-1 side rule)
    if reqs:
        if lid:
            reqs = [dataclasses.replace(r, cost=0.0) if r.model == lid else r for r in reqs]
        return reqs, 'telemetry', []
    if not has_main:
        return [], None, []
    out, unpriced = [], set()
    for aid, a in (task_agents(ctx) if cut is not None else run.agents).items():
        for mid, (t, model, inp, o, cr, cc5, cc1h) in a.usage.items():
            if cut is not None and is_main(a) and (t or 0) < cut:
                continue
            c = 0.0 if lid and model == lid else pricing.est_cost(model, inp, o, cr, cc5, cc1h)
            if c is None:
                unpriced.add(model or '?')
                continue
            out.append(hra_lib.Req(t, None, c, inp, o, cr, cc5 + cc1h, model, 0, None, aid, mid))
    return out, 'estimate', sorted(unpriced)


CTX_WINDOW_DEFAULT = 200_000
CTX_WINDOW_1M = 1_000_000


def ctx_of(agent, model_hint=None):
    """(pct|None, tokens|None, window) of the agent's context fill: its newest real usage record.

    Rows with model '<synthetic>' or an all-zero token sum are skipped (newest-row pick and window scan).
    tokens = input + cache read + cache creation (output excluded); window 1M on `[1m]` in the agent / a usage
    row's model / the hint, or when a row's tokens exceed 200K; else 200K. pct is rounded, not clamped."""
    rows = []
    for r in agent.usage.values():
        t, model, inp, out, cr, cc5, cc1h = r
        if model == '<synthetic>' or not ((inp or 0) + (out or 0) + (cr or 0) + (cc5 or 0) + (cc1h or 0)):
            continue
        rows.append((t, model, (inp or 0) + (cr or 0) + (cc5 or 0) + (cc1h or 0)))
    big = '[1m]' in (agent.model or '') or '[1m]' in (model_hint or '') or any('[1m]' in (r[1] or '') for r in rows)
    window = CTX_WINDOW_1M if big or any(r[2] > CTX_WINDOW_DEFAULT for r in rows) else CTX_WINDOW_DEFAULT
    if not rows:
        return None, None, window
    newest = max(rows, key=lambda r: (r[0] is not None, r[0] or 0))
    return round(100 * newest[2] / window), newest[2], window


_COMPACT_ENV = 'CLAUDE_CODE_AUTO_COMPACT_WINDOW'


def _compact_val(v):
    """A valid auto-compact window: an int > 0, or a digit string (after strip) giving an int > 0; else None."""
    if isinstance(v, str) and v.strip().isdigit():
        v = int(v.strip())
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else None


def _run_config_path(ctx):
    """run_config.json path: layout['run_config'], else <run_dir or artifacts>/run_config.json, else None (plan C-RC)."""
    rc = ctx.layout.get('run_config')
    base = ctx.layout.get('run_dir') or ctx.layout.get('artifacts')
    if rc is None and base:
        rc = Path(base) / 'run_config.json'
    return rc


def _run_config(ctx):
    """Parsed run_config.json, or None for a missing / unreadable / non-dict file (plan C-RC)."""
    rc = _run_config_path(ctx)
    data = _rjson(rc) if rc else None
    return data if isinstance(data, dict) else None


def _compact_window(ctx, mdata):
    """Configured auto-compact window: (W, source). First valid value wins (plan.md 7.6, C-COMPACT):
    run_config.json -> resolve_meta -> [local mode only] settings.local.json / project settings.json /
    user settings.json `env` -> the collector's own environment. No hit: (None, 'default') in local mode or when a
    dump's run_config.json exists, else (None, None) = unknown.

    run_config.json comes from layout['run_config'], else <artifacts>/run_config.json (dump mode).
    home / laiath are ctx.args.home / ctx.args.laiath (never Path.home()); a missing one skips its file."""
    rc = _run_config_path(ctx)
    for src, name in ((_rjson(rc) if rc else None, 'run_config'), (mdata, 'resolve_meta')):
        w = _compact_val((src or {}).get('auto_compact_window')) if isinstance(src, dict) else None
        if w:
            return w, name
    if ctx.mode == 'local':
        laiath, home = getattr(ctx.args, 'laiath', None), getattr(ctx.args, 'home', None)
        for base, fn, name in ((laiath, 'settings.local.json', 'settings.local.json'),
                               (laiath, 'settings.json', 'project settings.json'),
                               (home, 'settings.json', 'user settings.json')):
            if not base:
                continue
            data = _rjson(Path(base) / '.claude' / fn)
            env = data.get('env') if isinstance(data, dict) else None
            w = _compact_val(env.get(_COMPACT_ENV)) if isinstance(env, dict) else None
            if w:
                return w, name
        w = _compact_val(os.environ.get(_COMPACT_ENV))
        if w:
            return w, 'env'
        return None, 'default'
    if rc and Path(rc).is_file():
        return None, 'default'
    return None, None


def header(ctx):
    h = default_header(ctx)
    run = ctx.run
    meta = ctx.layout.get('resolve_meta')
    mdata = (run.meta if run is not None and run.meta else None) or _rjson(meta) or {}
    for hk, mk in (('timeout_h', 'timeout_hours'), ('cost_limit_usd', 'cost_limit_usd'), ('issue', 'issue'), ('model', 'model')):
        if not h.get(hk) and mdata.get(mk):
            h[hk] = _num(mdata[mk]) if hk in ('timeout_h', 'cost_limit_usd') else mdata[mk]
    if (_run_config(ctx) or {}).get('llm_backend') == 'local':  # a local model has no real bill: only the time limit stops the run
        h['cost_limit_usd'] = None
    has_main = bool(ctx.layout.get('main_jsonl'))
    h['resolve_state'] = 'ended' if meta else ('running' if has_main else 'waiting')
    h['stop_reason'] = _stop_reason(mdata)
    h['task'] = ctx.task_dir.name if ctx.task_dir else None
    start = ctx.resolve_start
    scut = task_scoped(ctx)
    if start and scut is not None and scut > start:  # a local session that ran earlier tasks: this task's time only
        start = scut
    if start:
        end = _mtime(meta) if meta else ctx.now
        h['elapsed_s'] = max(0, round((end or ctx.now) - start, 1)) if h['resolve_state'] != 'waiting' else 0
    if run is not None:
        reqs, src, unpriced = cost_reqs(ctx)
        h['cost_source'], h['cost_unpriced'] = src, unpriced
        if src == 'telemetry':
            h['cost_usd'] = round(sum(r.cost for r in reqs if r.qs not in AUX_SOURCES), 4)
            h['cost_usd_incl_aux'] = round(sum(r.cost for r in reqs), 4)
            sc = _session_cost(ctx, scut)
            if sc is not None:  # same scope as the external telemetry loader (main session.id only) -> billed_cost_real_usd
                h['cost_usd'], h['cost_usd_incl_aux'] = sc
        elif src == 'estimate':
            h['cost_usd'] = h['cost_usd_incl_aux'] = round(sum(r.cost for r in reqs), 4)
            w = 'cost: telemetry absent; estimated from transcript usage x price table'
            ctx.warnings.append(w + (f" (unpriced: {', '.join(unpriced)})" if unpriced else ''))
        else:
            h['cost_usd'] = h['cost_usd_incl_aux'] = None
            ctx.warnings.append('cost: telemetry absent')
        tagents = task_agents(ctx) if scut is not None else run.agents  # MAIN's count has no times: kept whole
        h['compactions'] = sum(a.comp for a in tagents.values())
        m = run.agents.get('MAIN')
        h['main_model'] = m.model if m else None
        h['compactions_main'] = m.comp if m else 0
        sub_by = {}
        for a in tagents.values():
            if not is_main(a) and a.comp:
                sub_by[a.type] = sub_by.get(a.type, 0) + a.comp
        h['compactions_sub'], h['compactions_sub_by'] = sum(sub_by.values()), sub_by
        if m:
            h['ctx_main_pct'], h['ctx_main_tokens'], h['ctx_main_window'] = ctx_of(m, h.get('model'))
            w, h['ctx_main_compact_source'] = _compact_window(ctx, mdata)
            if w:
                h['ctx_main_compact_window'] = w
                if h['ctx_main_tokens'] is not None:
                    h['ctx_main_compact_pct'] = round(100 * h['ctx_main_tokens'] / w)
                if w > CTX_WINDOW_DEFAULT:  # a configured window above 200K implies the 1M model
                    h['ctx_main_window'] = CTX_WINDOW_1M
                    if h['ctx_main_tokens'] is not None:
                        h['ctx_main_pct'] = round(100 * h['ctx_main_tokens'] / CTX_WINDOW_1M)
        cur = []
        mt = []
        sub_ctx = []
        for aid, a in run.agents.items():
            p = agent_path(ctx, aid)
            if p is not None and _mtime(p) is not None:
                mt.append(_mtime(p))
            if is_main(a) or aid not in tagents:
                continue
            if agent_running(a, p, ctx.now, ended=resolve_ended(ctx)):
                cur.append(dict(type=a.type, model=a.model, desc=a.desc,
                                running_s=round(ctx.now - a.t0, 1) if a.t0 else 0))
                pct, _tok, win = ctx_of(a)
                if pct is not None:
                    sub_ctx.append((pct, a.type, aid, win))
        h['current_agents'] = cur
        if sub_ctx:
            pct, typ, aid, win = min(sub_ctx, key=lambda c: (-c[0], c[1], c[2]))
            h['ctx_sub'] = dict(type=typ, aid=aid, pct=pct, window=win)
        h['last_activity_age_s'] = round(ctx.now - max(mt), 1) if mt else None
    lj = getattr(ctx.args, 'laiath', None)
    if lj and ctx.mode != 'dump':
        h['repo_head'] = git_head(lj, ctx.path_map)
    td = ctx.task_dir
    if td is not None:
        st = _rjson(td / 'validation-status.json')
        if isinstance(st, dict):
            summ = st.get('summary') or {}
            h['cases_total'] = summ.get('total_cases') or 0
            # a case passes once it has all its passes on the current code (a passes: 2 case with 1 PASS does not count)
            h['cases_pass'] = sum(1 for e in _entries(st) if _case_pass(e))
            h['gate_clear'] = summ.get('gate_clear')
            h['head_commit'] = st.get('head_commit')  # HEAD when validation-status.json was last written
        h['pending_records'] = _count_lines(td / 'validation-pending.jsonl')
    try:
        h['token_efficiency'] = stages_data(ctx)['token_efficiency']
    except Exception as e:
        ctx.warnings.append(f'token_efficiency: {type(e).__name__}: {e}')
    if h['cost_usd'] and h['cases_pass']:
        h['cost_per_gate_case'] = round(h['cost_usd'] / h['cases_pass'], 4)
    try:
        h['scope'] = scope_info(ctx)
    except Exception as e:
        ctx.warnings.append(f'scope: {type(e).__name__}: {e}')
    try:
        h['waiting'] = [] if _subtasks_open(ctx) else waiting_reasons(ctx)
    except Exception as e:
        ctx.warnings.append(f'waiting: {type(e).__name__}: {e}')
    _liveness_header(ctx, h)
    _infra_progress(ctx, h)
    return h


def infra_state(td):
    """<task>/infra.json as a dict with a valid state, else None (missing / half-written / wrong shape)."""
    if td is None:
        return None
    d = _rjson(td / 'infra.json')
    if isinstance(d, dict) and d.get('state') in ('ok', 'sync-failed', 'target-down', 'recovering', 'abort'):
        return d
    return None


LIVENESS_STATES = ('progressing', 'quiet-progressing', 'suspect', 'stuck', 'target-down')
MACHINE_STALE_DEFAULT_S = 90.0  # K8: interval_s missing -> 90 s


def liveness_state(td):
    """<task>/liveness.json (K8) as a dict, else None (missing / half-written / schema mismatch).
    A target whose state is outside the five names is dropped from `targets`."""
    if td is None:
        return None
    d = _rjson(Path(td) / 'liveness.json')
    if not isinstance(d, dict) or d.get('schema') != 'laiath.liveness/v1':
        return None
    tg = d.get('targets')
    out = dict(d)
    out['targets'] = {k: v for k, v in tg.items() if isinstance(v, dict) and v.get('state') in LIVENESS_STATES} \
        if isinstance(tg, dict) else {}
    return out


def read_machine_liveness(path, now=None):
    """machine-liveness.json (K8/K10) -> {updated, stale, interval_s, machines{..., stale, age_s}}, else None.
    A machine is stale when now - last_sample > 3 * interval_s (90 s when interval_s is missing); the file is stale
    when every machine is (no machines: when `updated` is that old)."""
    d = _rjson(path)
    if not isinstance(d, dict) or d.get('schema') != 'laiath.machine-liveness/v1':
        return None
    now = time.time() if now is None else now
    iv = d.get('interval_s')
    iv = float(iv) if isinstance(iv, (int, float)) and not isinstance(iv, bool) and iv > 0 else None
    limit = 3 * iv if iv else MACHINE_STALE_DEFAULT_S
    ms = {}
    for name, m in (d.get('machines') or {}).items() if isinstance(d.get('machines'), dict) else ():
        if not isinstance(m, dict):
            continue
        t = _its(m.get('last_sample'))
        e = dict(m)
        e['age_s'] = max(0.0, now - t) if t is not None else None
        e['stale'] = t is None or now - t > limit
        ms[name] = e
    if ms:
        stale = all(e['stale'] for e in ms.values())
    else:
        t = _its(d.get('updated'))
        stale = t is None or now - t > limit
    return {'updated': d.get('updated'), 'stale': stale, 'interval_s': iv, 'machines': ms}


def machine_state(ctx):
    """read_machine_liveness on <run_dir>/machine-liveness.json (a external epic run's machine-watch writes it in the active
    session dir), else <artifacts>/machine-liveness.json, else <laiath>/.laiath/.machine-liveness.json.
    Tolerates a ctx without args / layout."""
    cands = []
    lay = getattr(ctx, 'layout', None) or {}
    for d in (lay.get('run_dir'), lay.get('artifacts')):
        if d and Path(d) / 'machine-liveness.json' not in cands:
            cands.append(Path(d) / 'machine-liveness.json')
    lr = getattr(getattr(ctx, 'args', None), 'laiath', None)
    if lr:
        cands.append(_state_dir(lr) / '.machine-liveness.json')
    for p in cands:
        if p.is_file():
            return read_machine_liveness(p, getattr(ctx, 'now', None))
    return None


def _dev_row(g):
    """One GPU / NPU row of a machine entry: busy state plus the identity the sampler gave (name, kind, card, pci,
    dut: the device under test)."""
    return {'id': g.get('id'), 'state': g.get('state'), 'busy_pct': g.get('busy_pct'), 'name': g.get('name'),
            'kind': g.get('kind'), 'card': g.get('card'), 'pci': g.get('pci'), 'dut': bool(g.get('dut'))}


def _liveness_header(ctx, h):
    """h['liveness'] (one entry per target) and h['machines'] (one per machine); None when no file.
    Runs before _infra_progress so its resolve_ended early return does not skip it."""
    try:
        lv = liveness_state(getattr(ctx, 'task_dir', None))
        if lv:
            h['liveness'] = [
                {'target': k, 'state': v.get('state'), 'case': v.get('case'), 'last_sample': v.get('last_sample'),
                 'age_s': (max(0.0, ctx.now - _its(v.get('last_sample'))) if _its(v.get('last_sample')) is not None
                           else None),
                 'cpu_delta_s': v.get('cpu_delta_s'), 'gpu_delta': v.get('gpu_delta'),
                 'out_delta_b': v.get('out_delta_b')}
                for k, v in sorted(lv['targets'].items())] or None
        ml = machine_state(ctx)
        if ml and ml['machines']:
            h['machines'] = [
                {'machine': k, 'stale': e['stale'], 'reachable': e.get('reachable'), 'last_sample': e.get('last_sample'), 'age_s': e['age_s'],
                 'cpu_state': e.get('cpu_state'), 'cpu_busy_pct': e.get('cpu_busy_pct'),
                 'cpu_name': e.get('cpu_name'),
                 'gpus': [_dev_row(g) for g in (e.get('gpus') or []) if isinstance(g, dict)],
                 'gpu_reason': e.get('gpu_reason'),
                 'npus': [_dev_row(g) for g in (e.get('npus') or []) if isinstance(g, dict)],
                 'os': e.get('os'), 'via': e.get('via'), 'host_reason': e.get('host_reason') or '',
                 'dut': e.get('dut') if isinstance(e.get('dut'), dict) else None,
                 'dut_reason': e.get('dut_reason') or ''}
                for k, e in sorted(ml['machines'].items())]
            for row, (k, e) in zip(h['machines'], sorted(ml['machines'].items())):
                if e.get('box') is not None:
                    row['box'] = e.get('box')
                if e.get('role') is not None:
                    row['role'] = e.get('role')
            # GPU memory (C-MEMPASS): both keys copied unchanged, only when the file's machine entry has
            # gpu_mem_reason; an entry without it stays without both keys (the page says the sampler does not report it).
            # Harness host (C-HHOST): is the orchestrator on this machine? Labels only, no verdict reads it.
            # Unknown stays unknown: a missing boot_id never gives False.
            loc = ml['machines'].get('local')
            loc_boot = loc.get('boot_id') if isinstance(loc, dict) else None
            for row, (k, e) in zip(h['machines'], sorted(ml['machines'].items())):
                row['boot_id'] = e.get('boot_id')
                if loc is None:
                    row['harness_host'], row['harness_host_reason'] = None, 'no local machine entry'
                elif k == 'local':
                    row['harness_host'], row['harness_host_reason'] = True, 'machine-watch runs here'
                elif loc_boot and e.get('boot_id'):
                    same = loc_boot == e.get('boot_id')
                    row['harness_host'] = same
                    row['harness_host_reason'] = 'same boot_id as local' if same else 'different boot_id from local'
                else:
                    row['harness_host'] = None
                    row['harness_host_reason'] = f"boot_id unreadable on {'local' if not loc_boot else k}"
            for row, (k, e) in zip(h['machines'], sorted(ml['machines'].items())):
                if 'gpu_mem_reason' in e:
                    gm = e.get('gpu_mem')
                    row['gpu_mem'] = [x for x in gm if isinstance(x, dict)] if isinstance(gm, list) else None
                    row['gpu_mem_reason'] = e.get('gpu_mem_reason')
    except Exception as e:
        w = getattr(ctx, 'warnings', None)
        if w is not None:
            w.append(f'liveness: {type(e).__name__}: {e}')


def _hhmm(ts):
    t = _its(ts)
    return time.strftime('%H:%M', time.gmtime(t)) if t is not None else '?'


def _progress_events(ctx):
    """[(t, what)] real-progress events (plan C5)."""
    ev = []
    td = ctx.task_dir
    if td is not None:
        for fn in ('validation-runs.jsonl', 'validation-pending.jsonl'):
            for r in _rjsonl(td / fn):
                t = _its(r.get('timestamp'))
                if t is not None and r.get('outcome') in ('PASS', 'FAIL'):
                    ev.append((t, f"run {r.get('case')} {r['outcome']}"))
        inf = infra_state(td)
        lr = (inf or {}).get('last_recover')
        if isinstance(lr, dict) and lr.get('action') in ('started', 'created'):
            t = _its(lr.get('ts'))
            if t is not None:
                ev.append((t, f"target recover {lr['action']}"))
    for a in (ctx.run.agents.values() if ctx.run is not None else []):
        if not is_main(a) and a.type != 'runner':
            if a.t0:
                ev.append((a.t0, f'{a.type} started'))
            if a.t1:
                ev.append((a.t1, f'{a.type} returned'))
        for t, name, inp, _m in a.seq:
            if name in ('Edit', 'Write', 'NotebookEdit') and t:
                fp = (inp or {}).get('file_path') or ''
                ev.append((t, f"{name} {os.path.basename(str(fp))}".strip()))
    ev.extend(_workflow_events(ctx))
    return ev


def _workflow_events(ctx):
    """[(mtime, what)] from `Workflow()` runs: <subagents>/workflows/<run>/agent-*.jsonl, .meta.json, journal.jsonl."""
    ev = []
    lay = getattr(ctx, 'layout', None) or {}
    dirs = lay.get('subagent_dirs') or [lay.get('subagent_dir')]
    for sd in dirs:
        try:
            if not sd:
                continue
            for run in Path(sd).glob('workflows/*'):
                if not run.is_dir():
                    continue
                for f in run.glob('agent-*.jsonl'):
                    try:
                        label = f.stem[len('agent-'):]
                        meta = _rjson(f.with_name(f.stem + '.meta.json'))
                        if isinstance(meta, dict) and meta.get('description'):
                            label = str(meta['description'])
                        ev.append((f.stat().st_mtime, f'workflow {label} active'))
                    except Exception:
                        continue
                try:
                    jp = run / 'journal.jsonl'
                    last = None
                    for ln in jp.read_text(encoding='utf-8', errors='replace').splitlines():
                        if ln.strip():
                            last = ln
                    j = json.loads(last) if last else None
                    if isinstance(j, dict):
                        st = 'started' if j.get('type') == 'started' else 'returned'
                        ev.append((jp.stat().st_mtime, f"workflow {j.get('label') or j.get('agentId') or run.name} {st}"))
                except Exception:
                    pass
        except Exception:
            continue
    return ev


def _infra_progress(ctx, h):
    td = ctx.task_dir
    inf = infra_state(td)
    if inf and inf['state'] != 'ok':
        since = _its(inf.get('since'))
        out = dict(inf)
        out['age_s'] = round(max(0, ctx.now - since), 1) if since is not None else None
        upd = _its(inf.get('updated'))
        out['stale'] = bool(inf['state'] == 'recovering' and upd is not None and ctx.now - upd > RECOVER_STALE_S)
        h['infra'] = out
    if resolve_ended(ctx):
        return
    ev = _progress_events(ctx)
    marker = None
    if td is not None:
        d = _rjson(td / '.validation-running.json')
        case = _running_marker(td, now=ctx.now, local=(ctx.mode == 'local'), finished=False)
        st = _its(d.get('started_at')) if isinstance(d, dict) else None
        if case is not None:
            marker = (st, f'case {case} running')
    live = marker is not None and marker[0] is not None and ctx.now - marker[0] < PROGRESS_STALL_S
    if marker is not None and marker[0] is not None and not live:
        ev.append(marker)
    if ev:
        t, what = max(ev, key=lambda e: e[0])
    elif ctx.resolve_start:
        t, what = ctx.resolve_start, 'resolve start'
    else:
        return
    age = max(0.0, ctx.now - t)
    h['progress_age_s'] = round(age, 1)
    h['progress_what'] = what
    if live and marker is not None:
        h['progress_level'] = 'ok'
        h['progress_what'] = marker[1]
    else:
        h['progress_level'] = 'stall' if age >= PROGRESS_STALL_S else 'warn' if age >= PROGRESS_WARN_S else 'ok'


# ----------------------------------------------------------------------------- subtasks

def _ledger_cands(ctx, stem, layout_key, rjson=None, task_any_mode=False):
    """First parsed dict among: layout key, run_dir/<stem>.json (external epic session dir), artifacts/<stem>.json,
    local task_dir/<stem>.json, non-local harness_resolve/<stem>_*.json.
    `task_any_mode`: task_dir/<stem>.json in every mode (its writer only writes there). Returns (path, dict) or (None, None)."""
    rjson = rjson or _rjson
    lay = ctx.layout
    cands = []
    local = ctx.mode == 'local'
    if lay.get(layout_key):
        cands.append(Path(lay[layout_key]))
    for d in (lay.get('run_dir'), lay.get('artifacts')):
        if d and Path(d) / (stem + '.json') not in cands:
            cands.append(Path(d) / (stem + '.json'))
    if (local or task_any_mode) and ctx.task_dir is not None:
        cands.append(Path(ctx.task_dir) / (stem + '.json'))
    home = getattr(ctx.args, 'home', None)
    if home and not local:
        cands.extend(sorted((Path(home) / '.claude' / 'harness_resolve').glob(stem + '_*.json'),
                            key=lambda p: _mtime(p) or 0, reverse=True))
    for c in cands:
        d = rjson(c)
        if isinstance(d, dict):
            return c, d
    return None, None


def _find_ledger(ctx):
    d = _ledger_cands(ctx, 'subtasks', 'subtasks')[1]
    return hra_lib._items(d) if d is not None else None


_SC_CACHE = {}


def _rjson_cached(p):
    """_rjson keyed on (path,size,mtime); the scope-changes file is small and read-only for the monitor."""
    try:
        st = Path(p).stat()
    except Exception:
        return None
    k = (str(p), st.st_size, st.st_mtime)
    if k not in _SC_CACHE:
        _SC_CACHE.clear()
        _SC_CACHE[k] = _rjson(p)
    return _SC_CACHE[k]


def scope_changes_section(ctx):
    # scope_change.py writes only <task>/scope-changes.json; an external harness copies it to artifacts/ only at capture time
    path, d = _ledger_cands(ctx, 'scope-changes', 'scope_changes', _rjson_cached, task_any_mode=True)
    items = d.get('items') if d else None
    if not isinstance(items, list):
        return dict(present=False, path=None, rows=[], counts=dict(pending=0, confirmed=0, overturned=0))
    rows = [r for r in items if isinstance(r, dict)]
    counts = dict(pending=0, confirmed=0, overturned=0)
    for r in rows:
        if r.get('review') in counts:
            counts[r['review']] += 1
    return dict(present=True, path=str(path), rows=rows, counts=counts)


def _norm_agent_key(k):
    k = str(k)
    if k.endswith('.jsonl'):
        k = k[:-len('.jsonl')]
    if k.startswith('agent-'):
        k = k[len('agent-'):]
    return k


def _its(s):
    if isinstance(s, (int, float)) and not isinstance(s, bool):
        return float(s)
    try:
        return hra_lib._ts(s) if s else None
    except Exception:
        return None


def task_cut(ctx):
    """Start of this task: task.json createdTs (None when absent, unparsable or in the future). In local mode (one
    session may run several tasks) the earliest `created_at` of the task's subtask ledger moves it later: no agent
    is dispatched for the task before its first ledger item."""
    cache = getattr(ctx, 'cache', None)
    if cache is not None and 'task_cut' in cache:
        return cache['task_cut']
    cut = None
    try:
        td = getattr(ctx, 'task_dir', None)
        if td is not None:
            d = json.loads((Path(td) / 'task.json').read_text(encoding='utf-8'))
            cut = _its(d.get('createdTs')) if isinstance(d, dict) else None
    except Exception:
        cut = None
    if cut is not None and cut > ctx.now:
        cut = None
    if getattr(ctx, 'mode', None) == 'local' and getattr(ctx, 'task_dir', None) is not None:
        try:
            items = _find_ledger(ctx)
            ts = [_its(it.get('created_at')) for it in (items or {}).values() if isinstance(it, dict)]
            first = min((t for t in ts if t is not None), default=None)
        except Exception:
            first = None
        if first is not None and first <= ctx.now and (cut is None or first > cut):
            cut = first
    if cache is not None:
        cache['task_cut'] = cut
    return cut


def task_workflow(ctx):
    """`meta.workflow` of the task's task.json (None when missing, malformed or not a string)."""
    try:
        d = json.loads((Path(ctx.task_dir) / 'task.json').read_text(encoding='utf-8'))
        w = d['meta']['workflow']
        return w if isinstance(w, str) else None
    except Exception:
        return None


def task_flow_view(ctx):
    """C7: which flow view the bound task is drawn with: 'research' (meta.workflow), 'lite' (task type `feature-lite`, or
    `debug` whose testset `task_type` carries the `DL` token) or None (the default view). Any error -> None."""
    try:
        if task_workflow(ctx) == 'research':
            return 'research'
        td = Path(ctx.task_dir)
        _scope_validate(ctx)
        import task_types
        typ = task_types.task_type(td)
        if typ == 'feature-lite':
            return 'lite'
        if typ == 'debug':
            ts = _parse_testset_header(td / 'validation-testset.yaml')
            if task_types.lite_kind(ts) == 'DL':
                return 'lite'
    except Exception:
        return None
    return None


def _parse_testset_header(p):
    """`task_type` of a validation-testset.yaml (list or str), None when missing or unreadable."""
    try:
        import yaml
        d = yaml.safe_load(Path(p).read_text(encoding='utf-8'))
        return d.get('task_type') if isinstance(d, dict) else None
    except Exception:
        pass
    try:
        for ln in Path(p).read_text(encoding='utf-8').splitlines():
            if ln.startswith('task_type:'):
                v = ln.split(':', 1)[1].split('#')[0].strip()
                if v.startswith('['):
                    return [x.strip().strip('"\'') for x in v.strip('[]').split(',') if x.strip()]
                return v.strip('"\'')
    except Exception:
        pass
    return None


def _natkey(s):
    """Natural sort key: t2 before t10, C02 before C10."""
    return [(0, int(p), '') if p.isdigit() else (1, 0, p) for p in re.findall(r'\d+|\D+', str(s or ''))]


def _brief_match(prompt, brief):
    b = str(brief or '').replace('\\', '/').strip()
    if not b:
        return False
    for ln in prompt.splitlines():
        ln = ln.strip().replace('\\', '/')
        if ln.startswith('WP-BRIEF:') and ln[len('WP-BRIEF:'):].strip().endswith(b):
            return True
    return False


_SUBTASK_LN = re.compile(r'^\s*SUBTASK:\s*(t\d+)\b', re.M)
_SP_CACHE = {}
_SP_NONE = object()


def subtask_prompt(path):
    """Text of the LAST user record after the first whose text has a SUBTASK line (a resumed agent's latest
    binding); else the first prompt. tool_result blocks are ignored; cached per (path, size, mtime), a miss too."""
    if path is None:
        return first_prompt(path)
    try:
        st = Path(path).stat()
        key = (str(path), st.st_size, st.st_mtime_ns)
    except Exception:
        return first_prompt(path)
    latest = _SP_CACHE.get(key)
    if latest is _SP_NONE:  # negative cache: no SUBTASK line after the first record; first_prompt still read at call time
        return first_prompt(path)
    if latest is not None:
        return latest
    latest = None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            first = True
            for line in f:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if d.get('type') != 'user':
                    continue
                if first:
                    first = False
                    continue
                txt = _text_blocks((d.get('message') or {}).get('content'))
                if _SUBTASK_LN.search(txt):
                    latest = txt
    except Exception:
        latest = None
    if latest is None:  # cached as "none": the module-global first_prompt is still called at call time
        _SP_CACHE[key] = _SP_NONE
        return first_prompt(path)
    _SP_CACHE[key] = latest
    return latest


_SPT_CACHE = {}


def subtask_points(path):
    """[(epoch ts, text)] of every user record of an agent transcript whose text has a SUBTASK line, in file order
    (the first user record included; plan K6). A record without a timestamp is skipped; cached per (path, size)."""
    if path is None:
        return []
    try:
        key = (str(path), Path(path).stat().st_size)
    except Exception:
        return []
    if key in _SPT_CACHE:
        return _SPT_CACHE[key]
    out = []
    try:
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if d.get('type') != 'user':
                    continue
                ts = _its(d.get('timestamp'))
                txt = _text_blocks((d.get('message') or {}).get('content'))
                if ts is not None and _SUBTASK_LN.search(txt) and not (out and out[-1][0] == ts):
                    out.append((ts, txt))
    except Exception:
        out = []
    _SPT_CACHE[key] = out
    return out


class Segment:
    """One SUBTASK window of a resumed agent (plan K6): the Agent fields the monitor reads, sliced to the window
    [t0, w_end); every other attribute is the base agent's. `closed` is True for all but the last window."""

    def __init__(self, base, idx, prompt, t0, w_end, seq, tu, results, closed):
        self.base = base
        self.idx = idx
        self.prompt = prompt
        self.t0 = t0
        self.w_end = w_end
        self.seq = seq
        self.tu = tu
        self.results = results
        self.closed = closed
        self.tools = Counter(name for _t, name, _i, _m in seq)
        seq_t = [t for t, _n, _i, _m in seq if t is not None]
        self.t1 = base.t1 if not closed else max([t0] + seq_t)

    def __getattr__(self, name):
        if name == 'base':
            raise AttributeError(name)
        return getattr(self.base, name)


def agent_segments(ctx, aid, agent):
    """[agent] when the transcript has fewer than two SUBTASK points (the same object, so single-task output is
    unchanged), else one Segment per point: records and tool calls stamped in [point ts, next point ts) (a call
    that straddles a point belongs to the window it started in); the first window starts at the agent's t0."""
    pts = subtask_points(agent_path(ctx, aid))
    seq = list(getattr(agent, 'seq', ()) or ())
    ids = list(getattr(agent, 'tu', {}) or {})
    if len(pts) < 2 or len(ids) != len(seq):
        return [agent]
    starts = [agent.t0 if i == 0 and agent.t0 is not None else p[0] for i, p in enumerate(pts)]
    parts = [([], {}, {}) for _ in pts]
    cur = 0
    for ent, tid in zip(seq, ids):
        t = ent[0]
        if t is not None:
            cur = max(i for i, s in enumerate(starts) if i == 0 or s <= t)
        parts[cur][0].append(ent)
        parts[cur][1][tid] = agent.tu[tid]
        if tid in agent.results:
            parts[cur][2][tid] = agent.results[tid]
    n = len(pts)
    return [Segment(agent, i, pts[i][1], starts[i], starts[i + 1] if i + 1 < n else None, *parts[i], closed=i + 1 < n)
            for i in range(n)]


def last_text_between(path, t0, t1):
    """Last non-empty assistant text of a transcript stamped in [t0, t1) (t1 None = open end); '' when none."""
    for ts, txt in reversed(agent_texts(path)):
        if ts is None or ts < t0 or (t1 is not None and ts >= t1):
            continue
        if txt.strip():
            return txt.strip()
    return ''


_TASK_CITE = re.compile(r'\.laiath[\\/]tasks[\\/]([\w.-]+)')


def sibling_tasks(ctx):
    """Names of the task directories next to this task's (archive excluded); cached per snapshot."""
    def read():
        td = getattr(ctx, 'task_dir', None)
        try:
            return {p.name for p in Path(td).parent.iterdir() if p.is_dir() and p.name != 'archive'} if td else set()
        except Exception:
            return set()
    return _cached(ctx, 'sibling_tasks', read) if getattr(ctx, 'cache', None) is not None else read()


def foreign_task_only(text, task_name, known=None):
    """True when `text` cites at least one `.laiath/tasks/<x>` (either separator, any prefix) and none is `task_name`
    (plan K6 D45). With `known` (a set of existing task dir names) only a cite of an existing task counts."""
    cites = {m.rstrip('.') for m in _TASK_CITE.findall(text or '')}
    if known is not None:
        cites &= set(known) | {task_name}
    return bool(cites) and task_name not in cites


def _task_cites(text, task_name, known):
    cites = {m.rstrip('.') for m in _TASK_CITE.findall(text or '')}
    return cites & (set(known) | {task_name}) if known is not None else cites


def own_segments(ctx, aid, agent):
    """The SUBTASK segments of non-MAIN `agent` that belong to this task (D45): a segment whose text cites only other
    `.laiath/tasks/<x>` dirs is foreign; a segment that cites no task keeps the agent's newest earlier cite (its
    earlier segments, then its first prompt). All segments when no task is bound."""
    segs = agent_segments(ctx, aid, agent)
    td = getattr(ctx, 'task_dir', None)
    if td is None:
        return segs
    tname, known = Path(td).name, sibling_tasks(ctx)
    cite = first_prompt(agent_path(ctx, aid))
    out = []
    for seg in segs:
        txt = seg.prompt if isinstance(seg, Segment) else cite
        if _task_cites(txt, tname, known):
            cite = txt
        if not foreign_task_only(cite, tname, known):
            out.append(seg)
    return out


def task_agents(ctx):
    """{aid: agent} of this task (one rule for every consumer): MAIN, plus each other agent that started at or after
    `task_cut` (or has no start) and has at least one own segment. Cached per snapshot."""
    def build():
        run = ctx.run
        if run is None:
            return {}
        cut = task_cut(ctx)
        out = {}
        for aid, a in run.agents.items():
            if is_main(a):
                out[aid] = a
            elif (cut is None or a.t0 is None or a.t0 >= cut) and own_segments(ctx, aid, a):
                out[aid] = a
        return out
    return _cached(ctx, 'task_agents', build) if getattr(ctx, 'cache', None) is not None else build()


def foreign_call(ctx, text):
    """True when a MAIN command text cites only other tasks' dirs (another task's `validation_status.py ... <task>`)."""
    td = getattr(ctx, 'task_dir', None)
    return td is not None and foreign_task_only(text, Path(td).name, sibling_tasks(ctx))


class _MainView:
    """MAIN with the calls that name only other tasks' dirs removed (K8 D74); every other attribute is the base agent's.
    `tu` / `results` / `seq` stay aligned 1:1 when the base's are."""

    def __init__(self, base, tu, results, seq):
        self.base, self.tu, self.results, self.seq = base, tu, results, seq

    def __getattr__(self, name):
        if name == 'base':
            raise AttributeError(name)
        return getattr(self.base, name)


def _call_text(inp):
    if not isinstance(inp, dict):
        return ''
    cmd = inp.get('command')
    return cmd if isinstance(cmd, str) else ' '.join(str(v) for v in inp.values() if isinstance(v, str))


def _main_view(ctx, agent):
    tu, seq = agent.tu, getattr(agent, 'seq', None)
    aligned = isinstance(seq, list) and len(seq) == len(tu)
    keep = {tid for tid, (_n, inp) in tu.items() if not foreign_call(ctx, _call_text(inp))}
    if len(keep) == len(tu):
        return agent
    ids = list(tu)
    return _MainView(agent, {t: tu[t] for t in ids if t in keep},
                     {t: r for t, r in agent.results.items() if t in keep},
                     [e for t, e in zip(ids, seq) if t in keep] if aligned else seq)


def skill_units(ctx):
    """Counting units of every agent-call consumer (plan K8): `[(aid, key, obj, t_min)]`. No task dir: each run agent
    whole. With one: MAIN (calls naming only other tasks dropped) windowed at `task_cut`, and for each other task agent one
    unit per own SUBTASK segment (`key` = `<aid>#<idx>` for a Segment, `aid` for a whole agent). A call of a unit with
    `t_min` set counts only when its time is known and `>= t_min`. Cached per snapshot."""
    def build():
        run = ctx.run
        if run is None:
            return []
        if getattr(ctx, 'task_dir', None) is None:
            return [(aid, aid, a, None) for aid, a in run.agents.items()]
        cut = task_cut(ctx)
        out = []
        for aid, a in task_agents(ctx).items():
            if is_main(a):
                out.append((aid, aid, _main_view(ctx, a), cut))
                continue
            for seg in own_segments(ctx, aid, a):
                out.append((aid, f'{aid}#{seg.idx}' if isinstance(seg, Segment) else aid, seg, None))
        return out
    return _cached(ctx, 'skill_units', build) if getattr(ctx, 'cache', None) is not None else build()


def _subtask_prompts(ctx):
    """{aid: subtask_prompt} for every non-MAIN agent, computed once per snapshot."""
    run = ctx.run
    return _cached(ctx, 'subtask_prompts', lambda: {
        aid: subtask_prompt(agent_path(ctx, aid)) for aid in (run.agents if run is not None else ()) if aid != 'MAIN'})


def _filter_owner(it):
    """Registered owner that restricts binding; None when absent or 'main' (= no registered owner)."""
    fo = it.get('owner')
    return fo if fo and fo != 'main' else None


def subtask_rows(ctx):
    items = _find_ledger(ctx)
    if not isinstance(items, dict) or not items:
        return dict(present=False, rows=[])
    costs = {}
    prompts = {}
    run = ctx.run
    cut = task_cut(ctx)
    if run is not None:
        by_agent = Counter()
        for r in cost_reqs(ctx)[0]:
            by_agent[r.agent] += r.cost
        for k, v in by_agent.items():
            costs[_norm_agent_key(k)] = v
        sp = _subtask_prompts(ctx)
        tname = Path(ctx.task_dir).name if getattr(ctx, 'task_dir', None) else None
        for aid in task_agents(ctx):  # D45: the one task-agent rule, and the latest binding prompt not other-task only
            if aid != 'MAIN' and not (tname and foreign_task_only(sp[aid], tname, sibling_tasks(ctx))):
                prompts[aid] = sp[aid]
    impl_items = [it for it in items.values() if (it.get('kind') == 'implement' or it.get('owner') == 'implement')]
    # started_at is null in real ledgers: fall back to the first implement agent's start, then the earliest
    # implement item end, then creation, so rows created after implementation began are flagged mid-run. The agent
    # start precedes ended_at so WPs registered together (created_at seconds apart) are not flagged while the
    # first WP is still running.
    def _first(field_):
        ts_ = [t for t in (_its(it.get(field_)) for it in impl_items) if t is not None]
        return min(ts_) if ts_ else None
    t0s = [a.t0 for a in run.agents.values() if a.type == 'implement' and a.t0 and (cut is None or a.t0 >= cut)] if run is not None else []
    first_impl = _first('started_at')
    if first_impl is None:
        first_impl = min(t0s) if t0s else None
    for field_ in ('ended_at', 'created_at'):
        if first_impl is None:
            first_impl = _first(field_)

    def depth(it):
        d, seen, cur = 0, set(), it
        while cur.get('parent') and cur['parent'] in items and cur['parent'] not in seen:
            seen.add(cur['parent'])
            cur = items[cur['parent']]
            d += 1
        return d

    sub_ln = {aid: _SUBTASK_LN.search(pr) for aid, pr in prompts.items()}  # once per prompt, not once per ledger item

    def matched(it):
        # an agent whose prompt has a `SUBTASK: <id>` line binds only to that id; brief / agent_calls bind only SUBTASK-less agents
        iid = str(it.get('id'))
        aids = set()
        for k in (it.get('agent_calls') or {}):
            a = _norm_agent_key(k)
            if not sub_ln.get(a):
                aids.add(a)
        for aid, pr in prompts.items():
            m = sub_ln[aid]
            if m:
                if m.group(1) == iid:
                    aids.add(aid)
            elif _brief_match(pr, it.get('brief')):
                aids.add(aid)
        fo = _filter_owner(it)
        if fo:  # owner filter (C-OWNER): only agents of the registered type; unknown ids / '?' types dropped
            aids = {a for a in aids if run is not None and run.agents.get(a) is not None and run.agents[a].type == fo}
        return aids

    def ledger_state(it):
        # (status, ended_at) from the ledger; an autoclose by a wrong-type agent is ignored (RT-32)
        fo = _filter_owner(it)
        m = re.match(r'auto: (\S+) ', str(it.get('evidence') or ''))
        if fo and m and m.group(1) != fo:
            return 'pending', None
        return it.get('status'), _its(it.get('ended_at'))

    ended_all = resolve_ended(ctx)

    def live_of(a):
        return a in run.agents and agent_running(run.agents[a], agent_path(ctx, a), ctx.now, ended=ended_all)

    def bg_of(a):  # the agent's turn ended but a background command it launched is still running
        return not ended_all and a in run.agents and a != 'MAIN' and bg_pending(agent_path(ctx, a), ctx.now)

    info = {}  # item id -> (aids, start, ended, any agent live, all matched agents ended, background job running)
    for it in items.values():
        aids = matched(it) if run is not None else set()
        ags = [run.agents[a] for a in aids if run is not None and a in run.agents and a != 'MAIN']
        t0s = [a.t0 for a in ags if getattr(a, 't0', None)]
        t1s = [a.t1 for a in ags if getattr(a, 't1', None)]
        agent_live = any(live_of(a) for a in aids)
        bg_live = run is not None and any(bg_of(a) for a in aids)
        st = min(t0s) if t0s else _its(it.get('started_at'))
        en = (None if agent_live or bg_live else max(t1s)) if t1s else ledger_state(it)[1]
        info[it.get('id')] = (aids, st, en, agent_live, bool(ags) and not agent_live, bg_live)

    def order(it):  # (started or created) only, ties by natural id (t2 before t10)
        st = info[it.get('id')][1]
        return (st if st is not None else (_its(it.get('created_at')) or 0), _natkey(it.get('id')))

    rows = []
    # newest first (most recent on top); `seq` stays the chronological number, 1 = oldest
    for seq, it in reversed(list(enumerate(sorted(items.values(), key=order), 1))):
        iid = it.get('id')
        aids, st, en, agent_live, agent_done, bg_live = info[iid]
        live = (agent_live and ledger_state(it)[0] not in ('done', 'completed', 'cancelled')) or \
            (bg_live and ledger_state(it)[0] != 'cancelled')
        hit = [a for a in aids if a in costs]
        cost = round(sum(costs[a] for a in hit), 4) if hit else None
        created = _its(it.get('created_at'))
        mid = bool(it.get('split_from')) or (first_impl is not None and created is not None and created > first_impl)
        # agent type = type of the transcript agent(s) that ran the item (implement/check/debug/...), else the ledger owner
        types = sorted({run.agents[a].type for a in aids if run is not None and a in run.agents and run.agents[a].type})
        status = ledger_state(it)[0]
        if live:
            status = 'running' if agent_live else 'running (background job)'
        elif agent_done and status in ('pending', 'in_progress'):
            status = 'completed'
        dur = (en - st) if (st is not None and en is not None) else ((ctx.now - st) if (st is not None and live) else None)
        rows.append(dict(seq=seq, id=iid, parent=it.get('parent'), depth=depth(it), owner=it.get('owner'),
                         agent_type=','.join(types) if types else it.get('owner'), kind=it.get('kind'), box=it.get('box'),
                         title=it.get('title'), added_mid_run=mid, cost_usd=cost, running=live, status=status,
                         started_at=st, ended_at=None if live else en,
                         duration_s=round(max(0.0, dur), 1) if dur is not None else None))
    return dict(present=True, rows=rows)


# ----------------------------------------------------------------------------- validation

# Copy of LAIATH .laiath/scripts/validation_status.py _SLUG_BUCKETS / _classify_pid (L124-168).
_UNIT = 'ult/kernel'
_BENCH = 'ult/GPU bench (non-API)'
_E2E = 'GPU E2E (with API)'
_SLUG_BUCKETS = {}
for _s in ('ci/t1-unit', 'suite/t2-mock', 'conf/s586/renderer'):
    _SLUG_BUCKETS[_s] = _UNIT
_SLUG_BUCKETS['suite/linux-perf'] = _BENCH
for _s in ('ci/gpu-smoke', 'ci/api-test', 'suite/t3-e2e', 'suite/perf', 'suite/wl11', 'suite/wl-qwen38',
           'suite/linux-e2e-wl07', 'suite/linux-e2e-wl13', 'suite/replay', 'me/2a', 'me/2b', 'me/2c',
           'me/row5', 'conf/s586/tierA', 'conf/s586/tierB'):
    _SLUG_BUCKETS[_s] = _E2E
_SLUG_BUCKETS['catalog/none'] = 'unclassified'
_SLUG_BUCKETS['harness/unit'] = 'harness'
_BUCKET_TYPE = {_UNIT: 'ult', _BENCH: 'bench', _E2E: 'e2e', 'harness': 'harness'}  # 'harness' = validation_status.py harness/unit bucket


_LEGACY_PID_PREFIXES = {'nightly/': 'suite/'}  # read-only alias for pids written before the rename


def _canon_pid(pid):
    pid = str(pid or '')
    head = 'new/' if pid.startswith('new/') else ''
    rest = pid[len(head):]
    for old, new in _LEGACY_PID_PREFIXES.items():
        if rest.startswith(old):
            rest = new + rest[len(old):]
            break
    return head + rest


def _classify_pid(pid):
    core = _canon_pid(pid)
    if core.startswith('new/'):
        core = core[4:]
    best = None
    for slug in _SLUG_BUCKETS:
        if core == slug or core.startswith(slug + '/'):
            if best is None or len(slug) > len(best):
                best = slug
    if best:
        return _SLUG_BUCKETS[best], best
    if core.startswith('bfcl/'):
        return _E2E, '/'.join(core.split('/')[:2])
    return 'unclassified', str(pid or '')


_TESTSET_CACHE = {}


def _testset(td):
    """{case id: {title, tier, new, est_min, cost, pid, wp}} from validation-testset.yaml (pid = provenance.pid or the
    top-level pid; est_min/cost/pid feed the legacy-tier heavy rule of a testset-only row; wp = list of WP ids), parsed once per
    (path, size, mtime_ns); callers treat the result as read-only."""
    p = Path(td) / 'validation-testset.yaml'
    try:
        stt = p.stat()
        key = (str(p), stt.st_size, stt.st_mtime_ns)
    except OSError:
        return {}
    hit = _TESTSET_CACHE.get(key)
    if hit is None:
        for k in [k for k in _TESTSET_CACHE if k[0] == key[0]]:
            del _TESTSET_CACHE[k]
        hit = _TESTSET_CACHE[key] = _parse_testset(p)
    return hit


def _wp_list(v):
    """C2: the case `wp:` value as a list of WP id strings (None / empty -> [], scalar `WP1` -> ['WP1'])."""
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v if x is not None and str(x) != '']
    s = str(v).strip().strip('[]')
    return [y for y in (x.strip().strip('"\'') for x in s.split(',')) if y]


def _parse_testset(p):
    """Parse validation-testset.yaml (yaml if available, else a line parser)."""
    try:
        with open(p, 'r', encoding='utf-8') as f:
            txt = f.read()
    except Exception:
        return {}
    cases = None
    try:
        import yaml
        d = yaml.safe_load(txt)
        cases = d.get('cases') if isinstance(d, dict) else None
    except Exception:
        cases = None
    if cases is None:
        cases, cur, inwp = [], None, False
        for ln in txt.splitlines():
            m = re.match(r'^\s{0,4}-\s+id:\s*(\S+)', ln)
            if m:
                cur = dict(id=m.group(1))
                cases.append(cur)
                inwp = False
                continue
            if inwp and cur is not None:  # block list under `wp:`
                m = re.match(r'^\s*-\s+([^\s#]+)', ln)
                if m:
                    cur['wp'].append(m.group(1).strip('"\''))
                    continue
                if ln.strip() and not ln.lstrip().startswith('#'):
                    inwp = False
            m = re.match(r'^\s{2,6}wp:\s*(.*?)\s*$', ln)
            if m and cur is not None and 'wp' not in cur:
                v = re.sub(r'\s+#.*$', '', m.group(1))
                cur['wp'] = [] if not v else _wp_list(v)
                inwp = not v
                continue
            m = re.match(r'^\s{2,6}(title|tier|new):\s*(.*?)\s*$', ln)
            if m and cur is not None and m.group(1) not in cur:
                v = m.group(2).strip('"\'')
                cur[m.group(1)] = (v.lower() == 'true') if m.group(1) == 'new' else v
    out = {}
    for c in cases or []:
        if isinstance(c, dict) and c.get('id') is not None:
            prov = c.get('provenance')
            pid = (prov.get('pid') if isinstance(prov, dict) else None) or c.get('pid')
            out[str(c['id'])] = dict(title=c.get('title'), tier=c.get('tier'), new=bool(c.get('new')),
                                     est_min=c.get('est_min'), cost=c.get('cost'), pid=pid, wp=_wp_list(c.get('wp')))
    return out


def _rjsonl(p):
    out = []
    try:
        with open(p, 'r', encoding='utf-8') as f:
            for ln in f:
                try:
                    d = json.loads(ln)
                except Exception:
                    continue
                if isinstance(d, dict):
                    out.append(d)
    except Exception:
        pass
    return out


def _counts(records):
    """case -> fix_count (FAIL->PASS transitions, INCONCLUSIVE neutral) / run_count (records without at_base)."""
    fix, runs, last = {}, {}, {}
    for r in records:
        c = r.get('case')
        if c is None or r.get('at_base'):
            continue
        runs[c] = runs.get(c, 0) + 1
        oc = r.get('outcome')
        if oc == 'INCONCLUSIVE':
            continue
        if last.get(c) == 'FAIL' and oc == 'PASS':
            fix[c] = fix.get(c, 0) + 1
        last[c] = oc
    return fix, runs


def _status(state, outcome):
    if state == 'stale':
        return 'stale'
    if state == 'not_run' or not outcome:
        return 'not run'
    return {'PASS': 'pass', 'FAIL': 'fail', 'INCONCLUSIVE': 'inconclusive'}.get(outcome, 'not run')


def _below_needed(e):
    """True when the entry has both counts and fewer passes on the current code than it needs (a 1/2 case)."""
    got, need = _int(e.get('fresh_pass_count')), _int(e.get('passes_needed'))
    return got is not None and need is not None and got < need


def _case_pass(e):
    """The one pass-count rule (header, table rows, tier box counts): fresh PASS with all its passes."""
    return e.get('state') == 'fresh' and e.get('last_outcome') == 'PASS' and not _below_needed(e)


def _case_status(e):
    s = _status(e.get('state'), e.get('last_outcome'))
    return 'partial pass' if s == 'pass' and _below_needed(e) else s


_TIER_NAMES = ('prep', 'tier0', 'tier1', 'tier2')


HEAVY_EST_MIN = 20  # copy of validation_status.py HEAVY_EST_MIN


def _norm_tier(entry, raw=None):
    """Display/gating tier: a new value as is, else tier0 for legacy smoke, else tier2 for a heavy case, else tier1.
    Heavy = the rule of validation_status.py `_heavy_case` (perf pid, `cost: heavy`, est_min >= 20)."""
    raw = raw or entry.get('tier')
    if raw in _TIER_NAMES:
        return raw
    if raw == 'smoke' or (not raw and entry.get('smoke')):
        return 'tier0'
    pid = _canon_pid(entry.get('pid'))
    pid = pid[4:] if pid.startswith('new/') else pid
    est = entry.get('est_min')
    if (pid == 'suite/perf' or pid.startswith('suite/perf/') or entry.get('cost') == 'heavy'
            or (isinstance(est, (int, float)) and not isinstance(est, bool) and est >= HEAVY_EST_MIN)):
        return 'tier2'
    return 'tier1'


def _norm_tiers(tiers):
    """Normalise a caller's tiers list (legacy `smoke`/`full` or new names) to tier0/tier1/tier2."""
    out = set()
    for t in tiers:
        out.update({'smoke': ('tier0',), 'full': ('tier1', 'tier2')}.get(t, (t,)))
    return out


def _case_tiers(td):
    """{case id: tier} of every testset case: the testset tier wins (as `_row` does); status entries carry no
    tier, so a legacy heavy `full` case or a sim tier2 case reads its tier from here by id."""
    return {cid: _norm_tier(c) for cid, c in _testset(td).items()}


def committed_backed(td, tiers):
    """True iff the committed validation-status.json has >= 1 entry of these tiers and every one is a fresh PASS."""
    try:
        ct = _case_tiers(td)
        got = [_status(e.get('state'), e.get('last_outcome')) for e in _entries(_rjson(Path(td) / 'validation-status.json'))
               if ct.get(str(e.get('id')), _norm_tier(e)) in _norm_tiers(tiers)]
    except Exception:
        return False
    return bool(got) and all(g == 'pass' for g in got)


def committed_failed(td, tiers):
    """True iff the committed validation-status.json has an entry of these tiers whose last outcome is FAIL or INCONCLUSIVE."""
    try:
        ct = _case_tiers(td)
        got = [_status(e.get('state'), e.get('last_outcome')) for e in _entries(_rjson(Path(td) / 'validation-status.json'))
               if ct.get(str(e.get('id')), _norm_tier(e)) in _norm_tiers(tiers)]
    except Exception:
        return False
    return any(g in ('fail', 'inconclusive') for g in got)


def tier_counts(td, tiers):
    """(n_pass, n_total) over the testset cases of these tiers; pass = the plan's one count rule `_case_pass` on the
    committed validation-status.json entry (a pending-only PASS is not counted, so it moves when that file is rebuilt)."""
    ids = {c for c, t in _case_tiers(td).items() if t in _norm_tiers(tiers)}
    try:
        st = {str(e.get('id')): e for e in _entries(_rjson(Path(td) / 'validation-status.json'))}
    except Exception:
        st = {}
    return (sum(1 for c in ids if _case_pass(st.get(c) or {})), len(ids))


def tier_pass_after(td, tiers, t):
    """True iff every testset case of these tiers has a committed PASS (`tier_counts`), at least one committed entry
    has `last_run_at` later than `t` (epoch of the node's newest failed act; None -> False), and no non-at_base
    FAIL/INCONCLUSIVE record in validation-runs.jsonl / validation-pending.jsonl is newer than its case's committed
    `last_run_at` (missing -> newer than `t`). Any error -> False."""
    try:
        if t is None:
            return False
        n_pass, n_total = tier_counts(td, tiers)
        if not (n_total > 0 and n_pass == n_total):
            return False
        ids = {c for c, ct in _case_tiers(td).items() if ct in _norm_tiers(tiers)}
        last = {str(e.get('id')): _its(e.get('last_run_at'))
                for e in _entries(_rjson(Path(td) / 'validation-status.json')) if str(e.get('id')) in ids}
        if not any(v is not None and v > t for v in last.values()):
            return False
        for name in ('validation-runs.jsonl', 'validation-pending.jsonl'):
            for r in _rjsonl(Path(td) / name):
                cid, rt = str(r.get('case')), _its(r.get('timestamp'))
                if (cid in ids and r.get('case') is not None and not r.get('at_base') and rt is not None
                        and r.get('outcome') in ('FAIL', 'INCONCLUSIVE')
                        and rt > (last.get(cid) if last.get(cid) is not None else t)):
                    return False
        return True
    except Exception:
        return False


def _last_run(records):
    """case -> epoch of its newest run record (at_base records excluded)."""
    out = {}
    for r in records:
        c, t = r.get('case'), _its(r.get('timestamp'))
        if c is not None and t is not None and not r.get('at_base'):
            out[str(c)] = max(t, out.get(str(c), t))
    return out


def _pick_run(recs, cid, want=None, passed=False):
    """(epoch, record) of the newest non-at_base record of `cid` (PASS only when `passed`), optionally at exactly
    `want`; a timestamp tie goes to the later record in the file."""
    best = None
    for r in recs:
        t = _its(r.get('timestamp'))
        if (str(r.get('case')) == cid and r.get('case') is not None and (not passed or r.get('outcome') == 'PASS')
                and not r.get('at_base') and t is not None and (want is None or t == want)
                and (best is None or t >= best[0])):
            best = (t, r)
    return best


def _pick_pass(recs, cid, want=None):
    return _pick_run(recs, cid, want, passed=True)


def _dur_num(d):
    return d if isinstance(d, (int, float)) and not isinstance(d, bool) else None


def _last_pass(run_recs, committed, pend_recs):
    """case -> duration_s of its newest committed PASS: the newest non-at_base runs-file PASS, or the one pending PASS
    the committed entry credits (from_pending, last_outcome PASS, timestamp == last_run_at) when strictly newer."""
    out = {}
    cases = {str(r['case']) for r in run_recs if r.get('case') is not None}
    for cid in cases | set(committed):
        got = _pick_pass(run_recs, cid)
        e = committed.get(cid) or {}
        if e.get('from_pending') and e.get('last_outcome') == 'PASS':
            T = _its(e.get('last_run_at'))
            cred = _pick_pass(pend_recs, cid, T) if T is not None else None
            if cred and (got is None or cred[0] > got[0]):
                got = cred
        out[cid] = _dur_num(got[1].get('duration_s')) if got else None
    return out


def _last_rec(run_recs, committed, pend_recs, last):
    """case -> the record the committed row's `last run` shows (any outcome): the non-at_base runs-file record at the
    row's last_run_at, or, for a from_pending entry with none there, the pending record at that time; None when none."""
    out = {}
    for cid, e in committed.items():
        T = _its(e.get('last_run_at')) or last.get(cid)
        got = _pick_run(run_recs, cid, T) if T is not None else None
        if e.get('from_pending') and T is not None and got is None:
            got = _pick_run(pend_recs, cid, T)
        out[cid] = got[1] if got else None
    return out


def _last_dur(run_recs, committed, pend_recs, last):
    """case -> duration_s of the record the committed row's `last run` shows (see `_last_rec`)."""
    return {c: _dur_num(r.get('duration_s')) if r else None
            for c, r in _last_rec(run_recs, committed, pend_recs, last).items()}


# ---- per-case run signals (radix hit, spec accept, batch max) parsed from the case log of the shown run
_ANSI_RE = re.compile(r'\x1b\[[0-9;]*m')
_SIG_MAX_BYTES = 8 * 1024 * 1024
_SIG_CACHE = {}  # (path, st_mtime_ns, st_size) -> case_signals result (one entry per path)
_RADIX_ROUTE_RE = re.compile(r'INKLING2-RADIX route=(\w+)')
_CONC_REQ_RE = re.compile(r'ME_CONC_REQ .*\bprompt_tokens=(\d+) cached_tokens=(\d+)')
_ACCEPT_HIST_RE = re.compile(r'ME_CONC_ACCEPT_HIST( a\d+=\d+)+$')
_SPEC_ROUND_RE = re.compile(r'INKLING2-SPEC round=\d+ drafted=(\d+) accepted=(\d+)')
_CONC_SUM_RE = re.compile(r'ME_CONC mode=(\S+) .*\bmax_batch=(\d+) ar_batch=(\d+) spec_batch=(\d+) solo=(\d+)')
_BATCH_STEP_RE = re.compile(r'INKLING2-BATCH step n=(\d+)')
_SPEC_BATCH_RE = re.compile(r'INKLING2-SPEC-BATCH n=(\d+)')


def _sig_spec(mean_sum, rounds, draft, line):
    if rounds <= 0 or draft <= 0:
        return None
    mean = mean_sum / rounds
    return dict(mean=round(mean, 1), draft=draft, rounds=rounds, pct=round(100 * mean / draft), line=line[:300])


def case_signals(text):
    """Pure parse of a case log: {'radix', 'spec', 'batch'} (each a dict or None), or None when all three are None.
    Every number comes from a matched line (anchored at line start, ANSI and CR stripped); nothing is defaulted."""
    lines = [_ANSI_RE.sub('', ln).rstrip() for ln in str(text).replace('\r', '\n').split('\n')]
    radix = spec = batch = None
    # radix: A engine routes, else B served usage
    routes = [(ln, m.group(1)) for ln in lines for m in [_RADIX_ROUTE_RE.match(ln)] if m]
    if routes:
        hits = [ln for ln, r in routes if r == 'hit']
        radix = dict(hit=len(hits), of=len(routes), unit='route', tok_pct=None, line=(hits[0] if hits else routes[0][0])[:300])
    else:
        reqs = [(ln, int(m.group(1)), int(m.group(2))) for ln in lines for m in [_CONC_REQ_RE.match(ln)] if m]
        if reqs:
            hit_lines = [ln for ln, _p, c in reqs if c > 0]
            sp = sum(p for _l, p, _c in reqs)
            radix = dict(hit=len(hit_lines), of=len(reqs), unit='req',
                         tok_pct=round(100 * sum(c for _l, _p, c in reqs) / sp) if sp > 0 else None,
                         line=(hit_lines[0] if hit_lines else reqs[0][0])[:300])
    # spec: A accept histogram (last line), else B per-round engine lines
    hist = [ln for ln in lines if _ACCEPT_HIST_RE.match(ln)]
    if hist:
        bk = {int(i): int(c) for i, c in re.findall(r'a(\d+)=(\d+)', hist[-1])}
        spec = _sig_spec(sum(i * c for i, c in bk.items()), sum(bk.values()), max(bk), hist[-1])
    else:
        rl = [(ln, int(m.group(1)), int(m.group(2))) for ln in lines for m in [_SPEC_ROUND_RE.match(ln)] if m]
        if rl and len({d for _l, d, _a in rl}) == 1:
            spec = _sig_spec(sum(a for _l, _d, a in rl), len(rl), rl[0][1], rl[0][0])
    # batch: A driver summary (last line), else B ar steps, else C spec batches
    summ = [m for m in (_CONC_SUM_RE.match(ln) for ln in lines) if m]
    if summ:
        m = summ[-1]
        ar, sb = int(m.group(3)), int(m.group(4))
        kind = 'ar+spec' if ar > 0 and sb > 0 else 'spec' if sb > 0 else 'ar' if ar > 0 else None
        batch = dict(max=int(m.group(2)), kind=kind, solo=int(m.group(5)), line=m.group(0)[:300])
    else:
        for rx, kind in ((_BATCH_STEP_RE, 'ar'), (_SPEC_BATCH_RE, 'spec')):
            ms = [m for m in (rx.match(ln) for ln in lines) if m]
            if ms:
                batch = dict(max=max(int(m.group(1)) for m in ms), kind=kind, solo=None, line=ms[0].group(0)[:300])
                break
    return None if radix is None and spec is None and batch is None else dict(radix=radix, spec=spec, batch=batch)


def _read_log(path):
    return Path(path).read_text(encoding='utf-8', errors='replace')


def _case_signals_for(rec, td, path_map):
    """Signals of the case log named by the run record's `artifact` (mapped path, else `<task>/runs/<basename>`), or
    None (no record, no artifact, no file, over 8 MiB, no signal). Cached per (path, mtime, size)."""
    art = rec.get('artifact') if isinstance(rec, dict) else None
    if not isinstance(art, str) or not art:
        return None
    cands = [map_path(art, path_map)]
    if td is not None:
        cands.append(Path(td) / 'runs' / PureWindowsPath(art).name)
    for p in cands:
        try:
            if not p.is_file():
                continue
            st = p.stat()
            if st.st_size > _SIG_MAX_BYTES:
                return None
            key = (str(p), st.st_mtime_ns, st.st_size)
            if key not in _SIG_CACHE:
                for k in [k for k in _SIG_CACHE if k[0] == key[0]]:
                    _SIG_CACHE.pop(k, None)
                _SIG_CACHE[key] = case_signals(_read_log(p))
            got = _SIG_CACHE[key]
            return None if got is None else dict(got, log=p.name, committed=False)
        except OSError:
            continue
    return None


def _wall_of(rec):
    """wall dict of one validation-runs record from its `perf` rows (validation_status._parse_perf_ratio writes the
    run's perf_wall.parse_summary dict as `wall` on every row), or None for a record with no wall key."""
    for x in (rec.get('perf') if isinstance(rec, dict) else None) or []:
        w = x.get('wall') if isinstance(x, dict) else None
        if isinstance(w, dict):
            return w
    return None


def _rec_pick(recs, cid, of):
    """Data of the newest non-at_base record of `cid` that carries `of` data, else None. `of`: 'accept' (perf_view._accept_of:
    PERF_ACCEPT > `V<n> ROUND` > PERF_MTP) or 'wall' (`_wall_of`: state + excluded count). perf_view is imported here, not
    at module level (no import cycle)."""
    import perf_view
    get = perf_view._accept_of if of == 'accept' else _wall_of
    best = None
    for r in recs:
        t = _its(r.get('timestamp'))
        if (str(r.get('case')) != cid or r.get('case') is None or r.get('at_base') or t is None
                or (best is not None and t < best[0])):
            continue
        a = get(r)
        if a is not None:
            best = (t, r, a)
    if best is None:
        return None
    a = best[2]
    log = re.split(r'[\\/]', str(best[1].get('artifact') or ''))[-1] or None
    if of == 'wall':
        n = a.get('excluded')
        return dict(state=a.get('state') or 'unknown', excluded=n if isinstance(n, int) else 0,
                    power=a.get('power'), thermal=a.get('thermal'), log=log)
    return dict(accept_len=a.get('accept_len'), rate=a.get('rate'), drafted=a.get('drafted'),
                accepted=a.get('accepted'), source=a.get('source'), log=log)


def _accept_pick(recs, cid):
    return _rec_pick(recs, cid, 'accept')


def _last_accept(run_recs, committed, pend_recs):
    return _last_of(run_recs, committed, pend_recs, 'accept')


def _last_of(run_recs, committed, pend_recs, of):
    """case -> `of` data (`_rec_pick`) of the newest committed record that has any: the non-at_base runs-file records, plus
    the one pending PASS the committed entry credits (same pick rule as `_last_pass`)."""
    out = {}
    cases = {str(r['case']) for r in run_recs if r.get('case') is not None}
    for cid in cases | set(committed):
        recs = list(run_recs)
        e = committed.get(cid) or {}
        if e.get('from_pending') and e.get('last_outcome') == 'PASS':
            T = _its(e.get('last_run_at'))
            cred = _pick_pass(pend_recs, cid, T) if T is not None else None
            if cred:
                recs.append(cred[1])
        out[cid] = _rec_pick(recs, cid, of)
    return out


def _pending_accept(pend_recs, cids, lastaccept):
    return _pending_of(pend_recs, cids, lastaccept, 'accept')


def _pending_of(pend_recs, cids, lastof, of):
    """Pending rows: (`of` data, ids whose value is the committed fallback). Own pending records first; with none that
    carries the data the committed row's value is shown, flagged."""
    acc, fb = {}, set()
    for cid in cids:
        a = _rec_pick(pend_recs, cid, of)
        if a is None:
            a = lastof.get(cid)
            fb.add(cid)
        acc[cid] = a
    return acc, fb


def _pending_durs(pend_recs, cids, lastpass, lastdur):
    """Pending rows: (last_pass_s, last_dur_s, ids whose last_pass_s / last_dur_s is the committed fallback). Values come
    from the pending records; with no such record the committed row's value is shown, flagged. A pending record whose
    duration_s is missing / not a number gives None (the column describes that record), never the fallback."""
    lp, ld, fp, fd = {}, {}, set(), set()
    for cid in cids:
        p = _pick_pass(pend_recs, cid)
        if p:
            lp[cid] = _dur_num(p[1].get('duration_s'))
        else:
            lp[cid] = lastpass.get(cid)
            fp.add(cid)
        a = _pick_run(pend_recs, cid)
        if a:
            ld[cid] = _dur_num(a[1].get('duration_s'))
        else:
            ld[cid] = lastdur.get(cid)
            fd.add(cid)
    return lp, ld, fp, fd


def _run_map(running):
    """Running cases as {case: box name}: None -> {}, a case id -> {id: 'primary'}, a dict is returned as is."""
    if running is None:
        return {}
    return dict(running) if isinstance(running, dict) else {str(running): 'primary'}


def _newest_first(rows, running=None, debug=None):
    """The running case on top, then in-debug cases (`debug` = {case id: pin time}, newest pin first), then the most
    recent run; never-run rows last, higher id first. With running=None, debug=None: the plain newest-first order."""
    debug = debug or {}
    run_ids = _run_map(running)

    def key(r):
        i = r['id']
        rank = 2 if i in run_ids else (1 if i in debug else 0)
        return (rank, debug[i] if rank == 1 else 0, r['last_run_at'] is not None, r['last_run_at'] or 0, _natkey(i))
    return sorted(rows, key=key, reverse=True)


def _base_info(records):
    """(base commits = commits of at_base records, case -> number of at_base records)."""
    commits, count = set(), {}
    for r in records:
        if r.get('at_base') and r.get('case') is not None:
            if r.get('commit'):
                commits.add(str(r['commit']))
            count[str(r['case'])] = count.get(str(r['case']), 0) + 1
    return commits, count


def _int(v):
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _box_label_view(box):
    # Copy of LAIATH .laiath/scripts/gpu_target.py box_label
    if not isinstance(box, dict):
        return None
    ex = str(box.get('exec') or '')
    if '@' in ex:
        where = ex.rsplit('@', 1)[1]
    elif ex == 'local':
        where = str(box.get('host') or '') or 'local'
    else:
        where = ex
    card = box.get('card') if isinstance(box.get('card'), dict) else None
    bdf = (card or {}).get('bdf') or box.get('bdf')
    short = bdf[5:] if isinstance(bdf, str) and re.match(r'^[0-9a-f]{4}:', bdf) else bdf
    out = f'{short}@{where}' if short else where
    if not short and card:
        if card.get('index') is not None:
            out += f"#{card['index']}"
        elif card.get('selector'):
            out += f"#{card['selector']}"
    if box.get('name'):
        out += f" ({box['name']})"
    return out


def _row(cid, entry, ts, fix, runs, running, last=None, base=(set(), {}), dirty=False, uncommitted=None,
         run_by=None, last_pass=None, last_dur=None, committed_fb=(frozenset(), frozenset()), live_box=None, signals=None,
         accept=None, accept_fb=frozenset(), wall=None, wall_fb=frozenset()):
    """`live_box` = {case: box label of its running marker}: a running row shows the box running it now, not the
    box of its last record."""
    t = ts.get(cid, {})
    ok = ('smoke', 'full') + _TIER_NAMES
    raw = entry.get('tier') if entry.get('tier') in ok else (t.get('tier') if t.get('tier') in ok else None)
    src = dict(entry)  # a testset-only row (no committed / verify entry) still gets the heavy rule's inputs
    for k in ('est_min', 'cost', 'pid'):
        if src.get(k) is None and t.get(k) is not None:
            src[k] = t[k]
    tier = _norm_tier(src, raw)
    typ = _BUCKET_TYPE.get(_classify_pid(entry['pid'])[0], '?') if entry.get('pid') else '?'
    commit = str(entry.get('last_commit') or '') or None
    return dict(id=cid, title=entry.get('title') or t.get('title') or cid, tier=tier, type=typ,
                status=_case_status(entry), new=bool(t.get('new')),
                box=((live_box or {}).get(cid) if cid in _run_map(running) else None)
                or _box_label_view(entry.get('box')),
                stale_box=(entry.get('state') == 'stale' and 'box' in (entry.get('stale_reasons') or [])),
                running=(cid in _run_map(running)),
                running_box=_run_map(running).get(cid), fix_count=fix.get(cid, 0), run_count=runs.get(cid, 0),
                last_run_at=_its(entry.get('last_run_at')) or (last or {}).get(cid),
                # passes on the current code / passes the case needs (a passes: 2 case reads 1/2, a stale one 0/2)
                passes=_int(entry.get('fresh_pass_count')), passes_needed=_int(entry.get('passes_needed')),
                last_commit=commit[:7] if commit else None,
                # committed record on the base commit = run before any task edit; a pending (uncommitted) record's
                # commit is only the parent of the edited working tree (dirty), so it is never base code
                last_on_base=bool(commit and commit in base[0] and not dirty), dirty=dirty, uncommitted=uncommitted,
                run_by=run_by, base_runs=base[1].get(cid, 0),
                last_pass_s=(last_pass or {}).get(cid),  # --at-base baselines: never counted as runs or passes
                last_dur_s=(last_dur or {}).get(cid), last_pass_committed=cid in committed_fb[0],
                last_dur_committed=cid in committed_fb[1], signals=(signals or {}).get(cid),
                accept=(accept or {}).get(cid), accept_committed=cid in accept_fb,
                wall=(wall or {}).get(cid), wall_committed=cid in wall_fb)


MARKER_MAX_AGE_S = 6 * 3600


def _pid_alive(pid):
    try:
        pid = int(pid)
    except Exception:
        return True  # no usable pid: cannot prove it dead
    if pid <= 0:
        return True
    if sys.platform == 'win32':
        try:
            import ctypes
            k = ctypes.windll.kernel32
            h = k.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return False
            code = ctypes.c_ulong()
            ok = k.GetExitCodeProcess(h, ctypes.byref(code))
            k.CloseHandle(h)
            return bool(ok) and code.value == 259  # STILL_ACTIVE
        except Exception:
            return True
    import os
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except Exception:
        return True  # PermissionError etc.: exists
    return True


def _sweep_mod(ctx=None):
    """`.laiath/scripts/sweep_state` (marker names, roles, state file), or None when it cannot be imported
    (legacy single-file names, no queue panel). Same scripts-dir lookup as `_scope_validate`."""
    try:
        import sweep_state
        return sweep_state
    except ImportError:
        pass
    try:
        d = _state_dir(_HERE.parents[3]) / 'scripts'
        if not (d / 'sweep_state.py').is_file() and ctx is not None:
            lj = getattr(ctx.args, 'laiath', None)
            root = Path(lj) if lj else (Path(ctx.task_dir).parents[2] if ctx.task_dir is not None else None)
            if root is not None:
                d = _state_dir(root) / 'scripts'
        d = str(d)
        if d not in sys.path:
            sys.path.append(d)
        import sweep_state
        return sweep_state
    except Exception:
        return None


def _box_role(box):
    ss = _sweep_mod()
    if ss is not None:
        return ss.role(box)
    return 'primary' if box in (None, '', 'primary') else 'secondary'


def _marker_name(box, kind):
    """File name of a box's `running` / `job` marker; legacy name for the primary or without sweep_state."""
    ss = _sweep_mod()
    if ss is not None:
        return ss.marker_names(box)[kind]
    return '.validation-running.json' if kind == 'running' else '.validation-job.json'


def _box_of(path):
    """Box name encoded in a marker file name: `primary` for the legacy name, else the slug."""
    n = Path(path).name
    for pre in ('.validation-running', '.validation-job'):
        if n.startswith(pre) and n.endswith('.json'):
            return n[len(pre):-5].lstrip('.') or 'primary'
    return 'primary'


def _running_marker(td, now=None, local=False, finished=False, box=None):
    """Running case from the marker. The marker pid lives in the writer's pid namespace (claude's container in
    external-run mode), so it is only probed in local mode; elsewhere a finished resolve (resolve_meta) retires it."""
    d = _rjson(td / _marker_name(box, 'running'))
    if not (isinstance(d, dict) and d.get('case')) or finished:
        return None
    st = _its(d.get('started_at'))
    if st is not None and now is not None and now - st > MARKER_MAX_AGE_S:
        return None
    if local and d.get('pid') is not None and not _pid_alive(d.get('pid')):
        return None
    return str(d['case'])


JOB_HUNG_S = 180  # copy of validation_status.py JOB_HUNG_S (six missed 30 s heartbeats)


def _job_live(td, now, local, box=None):
    """The live `.validation-job.json` (per box: `.validation-job.<box>.json`) of a task dir, else None."""
    d = _rjson(td / _marker_name(box, 'job'))
    if not isinstance(d, dict) or d.get('exit_code') is not None or d.get('ended_at'):
        return None
    if local:
        if not _pid_alive(d.get('pid')):
            return None
    else:
        hb = _its(d.get('heartbeat_at'))
        if hb is None or now - hb > JOB_HUNG_S:
            return None
    return d


def _job_tier(argv):
    """Tier of a `validation_status.py run` argv: --tier value, else remaining / stale, else None."""
    argv = [str(a) for a in (argv or [])]
    for i, a in enumerate(argv):
        if a == '--tier' and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith('--tier='):
            return a.split('=', 1)[1]
    for f in ('--remaining', '--stale'):
        if f in argv:
            return f[2:]
    return None


def _live_jobs(cur, now, local):
    """Live validation jobs of the current task, its child tasks and any task dir with a live job marker.
    A finished or dead job file retires only the marker whose pid equals its own `pid` (the job worker's marker)."""
    cur = Path(cur)
    root = cur.parent
    cands = [(cur, 'current')]
    try:
        for tj in sorted(root.glob('*/task.json')):
            try:
                t = _rjson(tj)
                if isinstance(t, dict) and t.get('parent') == cur.name:
                    cands.append((tj.parent, 'child'))
            except Exception:
                continue
    except OSError:
        pass
    try:
        t = _rjson(cur / 'task.json')
        for n in (t.get('children') if isinstance(t, dict) else None) or []:
            if isinstance(n, str) and (root / n).is_dir():
                cands.append((root / n, 'child'))
    except Exception:
        pass
    try:
        ss = _sweep_mod()
        pats = ((ss.marker_glob(), ss.job_glob()) if ss is not None
                else ('.validation-running.json', '.validation-job.json'))
        for pat in ('*/' + p for p in pats):
            for f in sorted(root.glob(pat)):
                if f.name.endswith('.offset'):
                    continue
                cands.append((f.parent, 'other'))
    except OSError:
        pass
    seen, rows = set(), []
    order = {'current': 0, 'child': 1, 'other': 2}
    for d, rel in cands:
        try:
            key = str(d.resolve())
        except OSError:
            key = str(d)
        if key in seen:
            continue
        seen.add(key)
        ss = _sweep_mod()
        files = (ss.marker_files(d) + ss.job_files(d)) if ss is not None else [
            p for p in (d / '.validation-running.json', d / '.validation-job.json') if p.is_file()]
        boxes = sorted({_box_of(p) for p in files}, key=lambda b: (b != 'primary', b))
        for bx in boxes:
            bk = None if bx == 'primary' else bx
            job = _job_live(d, now, local, box=bk)
            m = _rjson(d / _marker_name(bk, 'running'))
            m = m if isinstance(m, dict) else {}
            jf = _rjson(d / _marker_name(bk, 'job'))
            case = _running_marker(d, now=now, local=local, finished=False, box=bk)
            if (isinstance(jf, dict) and jf.get('pid') is not None
                    and jf.get('pid') == m.get('pid') and job is None):
                case = None
            if not (case or job):
                continue
            start = _its(m.get('started_at')) if case else _its((job or {}).get('started_at'))
            rows.append(dict(task=d.name, relation=rel,
                             case=case or (job or {}).get('case') or '*',
                             tier=(m.get('tier') if case else None) or _job_tier((job or {}).get('argv')),
                             box=(m.get('box') or bx) if case else (bk or None),
                             box_name=bx,  # box of the marker file name (`box` is the marker's display label)
                             role=_box_role(bk),
                             age_s=round(now - start, 1) if start is not None else None,
                             source='marker' if case else 'job'))
    rows.sort(key=lambda r: (order[r['relation']], r['age_s'] is None, r['age_s'] or 0))
    return rows


def _sweep_panel(td, now=None, local=False):
    """Boxes (name, role, live case) of a task with `<task>/sweep-state.json` (read only); None without the file
    or without sweep_state."""
    ss = _sweep_mod()
    if td is None or ss is None or not (Path(td) / ss.STATE_FILE).is_file():
        return None
    td = Path(td)
    try:
        import gpu_target
        names = list(gpu_target.boxes(td) or {})
    except Exception:
        names = []
    if 'primary' not in names:
        names.insert(0, 'primary')
    names.sort(key=lambda b: (b != 'primary', b))
    boxes = []
    for b in names:
        bk = None if b == 'primary' else b
        boxes.append(dict(name=b, role=ss.role(bk),
                          live_case=_running_marker(td, now=now, local=local, finished=False, box=bk)))
    return dict(boxes=boxes)


def _vs_run(cmd):
    """[(case, is_sweep, task)] for each `validation_status.py run ...` in a Bash command, else None.
    case/task '*' = unknown (a sweep, a shell variable, or missing); --at-base segments are dropped."""
    if 'validation_status.py' not in cmd:
        return None
    out = []
    for seg in cmd.split('validation_status.py')[1:]:
        rest = re.sub(r'\\\r?\n', ' ', seg).lstrip('"\'')
        toks = [t.strip('"\'') for t in re.split(r'\d?[<>]|[;&|()\n]', rest)[0].split()]
        if not toks or toks[0] != 'run' or '--at-base' in toks:
            continue
        toks = toks[1:]
        sweep = any(t.split('=', 1)[0] in ('--tier', '--remaining', '--stale') for t in toks)
        pos, skip = [], False
        for t in toks:
            if skip:
                skip = False
            elif t.startswith('--'):
                skip = t in ('--tier', '--machine', '--target', '--timeout')
            else:
                pos.append(t)
        task = pos[0].replace(chr(92), '/').rstrip('/').rsplit('/', 1)[-1] if pos else '*'
        case = pos[1] if len(pos) >= 2 and not sweep else '*'
        out.append(('*' if case.startswith('$') else case, sweep, '*' if task.startswith('$') else task))
    return out or None


def _bash_run_args(ctx):
    """Yield (case_id_or_None, is_sweep) for each unanswered MAIN/runner Bash `validation_status.py run ...`."""
    run = ctx.run
    for a in (run.agents.values() if run is not None else []):
        if not (is_main(a) or a.type == 'runner'):
            continue
        for tid, (name, inp) in a.tu.items():
            if name != 'Bash' or tid in a.results:
                continue
            for case, sweep, _task in _vs_run(str((inp or {}).get('command') or '')) or []:
                yield (None if case == '*' else case), sweep


def _pending_run_by(ctx, pend_recs):
    """case -> who ran its newest pending record: 'main' / agent type of the latest earlier Bash `validation_status.py
    run` call naming the case (or a sweep) of this task; None when no such call."""
    plast = _last_run(pend_recs)
    out = {c: None for c in plast}
    if ctx.run is None or ctx.task_dir is None:
        return out
    calls = []
    for a in ctx.run.agents.values():
        for ent in (a.seq or []):
            try:
                t, name, inp = ent[0], ent[1], ent[2]
                if name != 'Bash' or t is None:
                    continue
                v = _vs_run(str((inp or {}).get('command') or ''))
            except Exception:
                continue
            if v:
                calls.append((t, 'main' if is_main(a) else a.type, v))
    for c, T in plast.items():
        best = None
        for t, who, v in calls:
            if t <= T and (best is None or t >= best[0]) and any(
                    tk in ('*', ctx.task_dir.name) and (cs in (c, '*') or sw) for cs, sw, tk in v):
                best = (t, who)
        out[c] = best[1] if best else None
    return out


def _running_from_bash(ctx):
    """Case id of an unanswered MAIN/runner Bash `validation_status.py run <task> <id>` call, else None."""
    best = None
    for cid, _sw in _bash_run_args(ctx):
        best = cid or best
    return best


def _sweep_from_bash(ctx):
    return any(sw for _c, sw in _bash_run_args(ctx))


_VALID_CACHE = {}  # (task dir, pending mtime_ns) -> (monotonic time, newest valid record time or None, why)
_VALID_TTL_S = 30.0
_FIX_LOOP_NODES = ('dbg_fix_verify', 'dbg_rerun_stale')
_VALID_TIMEOUT_S = 120
# Child process (A of D50'): loads the monitored repo's validation_status.py and runs its own tree check. A child keeps the
# server's sys.path / sys.modules / threads untouched, and git writes the snapshot's blob/tree objects to a temp object
# store (the repo's own store is only an alternate): the monitor never writes to the run's workspace, which an external run
# sidecar mounts read-only (git add / write-tree into it would fail and the pie would be grey for good).
_VALID_CHILD = r'''
import json, os, shutil, stat, subprocess, sys, tempfile
from pathlib import Path
vs_dir, root, td = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
r = subprocess.run(['git', 'rev-parse', '--git-path', 'objects'], cwd=root, capture_output=True, text=True)
if r.returncode:
    sys.exit('git: ' + (r.stderr or r.stdout).strip()[-200:])
objs = Path(r.stdout.strip())
objs = objs if objs.is_absolute() else root / objs
tmp = tempfile.mkdtemp(prefix='hm-objects-', dir=os.environ['HM_OBJ_TMP'])  # set by the parent (_scratch_root)
try:
    os.environ['GIT_OBJECT_DIRECTORY'] = tmp
    os.environ['GIT_ALTERNATE_OBJECT_DIRECTORIES'] = str(objs)
    sys.path.insert(0, vs_dir)
    import validation_status as v
    testset = v._load_testset(td)
    tree = v._snapshot(root, v._all_specs(testset))
    if not tree:
        sys.exit('git cannot snapshot the working tree')
    if len(sys.argv) > 4:  # case id: where a run of it records now (validation_status run's own pending/committed rule)
        case = next((c for c in ((testset or {}).get('cases') or []) if isinstance(c, dict) and str(c.get('id')) == sys.argv[4]), None)
        if case is None:
            sys.exit('case not in the test set')
        print('HMREASONS ' + json.dumps(v._pending_reasons(root, td, case, testset, tree, v._read_runs(td))))
    else:
        print('HMVALID ' + json.dumps([[bool(x.get('at_base')), x.get('timestamp')] for x in v._valid_pending(td, root, testset, tree)]))
finally:
    h = lambda f, p, e: (os.chmod(p, stat.S_IWRITE), f(p))  # git objects are read-only files
    shutil.rmtree(tmp, **({'onexc': h} if sys.version_info >= (3, 12) else {'onerror': h}))
'''


def _vs_child(ctx, td, tag, *extra):
    """Run _VALID_CHILD against the monitored repo; the JSON after its `tag` line. Raises on any failure."""
    import subprocess
    lj = getattr(ctx.args, 'laiath', None)
    root = Path(lj) if lj else td.parent.parent.parent
    vs = _state_dir(root) / 'scripts' / 'validation_status.py'
    if not vs.is_file():
        raise RuntimeError(f'{vs} missing')
    p = subprocess.run([sys.executable, '-c', _VALID_CHILD, str(vs.parent), str(root), str(td), *extra],
                       cwd=str(vs.parent), capture_output=True, text=True, encoding='utf-8', errors='replace',
                       timeout=_VALID_TIMEOUT_S, stdin=subprocess.DEVNULL,
                       env={**os.environ, 'HM_OBJ_TMP': str(_scratch_root())})
    line = next((ln for ln in reversed(p.stdout.splitlines()) if ln.startswith(tag)), None)
    if p.returncode or line is None:
        err = (p.stderr.strip().splitlines() or [f'rc {p.returncode}'])[-1]
        raise RuntimeError(err[-200:])
    return json.loads(line[len(tag):])


_DEST_CACHE = {}  # task dir -> (case, marker started_at, monotonic time, 'pending' | 'committed' | None, final)


def _run_dest(ctx, td, case, has_pending_record, box=None):
    """Table the running case's record lands in: 'pending' when validation_status run would record it as uncommitted
    (`_pending_reasons` non-empty: code edited in its scope, or an unpromoted driver / testset edit), else 'committed'.
    The rule is decided at run start, so a marker run is checked once; a Bash-only run every _VALID_TTL_S. When the
    child cannot check the tree: 'pending' iff the case has a non-at_base pending record (promote consumes those)."""
    m = _rjson(td / _marker_name(box, 'running'))
    m = m if isinstance(m, dict) and str(m.get('case')) == case else {}
    if m.get('at_base'):
        return 'committed'  # --at-base records are never pending
    started = m.get('started_at')
    ckey = str(td) if box in (None, 'primary') else f'{td}|{box}'
    hit = _DEST_CACHE.get(ckey)
    if hit and hit[0] == case and hit[1] == started and (hit[4] or time.monotonic() - hit[2] < _VALID_TTL_S):
        return hit[3] if hit[3] is not None else ('pending' if has_pending_record else 'committed')
    try:
        dest, final = ('pending' if _vs_child(ctx, td, 'HMREASONS ', case) else 'committed'), bool(started)
    except Exception:
        dest, final = None, False  # retried after _VALID_TTL_S; the fallback is re-read every call
    _DEST_CACHE[ckey] = (case, started, time.monotonic(), dest, final)
    return dest if dest is not None else ('pending' if has_pending_record else 'committed')


def _pending_tree_check(ctx, td):
    """A (D50'): (newest valid non-at_base pending record time, why). why == '' when one matches the working tree."""
    pf = td / 'validation-pending.jsonl'
    try:
        mt = pf.stat().st_mtime_ns
    except OSError:
        return None, 'no uncommitted run records'
    key = (str(td), mt)
    hit = _VALID_CACHE.get(key)
    if hit and time.monotonic() - hit[0] < _VALID_TTL_S:
        return hit[1], hit[2]
    newest, why = None, ''
    try:
        recs = [r for r in _rjsonl(pf) if not r.get('at_base')]
        if not recs:
            why = 'no uncommitted run records'
        else:
            valid = [r for r in _vs_child(ctx, td, 'HMVALID ') if not r[0]]
            if not valid:
                why = 'uncommitted records do not match the working tree'
            else:
                ts = [t for t in (_its(r[1]) for r in valid) if t is not None]
                newest = max(ts) if ts else float('inf')  # undated record: not older than any promote
    except Exception as e:
        newest, why = None, f'cannot check the working tree: {type(e).__name__}: {e}'
    for k in [k for k in list(_VALID_CACHE) if k[0] == key[0] and k != key]:  # one entry per task dir
        _VALID_CACHE.pop(k, None)
    _VALID_CACHE[key] = (time.monotonic(), newest, why)
    return newest, why


def _pending_validity(ctx, td, hist):
    """D50': (valid, why) = A (records match the working tree) and B (fix-verify / regression step)."""
    newest, why = _pending_tree_check(ctx, td)
    if why:
        return False, why
    nodes = (((ctx.cache.get('flow') or {}).get('flow') or {}).get('nodes')) or []
    in_loop = any(n.get('id') in _FIX_LOOP_NODES and (n.get('state') == 'running' or n.get('current'))
                  for n in nodes if isinstance(n, dict))
    promoted = [t for t in (_its(h.get('promoted_at')) for h in hist) if t is not None]
    if in_loop or not promoted or newest > max(promoted):
        return True, ''
    return False, 'not in a fix-verify or regression step'


def validation_rows(ctx):
    td = ctx.task_dir
    out = dict(committed=dict(present=False, rows=[]),
               pending=dict(present=False, rows=[], valid=False, valid_why='no task bound'),
               running_case=None, running_in=None, sweep_running=False, live_jobs=[], sweep_panel=None)
    if td is None:
        return out
    ts = _testset(td)
    run_recs = _rjsonl(td / 'validation-runs.jsonl')
    hist = _rjsonl(td / 'validation-pending-history.jsonl')  # records promote moved out of pending (D33)

    def _by_time(recs):  # sort only with history, so an out-of-order runs.jsonl keeps today's counts
        return sorted(recs, key=lambda r: _its(r.get('timestamp')) or 0.0) if hist else recs

    fix, runs = _counts(_by_time(hist + run_recs))
    last = _last_run(run_recs)
    pend_recs = _rjsonl(td / 'validation-pending.jsonl')
    base = _base_info(hist + run_recs + pend_recs)
    finished = ctx.mode != 'local' and bool(ctx.layout.get('resolve_meta'))
    running = (_running_marker(td, ctx.now, local=ctx.mode == 'local', finished=finished)
               or (None if finished else _running_from_bash(ctx)))
    out['running_case'] = running
    hrecs = {str(r['case']) for r in pend_recs if r.get('case') is not None and not r.get('at_base')}
    # the running case shows in ONE table: the one its record lands in (a fix-verify run on an uncommitted fix is pending)
    out['running_in'] = _run_dest(ctx, td, running, running in hrecs) if running is not None else None
    # every box's running case (primary first); a secondary box's marker case leads the table its record lands in
    running_all = {running: 'primary'} if running is not None else {}
    ss = _sweep_mod()
    if ss is not None and not finished:
        try:
            for bx in sorted({_box_of(f) for f in ss.marker_files(td)} - {'primary'}):
                bc = _running_marker(td, ctx.now, local=ctx.mode == 'local', finished=False, box=bx)
                if bc is not None and bc not in running_all:
                    running_all[bc] = bx
        except Exception as e:
            ctx.warnings.append(f'box running markers: {type(e).__name__}: {e}')
    run_c, run_p = {}, {}
    for rc, bx in running_all.items():
        dest = out['running_in'] if bx == 'primary' else _run_dest(
            ctx, td, rc, rc in hrecs, box=None if bx == 'primary' else bx)
        if running is None and out['running_in'] is None:
            out['running_case'], out['running_in'] = rc, dest  # compat: first secondary case when no primary one
            running = rc
        (run_c if dest == 'committed' else run_p if dest == 'pending' else {})[rc] = bx
    live_box = {}  # running case -> the `box` label its marker carries (the box running it now)
    for rc, bx in running_all.items():
        m = _rjson(td / _marker_name(None if bx == 'primary' else bx, 'running'))
        if isinstance(m, dict) and str(m.get('case')) == rc and isinstance(m.get('box'), str) and m['box']:
            live_box[rc] = m['box']
    out['sweep_running'] = False if finished else _sweep_from_bash(ctx)
    out['live_jobs'] = [] if finished else _live_jobs(td, ctx.now, local=ctx.mode == 'local')
    out['sweep_panel'] = None if finished else _sweep_panel(td, ctx.now, local=ctx.mode == 'local')
    st =_rjson(td / 'validation-status.json')
    committed = {}
    lastpass, lastdur, csig, lastacc, lastwall = {}, {}, {}, {}, {}
    if isinstance(st, dict):
        for e in _entries(st):
            if e.get('id') is not None:
                committed[str(e['id'])] = e
        lastpass = _last_pass(run_recs, committed, pend_recs)
        lastdur = _last_dur(run_recs, committed, pend_recs, last)
        lastacc = _last_accept(run_recs, committed, pend_recs)
        lastwall = _last_of(run_recs, committed, pend_recs, 'wall')
        csig = {c: _case_signals_for(r, td, getattr(ctx, 'path_map', None))
                for c, r in _last_rec(run_recs, committed, pend_recs, last).items()}
        out['committed'] = dict(present=True, rows=_newest_first(
            [_row(c, e, ts, fix, runs, run_c, last, base, last_pass=lastpass, last_dur=lastdur, live_box=live_box,
                  signals=csig, accept=lastacc, wall=lastwall)
             for c, e in committed.items()], running=run_c))
    verify = _rjson(td / 'validation-status.verify.json')
    pend = {}
    if isinstance(verify, dict):
        for e in _entries(verify):
            if e.get('id') is not None:
                pend[str(e['id'])] = dict(e)
    pfile = td / 'validation-pending.jsonl'
    vgen = _its(verify.get('generated_at')) if isinstance(verify, dict) else None
    plast = _last_run(pend_recs)
    reasons = {}  # case -> {'code','driver','def'} of its newest non-at_base pending record (no field = legacy = code)
    for r in sorted((r for r in pend_recs if r.get('case') is not None and not r.get('at_base')),
                    key=lambda r: _its(r.get('timestamp')) or 0):
        pr = r.get('pending_reason')
        reasons[str(r['case'])] = set(pr) if isinstance(pr, list) and pr else {'code'}
    _lbl = (('code', 'code edited'), ('driver', 'driver edited'), ('def', 'testset edited'))
    why_unc = {c: ', '.join(t for k, t in _lbl if k in v) or 'code edited' for c, v in reasons.items()}
    run_by = _pending_run_by(ctx, pend_recs)
    pfix, pruns = _counts(_by_time(hist + run_recs + pend_recs))  # fix-verify records live here until promote consumes them
    for r in pend_recs:
        c = r.get('case')
        if c is None or r.get('at_base'):
            continue
        e = dict(committed.get(str(c), {}))
        e.update(pend.get(str(c), {}))
        e.update(id=str(c), last_run_at=plast.get(str(c)), last_commit=r.get('commit') or e.get('last_commit'))
        if not (vgen is not None and plast.get(str(c)) is not None and vgen >= plast[str(c)]
                and str(c) in pend and pend[str(c)].get('state')):
            # verify.json predates this record: show the record's outcome; its pass count is not known yet
            e.update(state='fresh', last_outcome=r.get('outcome'), fresh_pass_count=None)
        # else verify.json was written after the newest record: its state / outcome / passes are current
        pend[str(c)] = e
    for rp in run_p:  # first run on a new uncommitted fix: no pending record yet
        if rp not in pend:
            pend[rp] = dict(committed.get(rp, {}), id=rp)
    valid, why = _pending_validity(ctx, td, hist)
    out['pending'] = dict(present=False, rows=[], valid=valid, valid_why=why)
    if pend or pfile.is_file() or isinstance(verify, dict):
        plp, pld, pfp, pfd = _pending_durs(pend_recs, list(pend), lastpass, lastdur)
        pacc, pafb = _pending_accept(pend_recs, list(pend), lastacc)
        pwall, pwfb = _pending_of(pend_recs, list(pend), lastwall, 'wall')
        psig = {}
        for c in pend:
            own = _pick_run(pend_recs, c)
            s = _case_signals_for(own[1], td, getattr(ctx, 'path_map', None)) if own else None
            if not own and csig.get(c):
                s = dict(csig[c], committed=True)
            psig[c] = s
        out['pending'] = dict(present=True, valid=valid, valid_why=why, rows=_newest_first(
            # dirty only for a case with a HEAD pending record; a verify.json-only row's last run is a committed one
            [_row(c, e, ts, pfix, pruns, run_p, plast, base, dirty=c in hrecs,
                  uncommitted=why_unc.get(c), run_by=run_by.get(c), last_pass=plp, last_dur=pld,
                  committed_fb=(pfp, pfd), live_box=live_box, signals=psig,
                  accept=pacc, accept_fb=pafb, wall=pwall, wall_fb=pwfb) for c, e in pend.items()], running=run_p))
    return out


# ----------------------------------------------------------------------------- snapshot

def _flow_res(ctx):
    import flow_state
    with open(_HERE / 'flow.json', 'r', encoding='utf-8') as f:
        flow = json.load(f)
    return _cached(ctx, 'flow', lambda: flow_state.compute(ctx, flow)), flow


def _union_s(iv):
    tot, end = 0.0, None
    for a, b in sorted(iv):
        if end is not None and a <= end and b <= end:
            continue  # fully covered by the union so far
        # disjoint interval counts from its own start, an overlapping one only past the current end
        start = a if end is None or a > end else end
        tot += b - start
        end = b
    return tot


def stages_data(ctx):
    """{'stages': {node: {calls, wall_s, cost_usd, tokens}}, 'token_efficiency': float|None}.

    Subagent activities only: MAIN bash activities would double count MAIN usage. billable = hra_lib.billable_tokens.
    token_efficiency = hra_lib.token_efficiency(ctx.run) (C-MET2: debug agents + plan/scope agents after the first
    implement are rework); None when no agent has usage."""
    def build():
        _flow_res(ctx)
        acts = ctx.cache.get('flow_acts') or {}
        stages = {}
        for nid, al in acts.items():
            al = [x for x in al if x.get('agent') is not None and not is_main(x['agent'])]
            if not al:
                continue
            tok = dict(input=0, output=0, cache_read=0, cache_create=0)
            cost, iv, seen, bill = 0.0, [], set(), 0
            for x in al:
                a = x['agent']
                iv.append((x['t'], x['t_end'] if x['t_end'] is not None else ctx.now))
                if x['aid'] in seen:
                    continue
                seen.add(x['aid'])
                for (_t, model, inp, o, cr, cc5, cc1h) in a.usage.values():
                    tok['input'] += inp
                    tok['output'] += o
                    tok['cache_read'] += cr
                    tok['cache_create'] += cc5 + cc1h
                    cost += pricing.est_cost(model, inp, o, cr, cc5, cc1h) or 0.0
                bill += hra_lib.billable_tokens(a)
            stages[nid] = dict(calls=len(al), wall_s=round(_union_s(iv), 1), cost_usd=round(cost, 4), tokens=tok,
                               billable=bill)
        te = hra_lib.token_efficiency(ctx.run) if ctx.run is not None else None
        return dict(stages=stages, token_efficiency=te)
    return _cached(ctx, 'stages', build)


def stages_section(ctx):
    return stages_data(ctx)['stages']


def _scope_validate(ctx=None):
    # A sidecar runs this file from a sparse checkout, which has no scope_validate.py: fall back to
    # the monitored tree (--laiath, else <task>/../../..), as _pending_tree_check does for validation_status.py.
    d = _state_dir(_HERE.parents[3]) / 'scripts'
    if not (d / 'scope_validate.py').is_file() and ctx is not None:
        lj = getattr(ctx.args, 'laiath', None)
        root = Path(lj) if lj else (Path(ctx.task_dir).parents[2] if ctx.task_dir is not None else None)
        if root is not None:
            d = _state_dir(root) / 'scripts'
    d = str(d)
    if d not in sys.path:
        sys.path.append(d)
    import scope_validate
    return scope_validate


def _feature_graph_state(ctx=None):
    # Same sparse-checkout fallback as _scope_validate: look in the monitored tree when this file has no sibling script.
    d = _state_dir(_HERE.parents[3]) / 'scripts'
    if not (d / 'feature_graph_state.py').is_file() and ctx is not None:
        lj = getattr(getattr(ctx, 'args', None), 'laiath', None)
        td = getattr(ctx, 'task_dir', None)
        root = Path(lj) if lj else (Path(td).parents[2] if td is not None else None)
        if root is not None:
            d = _state_dir(root) / 'scripts'
    d = str(d)
    if d not in sys.path:
        sys.path.append(d)
    import feature_graph_state
    return feature_graph_state


def _feature_graph_doc(ctx):
    """Feature graph status document (read-only, `feature_graph_state.status_doc`); one cache entry shared by the
    `feature_graph` section and the problems row. Env FEATURE_GRAPH_PATH overrides the graph path."""
    cache = getattr(ctx, 'cache', None)
    if cache is not None and 'feature_graph' in cache:
        return cache['feature_graph']
    path = os.environ.get('FEATURE_GRAPH_PATH')
    if not path and getattr(ctx, 'task_dir', None) is not None:
        path = str(Path(ctx.task_dir))
    if not path:
        doc = dict(present=False)
    else:
        doc = _feature_graph_state(ctx).status_doc(path)
    if cache is not None:
        cache['feature_graph'] = doc
    return doc


def feature_graph_section(ctx):
    return _feature_graph_doc(ctx)


def _sc_assumed_count(sc):
    ch = sc.get('conclusions')
    if isinstance(ch, dict) and isinstance(ch.get('assumptions'), list):
        return sum(1 for a in ch['assumptions'] if isinstance(a, dict))
    qs = sc.get('open_questions')
    return sum(1 for q in qs if isinstance(q, dict) and q.get('assumed')) if isinstance(qs, list) else 0


def scope_info(ctx):
    """Header scope block from <task>/scope/scope.json and the reference-repos lock; None without a scope.json."""
    td = ctx.task_dir
    if td is None:
        return None
    sv = _scope_validate(ctx)
    sc = sv.load_scope(td)
    if sc is None:
        return None
    ga = (Path(td) / sv.GGUF_ANALYSIS_FILE)
    gguf = dict(path=f'{Path(td).name}/{sv.GGUF_ANALYSIS_FILE}', complete=not sv.gguf_analysis_findings(td)) if ga.is_file() else None
    comps = [c for c in sc.get('components') or [] if isinstance(c, dict)]
    lp = os.environ.get('LAIATH_REF_REPOS_LOCK')
    art = ctx.layout.get('artifacts')
    if not lp and art:  # live (--artifacts) and dump both carry the lock there
        lp = str(Path(art) / 'reference-repos.lock.json')
    lock = _rjson(Path(lp)) if lp else None
    refs = {r.get('id'): r.get('status') for r in (lock or {}).get('repos') or [] if isinstance(r, dict)}
    requested = any(isinstance(c.get('ref_research'), dict) and c['ref_research'].get('status') in ('done', 'none-found')
                    for c in comps)
    return dict(revision=sc.get('revision'), components=len(comps),
                needs_user=sum(1 for c in comps if c.get('decision') == 'needs-user'),
                assumed=_sc_assumed_count(sc),
                ref_status=refs or (None if requested else 'not-requested'), research_requested=requested,
                gguf_analysis=gguf)


# --- scope conclusions ---
def _sc_str(v):
    if isinstance(v, bool):
        return ''
    return v if isinstance(v, str) else (str(v) if isinstance(v, (int, float)) else '')


def _sc_dicts(v):
    return [x for x in v if isinstance(x, dict)] if isinstance(v, list) else []


def _sc_prd_lines(td):
    try:
        return (Path(td) / 'prd.md').read_text(encoding='utf-8').splitlines()
    except (OSError, ValueError):
        return None


def _sc_line_text(prd, spec):
    if prd is None or not isinstance(spec, str):
        return ''
    m = re.fullmatch(r'\s*(\d+)\s*(?:-\s*(\d+))?\s*', spec)
    if not m:
        return ''
    a = int(m.group(1))
    b = int(m.group(2) or a)
    if a < 1 or b < a or b > len(prd):
        return ''
    return ' '.join(x.strip() for x in prd[a - 1:b] if x.strip())


def _sc_empty_conclusions():
    return dict(source='', must_do=[], not_done=[], not_done_note='', reference=dict(used=[], not_used=[], conclusion=''),
                assumptions=[], deferred=[])


def _sc_ints(v):
    return [x for x in v if isinstance(x, int) and not isinstance(x, bool)] if isinstance(v, list) else []


def _sc_strs(v):
    return [_sc_str(x) for x in v if isinstance(x, (str, int, float)) and not isinstance(x, bool)]         if isinstance(v, list) else []


def _sc_deliv(v):
    return [dict(id=_sc_str(d.get('id')), what=_sc_str(d.get('what'))) for d in _sc_dicts(v)]


def _sc_legacy_deferred(q):
    return dict(id=_sc_str(q.get('id')), component=_sc_str(q.get('component')), question=_sc_str(q.get('question')),
                route='user', missing=_sc_str(q.get('missing')), why_scope_cannot='',
                design_will_have='', why_user_only=_sc_str(q.get('why_user_only')),
                options=_sc_strs(q.get('options')), default=_sc_str(q.get('default')), plan_decision=None)


def _sc_deferred(q, rev):
    pd = q.get('plan_decision')
    if isinstance(pd, dict):
        pr = pd.get('revision')
        pd = dict(choice=_sc_str(pd.get('choice')), outcome=_sc_str(pd.get('outcome')), basis=_sc_str(pd.get('basis')),
                  by=_sc_str(pd.get('by')), revision=pr if isinstance(pr, int) and not isinstance(pr, bool) else None,
                  current=isinstance(pr, int) and not isinstance(pr, bool) and pr == rev)
    else:
        pd = None
    return dict(id=_sc_str(q.get('id')), component=_sc_str(q.get('component')), question=_sc_str(q.get('question')),
                route='user' if q.get('route') == 'user' else 'design', missing=_sc_str(q.get('missing')),
                why_scope_cannot=_sc_str(q.get('why_scope_cannot')), design_will_have=_sc_str(q.get('design_will_have')),
                why_user_only=_sc_str(q.get('why_user_only')), options=_sc_strs(q.get('options')),
                default=_sc_str(q.get('default')), plan_decision=pd)


def _sc_diff_hunks(path):
    """{file: [(old_first, old_last)]} from a unified diff (resolve.diff); None when there is no diff."""
    try:
        txt = Path(path).read_text(encoding='utf-8', errors='replace')
    except (OSError, TypeError):
        return None
    out, cur = {}, None
    for ln in txt.splitlines():
        if ln.startswith('diff --git '):
            cur = out.setdefault(ln.rsplit(' b/', 1)[1], []) if ' b/' in ln else None
        elif cur is not None and (m := re.match(r'@@ -(\d+)(?:,(\d+))? ', ln)):
            a, n = int(m.group(1)), int(m.group(2) or 1)
            cur.append((a, a + max(n, 1) - 1))
    return out


def _sc_marks(fid, counterpart, plan, hunks):
    """Cheap honesty marks of one used finding: (in_plan, in_diff); None = no source to judge by.
    in_plan: plan.md names the finding id or its LAIATH counterpart file. in_diff: the diff changes the
    counterpart's lines (old side), or the counterpart file when it has no line range. A counterpart that
    does not start with a path (free text, no '/') is matched by the finding id only."""
    m = re.match(r'\s*([^:\s]+)(?::(\d+)(?:-(\d+))?)?', counterpart)
    cfile = m.group(1) if m and '/' in m.group(1) else ''
    in_plan = None if plan is None else bool(
        (fid and re.search(r'(?<![\w-])' + re.escape(fid) + r'(?![\w-])', plan))
        or (cfile and cfile.removeprefix('laiath/crates/') in plan))
    if hunks is None or not cfile:
        return in_plan, None
    if cfile not in hunks:
        return in_plan, False
    if not m.group(2):
        return in_plan, True
    lo = int(m.group(2))
    hi = int(m.group(3) or lo)
    return in_plan, any(a <= hi and lo <= b for a, b in hunks[cfile])


def _sc_conclusions(sc, comps, findings, plan=None, hunks=None):
    ch = sc.get('conclusions')
    if not isinstance(ch, dict):
        ch = None
    out = _sc_empty_conclusions()
    if ch is None:
        out['source'] = 'derived'
        out['must_do'] = [dict(component=c['id'], name=c['name'], deliverables=c['deliverables'])
                          for c in comps if c['decision'] == 'include']
        out['not_done'] = [dict(component=c['id'], name=c['name'], reason=c['rationale'],
                                prd=dict(lines=[], quote=' '.join(p['quote'] for p in c['prd'] if p['quote'])),
                                no_dependency=None) for c in comps if c['decision'] == 'exclude']
        qs = _sc_dicts(sc.get('open_questions'))
        out['assumptions'] = [dict(id=_sc_str(q.get('id')), component=_sc_str(q.get('component')),
                                   assumption=_sc_str(q.get('question')), by='', correct_if_wrong=True)
                              for q in qs if q.get('assumed') is True]
        out['deferred'] = [_sc_legacy_deferred(q) for q in qs if q.get('assumed') is not True]
        return out
    out['source'] = 'chapter'
    out['must_do'] = [dict(component=_sc_str(m.get('component')), name=_sc_str(m.get('name')),
                           deliverables=_sc_deliv(m.get('deliverables'))) for m in _sc_dicts(ch.get('must_do'))]
    nd = []
    for n in _sc_dicts(ch.get('not_done')):
        pr = n.get('prd') if isinstance(n.get('prd'), dict) else {}
        dep = n.get('no_dependency')
        nd.append(dict(component=_sc_str(n.get('component')), name=_sc_str(n.get('name')),
                       reason=_sc_str(n.get('reason')),
                       prd=dict(lines=_sc_ints(pr.get('lines')), quote=_sc_str(pr.get('quote'))),
                       no_dependency=dict(checked=_sc_strs(dep.get('checked')), how=_sc_str(dep.get('how')))
                       if isinstance(dep, dict) else None))
    out['not_done'] = nd
    out['not_done_note'] = _sc_str(ch.get('not_done_note'))
    ref = ch.get('reference') if isinstance(ch.get('reference'), dict) else {}
    byid = {f['id']: f for f in findings}
    used = []
    for u in _sc_dicts(ref.get('used')):
        fid = _sc_str(u.get('finding'))
        f = byid.get(fid, {})
        in_plan, in_diff = _sc_marks(fid, f.get('counterpart', ''), plan, hunks)
        used.append(dict(finding=fid, must_do=_sc_str(u.get('must_do')),
                         how=_sc_str(u.get('how')), repo=f.get('repo', ''), where=f.get('where', ''),
                         what=f.get('what', ''), counterpart=f.get('counterpart', ''),
                         in_plan=in_plan, in_diff=in_diff))
    not_used = []
    for u in _sc_dicts(ref.get('not_used')):
        f = byid.get(_sc_str(u.get('finding')), {})
        not_used.append(dict(finding=_sc_str(u.get('finding')), why=_sc_str(u.get('why')), repo=f.get('repo', ''),
                             where=f.get('where', ''), what=f.get('what', '')))
    out['reference'] = dict(used=used, not_used=not_used, conclusion=_sc_str(ref.get('conclusion')))
    out['assumptions'] = [dict(id=_sc_str(a.get('id')), component=_sc_str(a.get('component')),
                               assumption=_sc_str(a.get('assumption')), by=_sc_str(a.get('by')),
                               correct_if_wrong=a.get('correct_if_wrong') is True)
                          for a in _sc_dicts(ch.get('assumptions'))]
    out['deferred'] = [_sc_deferred(q, sc.get('revision')) for q in _sc_dicts(ch.get('deferred'))] + \
        [_sc_legacy_deferred(q) for q in _sc_dicts(ch.get('user_questions'))]
    return out


def _sc_empty(state, file):
    return dict(state=state, present=False, file=file, revision=None, written_at=None,
                counts=dict(include=0, exclude=0, needs_user=0, other=0, deferred=0, decided=0), components=[],
                conclusions=_sc_empty_conclusions(), findings=[], questions=[], proposals=[], not_requirements=[])


def scope_section(ctx):
    """Scope conclusions for the page: normalised, display-ready lists; conclusions only (no validate())."""
    td = ctx.task_dir
    if td is None:
        return _sc_empty('no-task', None)
    sv = _scope_validate(ctx)
    td = Path(td)
    file = f'{td.name}/scope/scope.json'
    sc = sv.load_scope(td)
    if sc is None:
        if not sv.scope_path(td).exists():
            return _sc_empty('legacy' if sv.created_before_scope_stage(td) else 'missing', file)
        return _sc_empty('unreadable', file)
    prd = _sc_prd_lines(td)
    comps = []
    counts = dict(include=0, exclude=0, needs_user=0, other=0, deferred=0, decided=0)
    for c in _sc_dicts(sc.get('components')):
        dec = _sc_str(c.get('decision'))
        if dec != 'deferred':
            counts[{'include': 'include', 'exclude': 'exclude', 'needs-user': 'needs_user'}.get(dec, 'other')] += 1
        rr = c.get('ref_research')
        comps.append(dict(
            id=_sc_str(c.get('id')), name=_sc_str(c.get('name')), decision=dec, rationale=_sc_str(c.get('rationale')),
            prd=[dict(lines=_sc_str(s.get('lines')), quote=_sc_str(s.get('quote'))) for s in _sc_dicts(c.get('source'))],
            deliverables=[dict(id=_sc_str(d.get('id')), what=_sc_str(d.get('what')))
                          for d in _sc_dicts(c.get('deliverables'))],
            research=dict(status=_sc_str(rr.get('status')), reason=_sc_str(rr.get('reason')),
                          searched=_sc_strs(rr.get('searched')))
            if isinstance(rr, dict) else None))
    pb = sc.get('produced_by')
    rev = sc.get('revision')
    findings = [dict(id=_sc_str(f.get('id')), component=_sc_str(f.get('component')), repo=_sc_str(f.get('repo')),
                     where=_sc_str(f.get('path_line')), what=_sc_str(f.get('what')),
                     reusable=_sc_str(f.get('borrowable')), why=_sc_str(f.get('why')),
                     counterpart=_sc_str(f.get('laiath_counterpart')))
                for f in _sc_dicts(sc.get('reference_findings'))]
    try:
        plan = (td / 'plan.md').read_text(encoding='utf-8')
    except (OSError, ValueError):
        plan = None
    art = (getattr(ctx, 'layout', None) or {}).get('artifacts')
    hunks = _sc_diff_hunks(Path(art) / 'resolve.diff') if art else None  # the task diff; written when resolve ends
    concl = _sc_conclusions(sc, comps, findings, plan, hunks)
    counts['deferred'] = len(concl['deferred'])
    counts['decided'] = sum(1 for q in concl['deferred'] if q['plan_decision'] and q['plan_decision']['current'])
    out = _sc_empty('ok', file)
    out.update(
        present=True, revision=rev if isinstance(rev, int) and not isinstance(rev, bool) else None,
        written_at=(pb.get('ended_at') if isinstance(pb, dict) and isinstance(pb.get('ended_at'), str) else None),
        counts=counts, components=comps,
        conclusions=concl, findings=findings,
        questions=[dict(id=_sc_str(q.get('id')), component=_sc_str(q.get('component')),
                        question=_sc_str(q.get('question')), blocking=q.get('blocking') is True,
                        assumed=q.get('assumed') is True) for q in _sc_dicts(sc.get('open_questions'))],
        proposals=[dict(id=_sc_str(p.get('id')), kind=_sc_str(p.get('kind')), label=_sc_str(p.get('label')),
                        why=_sc_str(p.get('why'))) for p in _sc_dicts(sc.get('registry_proposals'))],
        not_requirements=[dict(lines=_sc_str(n.get('lines')), kind=_sc_str(n.get('class')),
                               text=_sc_line_text(prd, n.get('lines'))) for n in _sc_dicts(sc.get('non_requirement_lines'))])
    return out
# --- end scope conclusions ---


# --- machine facts (read-only consumer of <task>/scope/machine-facts.json, schema laiath.machine-facts/v1) ---
def machine_facts_section(ctx):
    def out(path, error=None, generated_at=None, target=None, facts=None):
        return dict(present=False if error or facts is None else True, path=path, error=error,
                    generated_at=generated_at, target=target, facts=facts or [])
    td = ctx.task_dir
    if td is None:
        return out(None)
    p = Path(td) / 'scope' / 'machine-facts.json'
    if not p.is_file():
        return out(str(p))
    try:
        d = json.loads(p.read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        return out(str(p), error='unreadable: %s' % e)
    if not isinstance(d, dict) or d.get('schema') != 'laiath.machine-facts/v1':
        return out(str(p), error='unsupported schema: %r' % (d.get('schema') if isinstance(d, dict) else None))
    raw = d.get('facts')
    if not isinstance(raw, dict):
        return out(str(p), error='facts is not an object')
    def unk(v):  # known composite: value.unknown_fields; all-fields-unknown composite: top-level unknown_fields
        u = (v.get('value') or {}).get('unknown_fields') if isinstance(v.get('value') or {}, dict) else None
        if not isinstance(u, dict) or not u:
            u = v.get('unknown_fields')
        return u if isinstance(u, dict) else {}
    def applicable(v):  # a known fact whose value says `applicable: false` (n/a on this target), else True
        return not (isinstance(v.get('value'), dict) and v['value'].get('applicable') is False)
    facts = [dict(id=k, status=v.get('status'), summary=v.get('summary'), source=v.get('source'), reason=v.get('reason'),
                  unknown_fields=unk(v), applicable=applicable(v))
             for k, v in raw.items() if isinstance(v, dict)]
    tg = d.get('target')
    return out(str(p), generated_at=d.get('generated_at'), target=tg if isinstance(tg, dict) else None, facts=facts)
# --- end machine facts ---


# --- precheck (read-only: the flow `precheck` stage records; task.json type, host-ready.json, platforms-input.json + the
# platform profile under <laiath>/.laiath/platforms/, intake.json). One row per step; status ok / partly / fail / missing.
def _precheck_json(p):
    try:
        return json.loads(Path(p).read_text(encoding='utf-8')), None
    except FileNotFoundError:
        return None, None
    except (OSError, ValueError) as e:
        return None, 'unreadable: %s' % e


def _precheck_row(step, file, status, lines=(), error=None):
    return dict(step=step, file=file, status='fail' if error else status, lines=[error] if error else list(lines))


def precheck_section(ctx):
    td = ctx.task_dir
    if td is None:
        return dict(present=False, rows=[])
    td = Path(td)
    rows = []
    d, err = _precheck_json(td / 'task.json')
    tt = ((d or {}).get('meta') or {}).get('task_type') if isinstance(d, dict) else None
    rows.append(_precheck_row('task type', 'task.json', 'ok' if isinstance(tt, str) and tt else 'missing',
                           [tt] if isinstance(tt, str) and tt else [], err))
    d, err = _precheck_json(td / 'host-ready.json')
    if isinstance(d, dict):
        items = [i for i in d.get('items') or [] if isinstance(i, dict)]
        n = {k: sum(1 for i in items if i.get('status') == k) for k in ('ok', 'fail', 'unknown')}
        tg = d.get('target') if isinstance(d.get('target'), dict) else {}
        lines = ['%d ok, %d fail, %d unknown; %s %s:%s' % (n['ok'], n['fail'], n['unknown'], tg.get('os') or '?',
                                                          tg.get('exec') or '?', tg.get('ref') or '?')]
        lines += ['%s: %s%s' % (i.get('id'), i.get('detail') or '', ' (fix: %s)' % i['fix'] if i.get('fix') else '')
                  for i in items if i.get('status') == 'fail']
        rows.append(_precheck_row('host readiness', 'host-ready.json',
                               'fail' if n['fail'] else 'partly' if n['unknown'] else 'ok', lines))
    else:
        rows.append(_precheck_row('host readiness', 'host-ready.json', 'missing', [], err))
    d, err = _precheck_json(td / 'platforms-input.json')
    plats = [r for r in d if isinstance(r, dict)] if isinstance(d, list) else []
    if plats:
        laiath = getattr(getattr(ctx, 'args', None), 'laiath', None)
        worst = 'ok'
        lines = []
        for r in plats:
            et = r.get('exec_target') if isinstance(r.get('exec_target'), dict) else {}
            lines.append('%s: %s, %s:%s' % (r.get('id'), r.get('os') or '?', et.get('kind') or '?', et.get('ref') or '?'))
            prof, perr = _precheck_json(_state_dir(laiath) / 'platforms' / ('%s.json' % r.get('id'))) if laiath else (None, None)
            if not isinstance(prof, dict):
                pst, worst = 'profile ' + (perr or 'missing'), 'partly' if worst == 'ok' else worst
            elif not prof.get('trusted'):
                pst, worst = 'profile untrusted: %s' % ', '.join(map(str, prof.get('reasons') or [])), 'fail'
            elif not prof.get('confirmed_by'):
                pst, worst = 'profile trusted, not confirmed by the user', 'partly' if worst == 'ok' else worst
            else:
                pst = 'profile trusted, confirmed by %s' % prof['confirmed_by']
            lines.append('  ' + pst)
            if r.get('user_quote'):
                lines.append('  "%s"' % r['user_quote'])
        rows.append(_precheck_row('platform', 'platforms-input.json', worst, lines, err))
    else:
        rows.append(_precheck_row('platform', 'platforms-input.json', 'missing', [], err or (None if d is None or isinstance(d, list)
                                                                                         else 'not a JSON array')))
    d, err = _precheck_json(td / 'intake.json')
    if isinstance(d, dict):
        sha = str(d.get('sha256') or '')
        rows.append(_precheck_row('model intake', 'intake.json', 'ok', [
            str(d.get('gguf_path') or '?'),
            '%s%s, sha256 %s' % (d.get('form') or '?', ', converted' if d.get('converted') else '', sha[:12] or '?')]))
    else:
        rows.append(_precheck_row('model intake', 'intake.json', 'missing', [], err))
    return dict(present=any(r['status'] != 'missing' for r in rows), rows=rows)
# --- end precheck ---


# --- in-repo precedents (read-only: the `## In-repo precedents` table of <task>/plan.md or plan-lite.md,
# .claude/agents/plan.md Step 2; `precedent-missed` lines of <task>/check-findings.md, .claude/agents/check.md step 5) ---
_PREC_KINDS = ('reuse', 'extend', 'borrow', 'new')
_PREC_REQUIRED = ('model-enable', 'feature-enable')
_PREC_HEAD = re.compile(r'^#{2,3}\s+(?:\d+[.)]\s*)?In-repo precedents\s*$', re.I)
_PREC_KIND = re.compile(r'^[\s*_`]*(reuse|extend|borrow|new)\b', re.I)
_PREC_FINDING = re.compile(r'FINDING\s+(\w+)\s+(\S+)\s+precedent-missed\b')


def _prec_out(state, file=None, task_type=None, rows=(), findings=()):
    rows = list(rows)
    counts = {k: 0 for k in _PREC_KINDS + ('other',)}
    for r in rows:
        counts[r['kind']] += 1
    return dict(state=state, file=file, task_type=task_type, rows=rows, counts=counts, findings=list(findings))


def _prec_rows(text):
    """Rows of the `## In-repo precedents` table, or None when the heading is absent. Borrowed from perf_view.py:96-107."""
    lines = text.splitlines()
    start = next((i + 1 for i, ln in enumerate(lines) if _PREC_HEAD.match(ln.strip())), None)
    if start is None:
        return None
    tbl = []
    for ln in lines[start:]:
        s = ln.strip()
        if re.match(r'^#{1,3}\s', s):
            break
        if s.startswith('|'):
            tbl.append([c.strip() for c in re.split(r'(?<!\\)\|', s.strip('|'))])
    sep = [all(set(c) <= set('-: ') for c in r) for r in tbl]
    rows = []
    for i, r in enumerate(tbl):
        if sep[i] or (i + 1 < len(tbl) and sep[i + 1]):  # separator row, or the header row above it
            continue
        r = (r + [''] * 4)[:3] + [' | '.join(r[3:]) if len(r) > 3 else '']
        m = _PREC_KIND.match(r[3])
        rows.append(dict(feature=r[0], precedent=r[1], where=r[2], outcome=r[3],
                         kind=m.group(1).lower() if m else 'other'))
    return rows


def precedents_section(ctx):
    td = ctx.task_dir
    if td is None:
        return _prec_out('no-task')
    td = Path(td)
    d, _ = _precheck_json(td / 'task.json')
    tt = ((d or {}).get('meta') or {}).get('task_type') if isinstance(d, dict) else None
    tt = tt if isinstance(tt, str) and tt else None
    findings = []
    try:
        for ln in (td / 'check-findings.md').read_text(encoding='utf-8').splitlines():
            m = _PREC_FINDING.search(ln)
            if m:
                findings.append(dict(severity=m.group(1), where=m.group(2), text=ln.strip().lstrip('-* ').strip()))
    except (OSError, ValueError):
        pass
    first = None
    for name in ('plan.md', 'plan-lite.md'):
        p = td / name
        if not p.is_file():
            continue
        first = first or name
        try:
            rows = _prec_rows(p.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return _prec_out('unreadable', name, tt, findings=findings)
        if rows is not None:
            return _prec_out('ok' if rows else 'empty', name, tt, rows, findings)
    if first is None:
        return _prec_out('no-plan', None, tt, findings=findings)
    return _prec_out('missing' if tt in _PREC_REQUIRED else 'not-required', first, tt, findings=findings)
# --- end in-repo precedents ---


# --- boxes (read-only: one card per GPU box of <task>/gpu-target.json; only the box name, never exec/sync strings) ---
_BOX_RECENT = 5


def _boxes_empty():
    return dict(present=False, head=None, cards=[])


def _box_slug(n):
    return re.sub(r'[^A-Za-z0-9_-]', '_', str(n))


def _box_head(td):
    try:
        import subprocess
        r = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=str(td), capture_output=True, text=True, timeout=5)
        h = r.stdout.strip()
        return h if r.returncode == 0 and re.fullmatch(r'[0-9a-f]{7,64}', h) else None
    except Exception:
        return None


def _box_host(s):
    """Host of an exec id `user@host` or a marker label `<bdf>@<host> (<name>)`, else None (matching only, never shown)."""
    m = re.search(r'@([^\s()@]+)', str(s or ''))
    return m.group(1) if m else None


def _label_name(s):
    """Box name of a marker label `<bdf>@<host> (<name>)`, else None."""
    m = re.search(r'\(([^()]+)\)\s*$', str(s or ''))
    return m.group(1) if m else None


def _box_card(td, name, head, ready, jobs, claims, runs, items, ctx_now=None, eid=None, primary=None, key=None,
              shared=False):
    """`eid` = the box's exec id (`user@host`); `key` = its box key (`gpu_target.box_key`: exec id plus device pin,
    defaults to `eid`); `shared` = another card is on the same host (HG-006: two pinned GPUs of one host), so the
    label host cannot tell the two apart and the label's box name decides; `primary` = this named box has the
    primary's exec and device, so it is the primary card and also owns the legacy `primary` markers, claims and subtasks."""
    slug = _box_slug(name)
    primary = name == 'primary' if primary is None else primary
    slugs = {slug, 'primary'} if primary else {slug}
    host = _box_host(eid)
    key = key or eid
    join = None
    if not primary:
        ent = ready.get(key) if key else None  # box-ready.json is keyed by box key; a name can be reused by another box
        if not isinstance(ent, dict):
            ent = next((v for v in ready.values() if isinstance(v, dict) and v.get('name') == name), None)
        c = ent.get('commit') if isinstance(ent, dict) else None
        join = dict(commit=c[:12] if isinstance(c, str) else None, ts=(ent or {}).get('ts'),
                    state='unjoined' if ent is None else ('current' if head and c == head else 'stale'))

    def on_box(j):
        # the marker label names the host that runs the case; the marker file name only says which box launched it
        h = _box_host(j.get('box'))
        if h and host:
            if not (shared and h == host):
                return h == host
            n = _label_name(j.get('box'))  # same host as another card: the label's box name tells the GPU
            if n:
                return _box_slug(n) in slugs
        return _box_slug(j.get('box_name') or j.get('box') or 'primary') in slugs
    running = [dict(case=j.get('case'), tier=j.get('tier'), age_s=j.get('age_s')) for j in jobs if on_box(j)]
    # a round's `joined` keys are box keys; a host-only key is a round joined before the device pin was in the key
    mine = [c for c in claims if _box_slug(c['box']) in slugs
            and not (key and c.get('eids') and key not in c['eids'] and eid not in c['eids'])]
    claimed = [dict(case=c['case'], ts=c['ts']) for c in mine if c['state'] == 'running']
    seen = {str(r['case']) for r in running}  # a running claim is a running case even without a live job marker
    now = _its(ctx_now) if ctx_now is not None else None
    for c in claimed:
        if c['case'] not in seen:
            # sweep-state stamps local time without a zone
            age = None
            try:
                age = round(now - time.mktime(time.strptime(c['ts'], '%Y-%m-%dT%H:%M:%S')), 1) if now and c['ts'] else None
            except (ValueError, TypeError):
                pass
            running.append(dict(case=c['case'], tier=None, age_s=age))
    for r in running:  # newest run log of the case, basename only
        try:
            logs = sorted((Path(td) / 'runs').glob(f"{r['case']}-*.log"), key=lambda p: p.stat().st_mtime)
            if now and r.get('age_s') is not None:  # a log older than this run is an earlier run's, not this one's
                logs = [p for p in logs if p.stat().st_mtime >= now - r['age_s'] - 60]
            r['log'] = logs[-1].name if logs else None
        except (OSError, ValueError):
            r['log'] = None
    done = sorted((c for c in mine if c['state'] == 'done'), key=lambda c: c['ts'] or '', reverse=True)[:_BOX_RECENT]
    finished = [dict(case=c['case'], result=c['outcome'], secs=runs.get((c['case'], c['log'])), ts=c['ts']) for c in done]
    subs = [dict(id=i.get('id'), title=str(i.get('title') or '')[:80], owner=i.get('owner'))
            for i in items if i.get('status') == 'in_progress' and _box_slug(i.get('box') or 'primary') in slugs]
    infra = None
    for s in sorted(slugs):
        f = _rjson(Path(td) / ('infra.json' if s == 'primary' else f'infra.{s}.json'))
        if isinstance(f, dict) and f.get('state') not in (None, 'ok'):
            infra = f
    down = infra is not None
    state = 'down' if down else ('running' if running or claimed else 'idle')
    why = ' '.join(str(infra.get(k)) for k in ('kind', 'detail') if infra.get(k)) if down else None
    return dict(name=name, infra=why, role='primary' if primary else 'secondary', state=state, join=join, running=running,
                claimed=claimed, finished=finished, subtasks=subs)


def boxes_section(ctx):
    td = ctx.task_dir
    if td is None:
        return _boxes_empty()
    td = Path(td)
    try:
        _sweep_mod(ctx)  # puts the .laiath/scripts dir on sys.path
        try:
            import gpu_target
        except ImportError:  # the task dir's own repo (<repo>/.laiath/tasks/<task>) names the scripts dir
            sd = str(td.parents[1] / 'scripts')
            if sd not in sys.path:
                sys.path.append(sd)
            import gpu_target
        targets = gpu_target.boxes(td) or {}
        eids = {n: gpu_target.exec_id((e or {}).get('LAIATH_GPU_EXEC')) for n, e in targets.items()}
        # HG-006: box key = exec id plus device pin, so two pinned GPUs of one host are two boxes
        bkey = getattr(gpu_target, 'box_key', None)  # an older checkout's gpu_target has no box_key: host only
        keys = {n: bkey((e or {}).get('LAIATH_GPU_EXEC'), (e or {}).get('LAIATH_GPU_SELECTOR')) if bkey else eids[n]
                for n, e in targets.items()}
        names = list(targets)
    except Exception:
        names, eids, keys = [], {}, {}
    if not names:
        return _boxes_empty()
    # a named box with the primary's exec and device IS the primary: one card under its name, not two
    twin = next((n for n in names if n != 'primary' and keys.get('primary') and keys.get(n) == keys['primary']), None)
    if twin:
        names.remove('primary')
    hosts = [_box_host(eids.get(n)) for n in names]
    names.sort(key=lambda b: (b not in ('primary', twin), b))
    head = _box_head(td)
    ready = _rjson(td / 'box-ready.json')
    ready = ready if isinstance(ready, dict) else {}
    try:
        jobs = [j for j in _live_jobs(td, ctx.now, local=ctx.mode == 'local') if j.get('relation') == 'current']
    except Exception:
        jobs = []
    claims = []
    ss = _rjson(td / 'sweep-state.json')
    rounds = ss.get('rounds') if isinstance(ss, dict) else None
    for rnd in (rounds[-1:] if isinstance(rounds, list) else []):
        joined = rnd.get('joined') if isinstance(rnd, dict) and isinstance(rnd.get('joined'), dict) else {}
        for c in (rnd.get('cases') or []) if isinstance(rnd, dict) else []:
            cl = c.get('claim') if isinstance(c, dict) else None
            if isinstance(cl, dict) and cl.get('box'):
                # exec ids the claim's box name stood for in that round (a name can later point at another box)
                ce = [k for k, v in joined.items() if isinstance(v, dict) and v.get('name') == cl['box']]
                claims.append(dict(case=str(c.get('id')), box=str(cl['box']), state=cl.get('state'), eids=ce,
                                   outcome=cl.get('outcome'), log=cl.get('log'), ts=cl.get('ts')))
    runs = {}
    for r in _rjsonl(td / 'validation-runs.jsonl'):
        if isinstance(r, dict) and isinstance(r.get('duration_s'), (int, float)):
            runs[(str(r.get('case')), r.get('artifact'))] = round(r['duration_s'])
    led = _rjson(td / 'subtasks.json')
    items = list(led['items'].values()) if isinstance(led, dict) and isinstance(led.get('items'), dict) else []
    items = [i for i in items if isinstance(i, dict)]
    cards = []
    for n in names:
        try:
            h = _box_host(eids.get(n))
            cards.append(_box_card(td, n, head, ready, jobs, claims, runs, items, ctx.now, eid=eids.get(n),
                                   primary=n in ('primary', twin), key=keys.get(n),
                                   shared=bool(h) and hosts.count(h) > 1))
        except Exception:
            cards.append(dict(name=n, role='primary' if n in ('primary', twin) else 'secondary', state='idle', join=None,
                              running=[], claimed=[], finished=[], subtasks=[]))
    return dict(present=True, head=head[:12] if head else None, cards=cards)
# --- end boxes ---


def _cached(ctx, key, fn):
    if key not in ctx.cache:
        ctx.cache[key] = fn()
    return ctx.cache[key]


def flow_section(ctx):
    import flow_state
    import flow_verify
    fp = _HERE / 'flow.json'
    with open(fp, 'r', encoding='utf-8') as f:
        flow = json.load(f)
    res = _cached(ctx, 'flow', lambda: flow_state.compute(ctx, flow))
    sec = res['flow']
    if ctx.task_dir is not None and _testset(ctx.task_dir):  # idempotent: `res` is cached
        ct = {n['id']: n.get('committed_tiers') for n in flow.get('nodes', []) if isinstance(n, dict)}
        for n in sec.get('nodes', []):
            if ct.get(n.get('id')):
                n['cases'] = dict(zip(('pass', 'total'), tier_counts(ctx.task_dir, ct[n['id']])))
    if ctx.task_dir is not None and not any(n.get('id') == 'perf_basis' for n in sec.get('nodes', [])):
        try:
            import perf_flow
            psec = perf_section(ctx)
            pn, pe = perf_flow.lane(psec, sec.get('nodes', []))
            wn, we = perf_flow.workflow_row(psec, pn)
            pn, pe = pn + wn, pe + we
            sec['nodes'].extend(pn)
            sec['edges'].extend(pe)
        except Exception as ex:
            ctx.warnings.append('perf lane: %s: %s' % (type(ex).__name__, ex))
    lj = getattr(ctx.args, 'laiath', None)
    if lj and Path(lj).is_dir():
        a = flow_verify.assess(flow, lj)
        sec['drift'], sec['drift_kind'], sec['drift_severity'], sec['drift_nodes'] = (
            a['drift'], a['kind'], a['severity'], a['nodes'])
        sec['stale'] = a['kind'] == 'stale'  # model behind its own workflow files; 'skew' = checkout is another version
    sec['waiting'] = _flow_waiting(ctx, sec)
    return sec


# --- waiting (HG-005): what the run waits on besides an agent: an open user escalation, a failing host-ready item ---
_LEDGER_TAIL_READ = 262144  # _option_pipeline.LEDGER_TAIL_READ (the monitor imports no hook module)


def _waiting_root(ctx):
    lj = getattr(ctx.args, 'laiath', None)
    if lj and Path(lj).is_dir():
        return Path(lj)
    return Path(ctx.task_dir).parents[2] if ctx.task_dir is not None else None


def _effective_rows(rows):
    """Same rule as _option_pipeline.effective_ledger: last row per (session_id, decision id), minus superseded."""
    order, last = [], {}
    for r in rows:
        d = r.get('decision') if isinstance(r, dict) else None
        if not (isinstance(d, dict) and isinstance(d.get('id'), str)):
            continue
        key = (str(r.get('session_id')), d['id'])
        if key in last:
            order.remove(key)
        order.append(key)
        last[key] = r
    gone = {(k[0], o) for k in order for o in (last[k].get('supersedes') or ()) if isinstance(o, str) and o != k[1]}
    out = []
    for k in order:
        if k in gone:
            continue
        sb = last[k]['decision'].get('superseded_by')
        if isinstance(sb, str) and sb != k[1] and (k[0], sb) in last and (k[0], sb) not in gone:
            continue
        out.append(last[k])
    return out


def _ledger_rows(root):
    p = _state_dir(root) / '.option-pipeline' / 'ledger.jsonl'
    try:
        with open(p, 'rb') as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - _LEDGER_TAIL_READ))
            data = f.read()
        lines = data.decode('utf-8', 'replace').splitlines()
        if size > _LEDGER_TAIL_READ and lines:
            lines = lines[1:]  # the cut first line
    except OSError:
        return []
    rows = []
    for ln in lines:
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if isinstance(r, dict):
            rows.append(r)
    return rows


def _waiting_escalations(ctx, root):
    rows = _ledger_rows(root)
    sids = set(_chain_session_ids(ctx))
    cut = task_scoped(ctx)
    since = None if sids else (cut or ctx.resolve_start)
    out = []
    for r in _effective_rows(rows):
        d = r['decision']
        if d.get('escalated_to_user') is not True or d.get('resolved_by') or d.get('superseded_by'):
            continue
        if r.get('headless') is True and d.get('user_only_reason') == 'authorization':
            continue
        if sids:
            if str(r.get('session_id')) not in sids:
                continue
            if cut is not None:
                t = _its(r.get('ts'))
                if t is None or t < cut:
                    continue
        else:
            t = _its(r.get('ts'))
            if since is None or t is None or t < since:
                continue
        out.append(dict(kind='escalation', ref=d['id'], text='user answer: ' + str(d.get('subject') or d['id'])[:80]))
    return out


def _host_probe_stale(ctx, root, checked_at):
    """True when this run's user answered a resource-access escalation after the host-ready probe ran."""
    sids = set(_chain_session_ids(ctx))
    since = None if sids else (task_scoped(ctx) or ctx.resolve_start)
    for r in _effective_rows(_ledger_rows(root)):
        d = r['decision']
        if d.get('escalated_to_user') is not True or not d.get('resolved_by') or d.get('user_only_reason') != 'resource-access':
            continue
        if sids and str(r.get('session_id')) not in sids:
            continue
        t = _its(r.get('ts'))
        if t is None or t <= checked_at or (since is not None and t < since):
            continue
        if not sids and since is None:
            continue
        return True
    return False


def _host_detail(i):
    det = ' '.join(str(i.get('detail') or '').replace('`', '').split())
    return det if len(det) <= 100 else det[:97] + '...'


def _waiting_host(ctx, root=None):
    d, _err = _precheck_json(Path(ctx.task_dir) / 'host-ready.json')
    if not isinstance(d, dict):
        return []
    checked_at = _its(d.get('checked_at'))
    if checked_at is not None and root is not None and _host_probe_stale(ctx, root, checked_at):
        return []
    tg = d.get('target') if isinstance(d.get('target'), dict) else {}
    out = []
    if tg.get('exec') == 'unnamed':
        out.append(dict(kind='host', ref='target', text='no target box named'))
    for i in d.get('items') or []:
        if isinstance(i, dict) and i.get('status') == 'fail':
            text = 'box %s: %s failed' % (tg.get('ref') or '?', i.get('id'))
            det = _host_detail(i)
            out.append(dict(kind='host', ref=str(i.get('id')), text=text + (': ' + det if det else '')))
    return out


def waiting_reasons(ctx):
    """[{kind, ref, text}]: open user escalations of this run's session(s) and failing host-ready items of the task."""
    def build():
        out = []
        root = _waiting_root(ctx)
        if root is not None:
            try:
                out += _waiting_escalations(ctx, root)
            except Exception:
                pass
        if ctx.task_dir is not None:
            try:
                out += _waiting_host(ctx, root)
            except Exception:
                pass
        return out
    return _cached(ctx, 'waiting', build)


def _subtasks_open(ctx):
    """True when the subtasks ledger (the one the `subtasks` section reads) has a pending or in_progress row."""
    try:
        items = _find_ledger(ctx)
    except Exception:
        return False
    if not isinstance(items, dict):
        return False
    return any(isinstance(it, dict) and it.get('status') in ('pending', 'in_progress') for it in items.values())


def _flow_waiting(ctx, sec):
    try:
        if _subtasks_open(ctx):
            return None
        rs = waiting_reasons(ctx)
    except Exception:
        return None
    if not rs:
        return None
    pos = sec.get('position') or []
    cur = pos[-1] if pos else None
    node = cur
    states = {n.get('id'): n.get('state') for n in sec.get('nodes', []) if isinstance(n, dict)}
    for e in sec.get('edges', []):
        if e.get('from') == cur and e.get('kind') != 'return' and states.get(e.get('to')) == 'idle':
            node = e['to']
            break
    return dict(node=node, reasons=rs)


def _problems_res(ctx):
    import problems
    return _cached(ctx, 'problems', lambda: problems.compute(ctx))


def problems_section(ctx):
    import problems
    return problems.newest_first(_problems_res(ctx)['problems'])


def skills_used_section(ctx):
    """Skills used in the run (plan.md K4): rows from the already loaded run agents; [] without a repo."""
    import skills_used
    lj = getattr(ctx.args, 'laiath', None)
    if lj and Path(lj).is_dir():
        repo = Path(lj)
    elif ctx.task_dir is not None:
        repo = Path(ctx.task_dir).parents[2]
    else:
        return []
    return _cached(ctx, 'skills_used',
                   lambda: skills_used.section(skill_units(ctx), repo))


def skills_by_stage_section(ctx):
    """Skills used per flow stage (plan.md K8/K9): the `skills_used` calls split by the flow act that holds them."""
    import skills_used
    lj = getattr(ctx.args, 'laiath', None)
    if lj and Path(lj).is_dir():
        repo = Path(lj)
    elif ctx.task_dir is not None:
        repo = Path(ctx.task_dir).parents[2]
    else:
        return []

    def build():
        try:
            res, _flow = _flow_res(ctx)
            nodes = [(n['id'], n.get('label') or n['id']) for n in res['flow'].get('nodes', []) if isinstance(n, dict)]
        except Exception as e:
            ctx.warnings.append(f'skills_by_stage flow: {type(e).__name__}: {e}')
            nodes = []
        acts = ctx.cache.get('flow_acts') or {}
        return skills_used.by_stage(skill_units(ctx), repo, acts, nodes)
    return _cached(ctx, 'skills_by_stage', build)


def live_evidence_section(ctx):
    """Live-debug usage panel data (plan K9, C-USEFEED): `{uses, cards}` of this task; the default value without a
    task dir or without the `live_evidence` module. Each unit's case ids and the Problems panel's `no-capture-use`
    `live-capture-miss` rows are handed to `live_evidence.section`. Links only when the page is served (not a dump)."""
    empty = {'uses': [], 'cards': []}
    if ctx.task_dir is None:
        return empty
    try:
        import live_evidence
        import problems
    except ImportError:
        return empty

    def build():
        units = skill_units(ctx)
        prompts = _subtask_prompts(ctx)
        unit_cases = {}
        for aid, key, obj, _t_min in units:
            prompt = obj.prompt if isinstance(obj, Segment) else prompts.get(aid)
            unit_cases[key] = list(dict.fromkeys(problems._ID.findall(problems._task_section(prompt))))
        misses = [p for p in problems_section(ctx)
                  if p.get('kind') == 'live-capture-miss' and p.get('cause') == 'no-capture-use']
        return live_evidence.section(Path(ctx.task_dir), units, ctx.mode != 'dump', unit_cases, misses,
                                     lambda p: map_path(p, ctx.path_map))
    return _cached(ctx, 'live_evidence', build)


DEBUG_NO_GRAPH_HINT = 'debug running, no graph (inline probes only)'


def debug_graph_section(ctx):
    g = dict(_problems_res(ctx)['debug_graph'], hint=None)
    run = ctx.run
    if not g.get('present') and run is not None:  # debug.md: inline probes write no debug-graph.json
        ended = resolve_ended(ctx)
        if any(a.type == 'debug' and agent_running(a, agent_path(ctx, aid), ctx.now, ended=ended)
               for aid, a in run.agents.items()):
            g['hint'] = DEBUG_NO_GRAPH_HINT
    return g


# --- artifacts & iterations (docs/harness/harness-monitor-artifacts.md; plan.md §A1, §A3-§A5) ---
_TOOL_WRITES = ('Write', 'Edit', 'MultiEdit', 'NotebookEdit', 'Bash')


def _artifact_index(ctx):
    """The server's files/index.json under --out (None when absent or --out is not set)."""
    out = getattr(ctx.args, 'out', None)
    return _rjson(Path(out) / 'files' / 'index.json') if out else None


def artifact_sources(ctx):
    """plan.md §A1: what the server's capture and artifacts_section need. Reads .git files only, never spawns git."""
    def build():
        import artifacts
        td = ctx.task_dir
        repo = getattr(ctx.args, 'laiath', None)
        repo = Path(repo) if repo else None
        gd = git_dirs(repo, ctx.path_map) if repo else None
        art = ctx.layout.get('run_dir') or ctx.layout.get('artifacts')
        st = _rjson(Path(art) / 'resolve_state.json') if art else None
        try:
            _flow_res(ctx)
        except Exception as e:
            ctx.warnings.append(f'artifacts: flow: {type(e).__name__}: {e}')
        acts = ctx.cache.get('flow_acts') or {}
        head = git_head(repo, ctx.path_map) if repo else None
        idx = _artifact_index(ctx) or {}
        shas = [c.get('sha') for c in ((idx.get('git') or {}).get('commits') or []) if isinstance(c, dict)]
        prompts = [x.get('prompt') for al in acts.values() for x in al
                   if x.get('agent') is not None and x['agent'].type == 'check']
        tool_t = 0.0
        for a in (ctx.run.agents.values() if ctx.run is not None else ()):
            for t, name, _inp, _m in a.seq:
                if name in _TOOL_WRITES and t is not None and t > tool_t:
                    tool_t = t
        mp = agent_path(ctx, 'MAIN')
        return dict(task_dir=td, task=td.name if td else '', files=artifacts.catalogue(td), repo=repo,
                    gitdir=gd[0] if gd else None, head=head,
                    base_sha=st.get('base_sha') if isinstance(st, dict) else None,
                    pin=artifacts.pin_sha(prompts, shas, head), tool_t=tool_t, main_tx=mp)
    return _cached(ctx, 'artifact_sources', build)


def _artifact_subtasks(ctx):
    """{aid: 'tN' | None}: the agent's latest SUBTASK binding."""
    out = {}
    sp = _subtask_prompts(ctx)
    for aid in (ctx.run.agents if ctx.run is not None else ()):
        m = _SUBTASK_LN.search(sp.get(aid) or '') if aid != 'MAIN' else None
        out[aid] = m.group(1) if m else None
    return out


def artifacts_section(ctx):
    import artifacts
    import flow_state
    src = artifact_sources(ctx)
    if src['task_dir'] is None:
        return DEFAULTS['artifacts'](ctx)
    _res, flow = _flow_res(ctx)
    acts = ctx.cache.get('flow_acts') or {}
    subs = _artifact_subtasks(ctx)
    writes, bashes = [], []
    for aid, a in (ctx.run.agents.items() if ctx.run is not None else ()):
        # a Write/Edit whose tool_result is an error or a hook denial is not an edit (same result lookup as `_bash_calls`)
        wrows = flow_state._write_calls(a)
        wids = [tid for tid, (n, _i) in a.tu.items() if n in ('Write', 'Edit', 'MultiEdit')]
        for k, row in enumerate(wrows):
            res = a.results.get(wids[k]) if len(wids) == len(wrows) else None
            if res and (res[0] or flow_state._never_ran(a, wids[k], res)):
                continue
            writes.append((row[0], row[1], aid, a.type, subs.get(aid)))
        for row in flow_state._bash_calls(a):
            bashes.append((row[0], row[1], aid, a.type))
    act_index, act_counts, triggers = [], {}, {}
    for node, al in acts.items():
        act_counts[node] = len(al)
        triggers[node] = [x.get('trigger') for x in sorted(al, key=lambda x: x['t'])]
        for x in al:
            if x.get('aid') is not None:
                act_index.append((node, x['aid'], x['t'], x.get('t_end'), x.get('trigger')))
    labels = {n['id']: n.get('label') or n['id'] for n in flow.get('nodes', []) if isinstance(n, dict) and 'id' in n}
    wall = {n: s.get('wall_s') or 0 for n, s in stages_data(ctx)['stages'].items()}
    try:  # perf rounds are read-only from the perf section (handoff perf.followup.rounds via perf_view)
        prounds = (perf_section(ctx) or {}).get('rounds') or []
    except Exception as e:
        ctx.warnings.append(f'artifacts: perf rounds: {type(e).__name__}: {e}')
        prounds = []
    return artifacts.section(src, _artifact_index(ctx), writes, bashes, act_index, act_counts, labels, triggers, wall,
                             getattr(ctx.args, 'extra_links', None), prounds)
# --- end artifacts ---


def _epic_cost_step(sids=None):
    """Multi-sid twin of _cost_step: state {sid: {n, all, real}}, same field reads; every session when `sids` is None."""
    want = None if sids is None else set(sids)

    def step(st, d, _i):
        a = d.get('attributes') or {}
        sid = a.get('session.id')
        if d.get('event') != 'api_request' or not isinstance(sid, str) or (want is not None and sid not in want):
            return
        c = _num(a.get('cost_usd'))
        s = st.setdefault(sid, {'n': 0, 'all': 0.0, 'real': 0.0})
        s['n'] += 1
        s['all'] += c
        if a.get('query_source') not in AUX_SOURCES:
            s['real'] += c
    return step


def _epic_session_costs(ctx, sids, since=None):
    """{sid: (real, incl_aux) | None}: one fold over the events file for all candidate sids (DA-6), from the
    earliest candidate's start (`since`) when known. The fold keeps every session's figures under one key, so a new
    candidate session does not refold the whole file, and it is kept across processes (_fold_cache_save)."""
    sids = sorted(set(sids))
    ev = ctx.layout.get('events')
    if not ev or not sids:
        return {s: None for s in sids}
    _fold_cache_load(ctx)
    try:
        st = hra_lib.fold_lines([ev], 'epiccost:all', dict, _epic_cost_step(), skip=_COST_SKIP,
                                since=_events_since(ctx, since))
    except Exception:
        return {s: None for s in sids}
    _fold_cache_save(ctx)
    out = {}
    for s in sids:
        try:
            out[s] = (round(st[s]['real'], 4), round(st[s]['all'], 4)) if st.get(s, {}).get('n') else None
        except Exception:
            out[s] = None
    return out


def _epic_sessions(ctx):
    """Candidate sessions: every <sid>.jsonl of the project dir (subagent files live below <sid>/, never listed).
    A candidate whose cwd differs from the bound main transcript's gets first_ts None, which epic_view reports as unbound."""
    import epic_view
    pdir = getattr(ctx.args, 'projects_dir', None)
    if not pdir:
        return []
    files = sorted(f for f in Path(pdir).glob('*.jsonl') if _UUID_RE.match(f.stem))
    mains = main_paths(ctx)
    main_cwd = (_chain_facts(mains[-1]) or {}).get('cwd') if mains else None
    facts_of = {f: _chain_facts(f) or {} for f in files}
    starts = [epic_view._its(fa.get('ts')) if fa.get('ts') else None for fa in facts_of.values()]
    since = min(starts) if starts and None not in starts else None  # an unknown start folds the whole file
    costs = _epic_session_costs(ctx, [f.stem for f in files], since)
    out = []
    for f in files:
        facts = facts_of[f]
        ft = epic_view._its(facts.get('ts')) if facts.get('ts') else None
        if main_cwd and facts.get('cwd') and _norm_cwd(facts['cwd']) != _norm_cwd(main_cwd):
            ft = None
        c = costs.get(f.stem)
        out.append(dict(sid=f.stem, first_ts=ft, last_ts=_mtime(f),
                        cost_usd=c[0] if c else None, cost_usd_incl_aux=c[1] if c else None))
    return out


def _roadmap_epic(ctx, epic_view):
    """No epic exists: list the sessions of the bound task's scope.json roadmap when its chosen mode is `epic` or a stage carries a `path` (plan C-VIEW, R3-MON).
    `_scope_validate(ctx)` puts the resolved `.laiath/scripts` (sparse-checkout fallback) on sys.path first; any
    import or read error (e.g. an older monitored tree with no `roadmap_sessions`) -> the empty section + one warning."""
    td = ctx.task_dir
    sec = epic_view.empty()
    sec['bound_task'] = Path(td).name if td is not None else None
    if td is None or not (Path(td) / 'scope' / 'scope.json').is_file():
        return sec
    try:
        _scope_validate(ctx)
        import capabilities
        import task_types
        scope, err = epic_view._read(Path(td) / 'scope' / 'scope.json')
        if err:
            raise ValueError(f'scope.json unreadable: {err}')
        if not isinstance(scope, dict):
            return sec
        chosen = getattr(task_types, 'chosen_mode', None)  # an older monitored tree has no chosen_mode
        mode = chosen(td) if chosen is not None else task_types.default_mode(scope)
        has_path = any(isinstance(s, dict) and s.get('path') for s in scope.get('roadmap') or [])
        if mode != 'epic' and not has_path:
            return sec
        sessions = capabilities.roadmap_sessions(scope)
    except Exception as ex:
        sec['warnings'].append(f'epic: {type(ex).__name__}: {ex}')
        return sec
    return epic_view.build_roadmap(Path(td), sessions, ctx.now, lambda: _epic_sessions(ctx))


def task_is_light(ctx):
    """RT-H11: the bound task's `meta.task_type` is a light type. Untyped, a heavy type, no task or any read error -> False.
    The import stays in collect.py after `_scope_validate(ctx)` (sparse-checkout guard, test_harness_monitor_delivery)."""
    try:
        if ctx.task_dir is None:
            return False
        _scope_validate(ctx)
        import task_types
        return bool(task_types.is_light(task_types.task_type(ctx.task_dir)))
    except Exception:
        return False


def _plan_epic(ctx, epic_view):
    """external epic (no handoff.json): the sessions of `epic-plan.json`, from the s0 task dir or, for an sK task, from
    `meta.epic_tests.plan_file` (+ `k`, `parent`). Path values may be absolute or repo-relative (repo root =
    `Path(td).parents[2]`). Returns the section, or None (fall through) with a warning when a named path is unusable."""
    td = ctx.task_dir
    if td is None:
        return None
    td = Path(td)
    warns = []

    def _res(v):
        p = Path(v)
        return p if p.is_absolute() else td.parents[2] / v

    def _fall(msg):
        ctx.warnings.append(msg) if isinstance(getattr(ctx, 'warnings', None), list) else None
        return None

    try:
        tj, _ = epic_view._read(td / 'task.json')
        et = tj.get('meta', {}).get('epic_tests') if isinstance(tj, dict) and isinstance(tj.get('meta'), dict) else None
        k_cur, sessions_map = None, {}
        if isinstance(et, dict) and isinstance(et.get('plan_file'), str) and et['plan_file']:
            pf = _res(et['plan_file'])
            if not pf.is_file():
                return _fall(f'epic-plan: plan_file {et["plan_file"]} not found')
            k = et.get('k')
            k_cur = k if isinstance(k, int) and not isinstance(k, bool) else None
            par = et.get('parent')
            if isinstance(par, str) and par:
                pd = _res(par)
                if pd.is_dir():
                    sm, err = epic_view._read(pd / 'epic-sessions.json')
                    if err:
                        warns.append(f'epic-sessions.json unreadable: {err}')
                    elif isinstance(sm, dict):
                        for kk, vv in sm.items():
                            if isinstance(vv, str) and vv:
                                rp = _res(vv)
                                if rp.is_dir():
                                    sessions_map[str(kk)] = str(rp)
                                else:
                                    warns.append(f'epic-sessions.json: {kk} -> {vv} not found')
                else:
                    warns.append(f'epic-plan: parent {par} not found')
        elif (td / 'epic-plan.json').is_file():
            pf = td / 'epic-plan.json'
        else:
            return None
        plan, err = epic_view._read(pf)
        if err or not isinstance(plan, dict):
            return _fall(f'epic-plan: {pf.name} unreadable: {err or "not an object"}')
    except Exception as ex:
        return _fall(f'epic-plan: {type(ex).__name__}: {ex}')
    sec = epic_view.build_plan(td, plan, k_cur, sessions_map, ctx.now, lambda: _epic_sessions(ctx))
    sec['warnings'].extend(warns)
    return sec


def perf_section(ctx):
    import epic_view
    import perf_view
    td = ctx.task_dir
    if td is None:
        return perf_view.empty()
    return _cached(ctx, 'perf', lambda: perf_view.build(epic_view.find_epic(td), Path(td), ctx.now,
                                                       machine=machine_state(ctx)))


def epic_section(ctx):
    import epic_view
    td = ctx.task_dir
    parent = epic_view.find_epic(td) if td is not None else None
    if parent is None:
        sec = _plan_epic(ctx, epic_view)
        if sec is not None:
            return sec
        return _roadmap_epic(ctx, epic_view)
    return epic_view.build(parent, Path(td), lambda: _epic_sessions(ctx), ctx.now)  # epic_view catches a raise: one `epic:` warning, costs None


def llm_section(ctx):
    """LLM backend identity, request throughput / latency and (local only) server load (plan C-LLM)."""
    reqs, source, _unpriced = cost_reqs(ctx)
    all_reqs = reqs
    lid = llm_backend.hybrid_local_id(_run_config(ctx))
    turns = None
    if all_reqs:  # a non-hybrid run keeps the one-argument call (by_backend null)
        turns = dict(llm_backend.turn_stats(all_reqs, local_model=lid) if lid else llm_backend.turn_stats(all_reqs),
                     source=source)
    reqs = reqs if source == 'telemetry' else []
    backend = llm_backend.backend_info(_run_config(ctx), reqs, AUX_SOURCES)
    stats = llm_backend.request_stats(
        reqs, lambda aid: hra_lib._type_of(ctx.run, aid),
        local_model=backend['model'] if backend['kind'] == 'hybrid' else None) if source == 'telemetry' else None
    server = None
    if backend['kind'] in ('local', 'hybrid'):
        if ctx.mode == 'dump':
            server = {'state': 'not-polled', 'reason': 'dump mode'}
        elif not backend['base_url']:
            server = {'state': 'unavailable', 'reason': 'no local_server.base_url in run_config.json'}
        else:
            server = llm_backend.server_load(backend['base_url'], time.time())
    return dict(backend=backend, requests=stats, server=server, cost_estimate=backend['kind'] == 'local', turns=turns)


_PR_GIT_CACHE = {}  # (repo, base, head) -> count dict or None; the collect loop re-runs while HEAD is unchanged
_PR_GIT_MEMO = {}  # (repo, file-read HEAD, task base_commit) -> _pr_git_counts result; no git process while HEAD is unchanged


def _task_base_commit(task_dir):
    """Epic base commit for a local run: the parent task's meta.base_commit, else the task's own; None when absent."""
    def meta_base(d):
        try:
            data = json.loads((Path(d) / 'task.json').read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return None, None
        meta = data.get('meta') if isinstance(data, dict) else None
        bc = meta.get('base_commit') if isinstance(meta, dict) else None
        parent = data.get('parent') if isinstance(data, dict) else None
        return (bc if isinstance(bc, str) and bc else None), (parent if isinstance(parent, str) and parent else None)
    own, parent = meta_base(task_dir)
    if parent and re.fullmatch(r'[A-Za-z0-9._-]+', parent):
        pb, _ = meta_base(Path(task_dir).parent / parent)
        if pb:
            return pb
    return own


def _pr_git_counts(task_dir):
    """(counts, source, base, head) of `git diff --binary <base> HEAD`, or None on any failure. base = `git merge-base
    origin/main HEAD` (then `main`); only when that fails, the epic/task meta.base_commit."""
    import subprocess
    repo = Path(task_dir).resolve().parents[2]  # <repo>/.laiath/tasks/<task>

    def git(*a):
        return subprocess.run(['git', '-C', str(repo), *a], capture_output=True, timeout=20, check=True
                              ).stdout.decode('ascii', 'replace').strip()
    fhead = git_head(repo)  # read from .git files: an idle collect with HEAD unchanged spawns no process (RT-16)
    memo = (str(repo), fhead, _task_base_commit(task_dir))
    if fhead and memo in _PR_GIT_MEMO:
        return _PR_GIT_MEMO[memo]
    out = _pr_git_run(task_dir, repo, git, fhead)
    if fhead:
        _PR_GIT_MEMO[memo] = out
    return out


def _pr_git_run(task_dir, repo, git, fhead):
    import subprocess
    try:
        head = fhead or git('rev-parse', 'HEAD')
        base, label = None, None
        for target in ('origin/main', 'main'):
            try:
                base = git('merge-base', target, 'HEAD') or None
            except subprocess.CalledProcessError:
                base = None
            if base:
                label = f'merge-base({target})'
                break
        if not base:
            base = _task_base_commit(task_dir)
            label = 'base_commit'
        if not base:
            return None
        key = (str(repo), base, head)
        if key not in _PR_GIT_CACHE:
            diff = subprocess.run(['git', '-C', str(repo), 'diff', '--binary', base, head], capture_output=True,
                                  timeout=20, check=True).stdout
            _PR_GIT_CACHE[key] = pr_lines.count(diff, pr_lines.load_rules())
    except (OSError, subprocess.SubprocessError):
        return None
    return _PR_GIT_CACHE[key], f'git:{label}={base[:8]}..{head[:8]}', base, head


def pr_section(ctx):
    """Generated-PR line counts from artifacts/resolve.diff (or <artifacts>/epic/resolve.diff), counted once per file
    version (plan C-PR); else, for a local run on the final render only (ctx.final), `git diff <merge-base origin/main HEAD> HEAD`
    (fallback meta.base_commit); None otherwise."""
    path = ctx.layout.get('resolve_diff')
    art = ctx.layout.get('artifacts')
    if path is None and art:
        for cand in (Path(art) / 'resolve.diff', Path(art) / 'epic' / 'resolve.diff'):
            if cand.is_file():
                path = cand
                break
        else:
            path = Path(art) / 'resolve.diff'
    if path is not None and os.path.lexists(path):
        c = pr_lines.for_path(path)
        if c is None:
            return None
        try:
            size = os.stat(path).st_size
        except OSError:
            return None
        return dict(state='empty' if c['files'] == 0 and c['total'] == 0 and size == 0 else 'ok', source='epic/resolve.diff' if Path(path).parent.name == 'epic' else 'resolve.diff',
                    base=None, head=None, net=c['total'] - c['deleted'], **c)
    td = getattr(ctx, 'task_dir', None)
    if td is None or not getattr(ctx, 'final', False):  # live page: no git diff, no LOC card
        return None
    g = _pr_git_counts(td)
    if g is None:
        return None
    c, source, base, head = g
    return dict(state='ok', source=source, base=base, head=head, net=c['total'] - c['deleted'], **c)


EPIC_BAR_SCHEMA = 'laiath.epic-live-bar/v1'
_HTTP_URL = re.compile(r'^https?://')


def epic_bar_section(ctx):
    """C-BAR reader: <artifacts>/epic/live_bar.json (written by the external run) -> validated model or None."""
    art = (ctx.layout or {}).get('artifacts')
    if not art:
        return None
    path = Path(art) / 'epic' / 'live_bar.json'
    if not os.path.lexists(path):
        return None

    def reject(why):
        ctx.warnings.append('epic_bar: ' + why)
        return None
    try:
        if not path.is_file():
            return reject('not a regular file')
        if path.stat().st_size > 65536:
            return reject('file over 65536 bytes')
        model = json.loads(path.read_bytes().decode('utf-8'))
    except OSError as e:
        return reject('unreadable (%s)' % type(e).__name__)
    except UnicodeDecodeError:
        return reject('not UTF-8')
    except ValueError:
        return reject('bad JSON')
    if not isinstance(model, dict):
        return reject('not a JSON object')
    if model.get('schema') != EPIC_BAR_SCHEMA:
        return reject('wrong schema')
    build = getattr(ctx.args, 'build', None)
    if build and str(model.get('build')) != str(build):
        return reject('other build (%s, expected %s)' % (str(model.get('build'))[:32], build))
    sessions = model.get('sessions')
    if not isinstance(sessions, list):
        return reject('sessions is not a list')

    def url(v):
        return v if isinstance(v, str) and _HTTP_URL.match(v) else None
    out = []
    for e in sessions[:64]:
        if not isinstance(e, dict) or type(e.get('k')) is not int or not isinstance(e.get('state'), str):
            continue
        out.append({'k': e['k'], 'state': e['state'][:32], 'page': url(e.get('page')), 'report': url(e.get('report'))})
    cur = model.get('current')
    return {'schema': EPIC_BAR_SCHEMA, 'issue': str(model.get('issue'))[:32], 'build': str(model.get('build'))[:32],
            'state': str(model.get('state'))[:32], 'flow_url': url(model.get('flow_url')),
            'current': cur if type(cur) is int else None, 'sessions': out}


SECTIONS = [('header', header), ('flow', flow_section), ('stages', stages_section), ('scope', scope_section), ('machine_facts', machine_facts_section), ('precheck', precheck_section), ('precedents', precedents_section), ('feature_graph', feature_graph_section), ('boxes', boxes_section), ('subtasks', subtask_rows),
            ('scope_changes', scope_changes_section), ('validation', validation_rows), ('problems', problems_section), ('skills_used', skills_used_section), ('skills_by_stage', skills_by_stage_section), ('live_evidence', live_evidence_section), ('debug_graph', debug_graph_section),
            ('epic', epic_section), ('perf', perf_section), ('epic_bar', epic_bar_section), ('artifacts', artifacts_section), ('pr', pr_section), ('llm', llm_section)]

DEFAULTS = {
    'header': lambda ctx: default_header(ctx),
    'flow': lambda ctx: dict(version=0, stale=False, drift=[], drift_kind=None, drift_severity=None, drift_nodes=[],
                             nodes=[], edges=[], active_groups=[]),
    'stages': lambda ctx: {},
    'scope': lambda ctx: _sc_empty('error', None),
    'machine_facts': lambda ctx: dict(present=False, path=None, error=None, generated_at=None, target=None, facts=[]),
    'precheck': lambda ctx: dict(present=False, rows=[]),
    'precedents': lambda ctx: _prec_out('error'),
    'feature_graph': lambda ctx: dict(present=False),
    'boxes': lambda ctx: _boxes_empty(),
    'subtasks': lambda ctx: dict(present=False, rows=[]),
    'scope_changes': lambda ctx: dict(present=False, path=None, rows=[], counts=dict(pending=0, confirmed=0, overturned=0)),
    'validation': lambda ctx: dict(committed=dict(present=False, rows=[]), pending=dict(present=False, rows=[], valid=False,
                                                              valid_why='validation section failed'),
                                   running_case=None, running_in=None, sweep_running=False, live_jobs=[],
                                   sweep_panel=None),
    'problems': lambda ctx: [],
    'skills_used': lambda ctx: [],
    'skills_by_stage': lambda ctx: [],
    'live_evidence': lambda ctx: {'uses': [], 'cards': []},
    'debug_graph': lambda ctx: dict(present=False, live=False, path=None, bug=None, nodes=[], graphs=[], selected=None,
                                    hint=None),
    'epic': lambda ctx: __import__('epic_view').empty(),
    'perf': lambda ctx: __import__('perf_view').empty(),
    'epic_bar': lambda ctx: None,
    'artifacts': lambda ctx: dict(present=False, history='off', files=[], commits=[], worktree=None, pin=None, stages=[]),
    'pr': lambda ctx: None,
    'llm': lambda ctx: dict(backend=llm_backend.backend_info(None, []), requests=None, server=None, cost_estimate=False,
                                turns=None),
}


def build_snapshot(ctx):
    t0 = time.time()
    snap = dict(schema=SCHEMA, generated_at=ctx.now, collect_ms=0, mode=ctx.mode, warnings=ctx.warnings)
    for key, fn in SECTIONS:
        try:
            snap[key] = fn(ctx)
        except Exception as e:
            ctx.warnings.append(f'{key}: {type(e).__name__}: {e}')
    for key, fn in DEFAULTS.items():
        if key not in snap:
            snap[key] = fn(ctx)
    try:  # stage badges (D8): artifacts / rework per flow node, 0 when the section is absent
        import artifacts
        art = snap.get('artifacts') or {}
        bd = artifacts.badges(art.get('stages'), art.get('files'), art.get('commits'))
    except Exception as e:
        bd = {}
        ctx.warnings.append(f'artifact badges: {type(e).__name__}: {e}')
    for n in (snap.get('flow') or {}).get('nodes') or []:
        a, r = bd.get(n.get('id'), (0, 0))
        n['artifacts'], n['rework'] = int(a or 0), int(r or 0)
    try:  # skills pill (K9): invoked calls per flow node, the key only when > 0
        sk = {e['node']: int(e['invoked'] or 0) for e in snap.get('skills_by_stage') or [] if e.get('node') is not None}
        for n in (snap.get('flow') or {}).get('nodes') or []:
            if sk.get(n.get('id'), 0) > 0:
                n['skills'] = sk[n['id']]
    except Exception as e:
        ctx.warnings.append(f'skills badges: {type(e).__name__}: {e}')
    try:  # in-debug pin (display only): the problems section is read after validation, so the re-sort lives here
        debug = {}
        for p in snap['problems']:
            if p.get('in_debug'):
                for cid in p['cases'] or p.get('graph_ids') or []:
                    debug[cid] = max(debug.get(cid, 0), p['started_at'] or 0)
        if debug:
            v = snap['validation']
            for k in ('committed', 'pending'):  # the running case leads only the table it records into
                v[k]['rows'] = _newest_first(v[k]['rows'], debug=debug, running={
                    r['id']: r.get('running_box') or 'primary' for r in v[k]['rows'] if r.get('running')})
    except Exception as e:
        ctx.warnings.append(f'table order: {type(e).__name__}: {e}')
    h = snap.get('header')
    if isinstance(h, dict):
        h.update((ctx.cache.get('flow') or {}).get('counters') or {})
        pl = snap.get('problems') or []
        h['problems_fixed'] = sum(1 for p in pl if p['state'] == 'fixed')
        h['problems_open'] = sum(1 for p in pl if p['state'] not in ('fixed', 'info'))  # scope-legacy info row is not open (DA-20)
    snap['collect_ms'] = int((time.time() - t0) * 1000)
    return snap
