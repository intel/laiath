# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Library for analyzing a headless harness run dump (newtestN). Stdlib only, no printing.

Public API is the WP1->WP2 contract (task plan.md section 3a). Tolerant of field drift across dumps:
missing keys give None, never KeyError.
"""
import collections
import copy
import dataclasses
import datetime
import json
import os
import re
import tarfile
from dataclasses import dataclass, field
from pathlib import Path

GATE_RE = re.compile(r'(?<!error)\[([A-Z][A-Z0-9 _-]{3,})\]|([a-z-]+-gate|[a-z-]+-budget|[a-z-]+-guard)')
BUILD_FAIL_RE = re.compile(r'error\[E|could not compile|test result: FAILED|panicked')
TYPES_PROFILED = ('implement', 'plan', 'debug', 'research', 'runner')


def _ts(s):
    return datetime.datetime.fromisoformat(s.replace('Z', '+00:00')).timestamp()


def _jsonl(path):
    with open(path, encoding='utf-8') as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except ValueError:
                continue


def _json(path):
    if path is None or not Path(path).exists():
        return None
    with open(path, encoding='utf-8') as fh:
        return json.load(fh)


def _items(subtasks):
    if not subtasks:
        return {}
    it = subtasks.get('items', subtasks)
    return it if isinstance(it, dict) else {}


# ----------------------------------------------------------------------------- layout

def _find_artifacts(dump):
    for rel in ('.', 'artifacts/artifacts', 'archive/archive/artifacts', 'artifacts'):
        d = dump / rel
        if (d / 'resolve_meta.json').exists():
            return d
    base_depth = len(dump.parts)
    for root, dirs, files in os.walk(dump):
        if len(Path(root).parts) - base_depth >= 3:
            dirs[:] = []
        if 'resolve_meta.json' in files:
            return Path(root)
    return None


def _find_subagents(*roots):
    for root in roots:
        if root is None or not Path(root).exists():
            continue
        for d in sorted(Path(root).rglob('subagents')):
            if d.is_dir() and any(d.glob('agent-*.jsonl')):
                return d
    return None


def _find_events(*roots):
    for root in roots:
        if root is None or not Path(root).exists():
            continue
        for p in sorted(Path(root).rglob('events.ndjson')):
            if p.parent.name == 'telemetry_local':
                return p
    return None


def _safe_extract(tar_path, dest):
    """Extract without overwriting existing files (filter='data', Python >= 3.12).

    The archive is extracted whole into a sibling temp dir (never under dest) and
    each file is then moved into dest only if its target is absent, so a file
    under dest only ever appears complete (a killed run leaves at most a stale
    ``<dest>.partial-*`` sibling, removed on the next call).
    """
    import os
    import shutil
    import tempfile
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    for stale in dest.parent.glob(dest.name + '.partial-*'):
        shutil.rmtree(stale, ignore_errors=True)
    tmp = Path(tempfile.mkdtemp(dir=dest.parent, prefix=dest.name + '.partial-'))
    try:
        with tarfile.open(tar_path) as tf:
            tf.extractall(tmp, filter='data')
        for f in sorted(tmp.rglob('*')):
            if not f.is_file():
                continue
            target = dest / f.relative_to(tmp)
            if target.exists():
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            os.replace(f, target)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def find_layout(dump, work=None, extract=True):
    dump = Path(dump)
    work = Path(work) if work is not None else dump / 'x'
    art = _find_artifacts(dump)
    lay = dict(dump=dump, work=work, artifacts=art, console=None, main_jsonl=None, subagent_dir=None, events=None,
               task_dir=None, subtasks=None, pr_result=None, resolve_diff=None, resolve_meta=None)
    if art is None:
        return lay
    if art.resolve() != dump.resolve():
        txts = sorted(dump.glob('*.txt'), key=lambda p: p.stat().st_size, reverse=True)
        lay['console'] = txts[0] if txts else None
    for key, name in (('main_jsonl', 'resolve_session.jsonl'), ('subtasks', 'subtasks.json'),
                      ('pr_result', 'pr_result.json'), ('resolve_diff', 'resolve.diff'),
                      ('resolve_meta', 'resolve_meta.json')):
        p = art / name
        lay[key] = p if p.exists() else None
    vdir = art / 'validation'
    if vdir.is_dir():
        subs = sorted(p for p in vdir.iterdir() if p.is_dir())
        lay['task_dir'] = subs[0] if subs else None
    lay['subagent_dir'] = _find_subagents(work, dump)
    lay['events'] = _find_events(work, dump)
    if extract:
        if lay['subagent_dir'] is None and (art / 'resolve_session_full.tar.gz').exists():
            _safe_extract(art / 'resolve_session_full.tar.gz', work)
            lay['subagent_dir'] = _find_subagents(work, dump)
        if lay['events'] is None and (art / 'telemetry_local.tar.gz').exists():
            _safe_extract(art / 'telemetry_local.tar.gz', work)
            lay['events'] = _find_events(work, dump)
    return lay


# ----------------------------------------------------------------------------- load

@dataclass
class Agent:
    aid: str
    type: str = '?'
    desc: str = ''
    model: str = None
    tools: collections.Counter = field(default_factory=collections.Counter)
    seq: list = field(default_factory=list)       # (t, name, input_dict, msg_id)
    tu: dict = field(default_factory=dict)        # tool_use_id -> (name, input_dict), call order
    results: dict = field(default_factory=dict)   # tool_use_id -> (is_error, text)
    t0: float = None
    t1: float = None
    comp: int = 0
    peak: int = 0
    subtask: str = None
    usage: dict = field(default_factory=dict)     # mid -> (t, model, inp, out, cr, cc5, cc1h), per-field max
    kind: str = None                              # meta taskKind (e.g. in_process_teammate)
    turn_ended: bool = False                      # last assistant/user record is an end_turn assistant
    segments: list = field(default_factory=list)  # [start, end] active turns; end None while no turn end follows
    not_run: set = field(default_factory=set)     # tool_use_ids of is_error results whose JSONL line flags a denial (toolDenialKind / permissionDecision reject): the call never ran


@dataclass
class Req:
    t: float
    pid: str
    cost: float
    inp: int
    out: int
    cr: int
    cc: int
    model: str
    dur_ms: int
    qs: str
    agent: str = None
    mid: str = None
    ttft_ms: int = 0


@dataclass
class Run:
    agents: dict
    reqs: list
    events: dict
    meta: dict
    t0: float
    t_end: float = None
    task_dir: Path = None
    unattributed: int = 0


def _text_of(content):
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    return json.dumps(content)


def agent_type(meta):
    """Subagent type from its .meta.json: a named spawn (`name`) writes the name into `agentType` and the real type
    into `spawnedAgentType`/`customAgentType`; older metas carry `agentType` only."""
    meta = meta or {}
    return meta.get('spawnedAgentType') or meta.get('customAgentType') or meta.get('agentType') or '?'


_FOLD = {}
FOLD_STATS = {'lines': 0, 'refolds': 0, 'by_key': {}}
_SIG_LEN = 256


def _fold_count(key, what, n=1):
    FOLD_STATS[what] += n
    FOLD_STATS['by_key'].setdefault(key, {'lines': 0, 'refolds': 0})[what] += n


def _fold_stat(p):
    try:
        s = os.stat(p)
    except OSError:
        return None
    return (s.st_size, s.st_mtime_ns)


def _fold_appended(p, f, st):
    """True when the file only grew since entry `f` was taken (the bytes before its offset are unchanged)."""
    if st is None or st[0] < f['offset']:
        return False
    sig = f['sig']
    if not sig:
        return True
    try:
        with open(p, 'rb') as fh:
            fh.seek(f['offset'] - len(sig))
            return fh.read(len(sig)) == sig
    except OSError:
        return False


def _fold_valid(ent, paths, sts):
    files = ent['files']
    for i, p in enumerate(paths):
        f, st = files[i], sts[i]
        if f is None:
            changed = st is not None
        elif st is None:
            return False
        elif (st[0], st[1]) == (f['size'], f['mtime_ns']):
            continue
        elif _fold_appended(p, f, st):
            changed = True
        else:
            return False
        if changed and any(g is not None and g['offset'] > 0 for g in files[i + 1:]):
            return False  # an earlier file grew after a later one was folded: order would change
    return True


_EV_PREFIX = re.compile(rb'^\{"received_at": "[^"]*", "event": "([A-Za-z_]+)"')


def event_skip(wanted):
    """`skip` predicate for fold_lines over the telemetry events file: True for a line whose collector prefix names
    an event outside `wanted`; a line that does not match the prefix is never skipped (it is parsed fully)."""
    want = {w.encode('ascii') for w in wanted}

    def skip(raw):
        m = _EV_PREFIX.match(raw)
        return m is not None and m.group(1) not in want
    return skip


# A telemetry events file is never trimmed (24 GB seen): a fold given `since` starts at the first line received
# EVENTS_SINCE_MARGIN_S before it instead of byte 0. The margin covers exporter batching and clock skew between the
# transcript timestamps and the collector's `received_at`.
EVENTS_SINCE_MARGIN_S = 3600.0
_RECV_AT = re.compile(rb'^\{"received_at": "([^"]+)"')
_SINCE_PROBE_LINES = 64
_SINCE_GRAIN = 1 << 16


def _stamped_line(fh, pos, end):
    """(offset, received_at epoch) of the first complete line that starts after byte `pos` (at 0: the first line)
    and carries a parsable `received_at` prefix, within _SINCE_PROBE_LINES lines; (None, None) otherwise."""
    fh.seek(pos)
    if pos:
        fh.readline()  # the rest of the line `pos` falls in
    for _ in range(_SINCE_PROBE_LINES):
        off = fh.tell()
        if off >= end:
            break
        line = fh.readline(end - off)
        if not line.endswith(b'\n'):
            break
        m = _RECV_AT.match(line)
        if m:
            try:
                return off, _ts(m.group(1).decode('ascii'))
            except ValueError:
                pass
    return None, None


def since_offset(p, since, size):
    """Line-start offset to fold the events file `p` (first `size` bytes, appended in `received_at` order) from so that
    every line received at or after `since - EVENTS_SINCE_MARGIN_S` is read: a binary search on the prefix. 0 when
    the first line is already in the window or carries no prefix (an unknown format is folded whole)."""
    cut = since - EVENTS_SINCE_MARGIN_S
    try:
        with open(p, 'rb') as fh:
            off, t = _stamped_line(fh, 0, size)
            if off is None or t >= cut:
                return 0
            lo, hi = 0, size  # the first stamped line after `lo` is older than `cut`
            while hi - lo > _SINCE_GRAIN:
                mid = (lo + hi) // 2
                off, t = _stamped_line(fh, mid, size)
                if off is None or t >= cut:
                    hi = mid
                else:
                    lo = mid
            start, t = _stamped_line(fh, lo, size)
            off = start
            while off is not None and t < cut:  # at most one grain of lines: start at the first one in the window
                off, t = _stamped_line(fh, off + 1, size)  # +1: skip the line at `off`, so the walk advances
            return off if off is not None else (start or 0)
    except OSError:
        return 0


def fold_lines(paths, key, init, step, needles=None, skip=None, since=None):
    """Incremental fold of JSONL files (plan C-FOLD). Parses only the complete lines appended since the last call
    with the same (key, paths); a file that is not a pure append triggers a fold from byte 0. Reads line by line up
    to the size seen at the stat check. `skip(raw)` True drops a line before the JSON parse. `since` (epoch s, only
    for telemetry events files) starts a cold fold at `since_offset`; a later call with an earlier (or no) `since`
    than the entry was folded for refolds. Single thread only: the returned state is mutated in place by later calls."""
    paths = [Path(p) for p in paths]
    ck = (key, tuple(str(p) for p in paths))
    sts = [_fold_stat(p) for p in paths]
    ent = _FOLD.get(ck)
    if ent is not None and (not _fold_valid(ent, paths, sts)
                            or (ent.get('since') is not None and (since is None or since < ent['since']))):
        ent = None
        _fold_count(key, 'refolds')
    if ent is None:
        ent = _FOLD[ck] = {'state': init(), 'files': [None] * len(paths), 'since': since}
    state, files = ent['state'], ent['files']
    try:
        for i, p in enumerate(paths):
            st = sts[i]
            if st is None:
                continue
            f = files[i] or {'offset': since_offset(p, ent['since'], st[0]) if ent['since'] is not None else 0,
                             'size': -1, 'mtime_ns': -1, 'sig': b''}
            if (st[0], st[1]) == (f['size'], f['mtime_ns']):
                continue
            off, sig, cap = f['offset'], f['sig'], st[0]
            with open(p, 'rb') as fh:
                fh.seek(off)
                while off < cap:
                    line = fh.readline(cap - off)
                    if not line.endswith(b'\n'):
                        break  # partial last line (or end of the checked size): deferred to a later call
                    off += len(line)
                    sig = (sig + line[-_SIG_LEN:])[-_SIG_LEN:]
                    raw = line.strip()
                    if not raw or (skip is not None and skip(raw)) or \
                            (needles and not any(n in raw for n in needles)):
                        continue
                    try:
                        rec = json.loads(raw.decode('utf-8'))
                    except ValueError:
                        continue
                    _fold_count(key, 'lines')
                    step(state, rec, i)
            files[i] = {'offset': off, 'size': st[0], 'mtime_ns': st[1], 'sig': sig}
    except BaseException:
        _FOLD.pop(ck, None)
        raise
    return state


def fold_export(prefixes):
    """JSON-safe copy of the fold entries whose key starts with one of `prefixes` (their state must be plain JSON),
    for a caller that keeps folds across processes (`fold_import`)."""
    out = []
    for (key, paths), ent in list(_FOLD.items()):
        if not key.startswith(tuple(prefixes)) or any(f is None for f in ent['files']):
            continue
        out.append({'key': key, 'paths': list(paths), 'since': ent['since'], 'state': ent['state'],
                    'files': [dict(f, sig=f['sig'].hex()) for f in ent['files']]})
    return json.loads(json.dumps(out))


def fold_import(entries):
    """Seed folds saved by `fold_export` that this process does not hold yet. An entry is seeded only with the full
    shape fold_lines reads before its own try (int offset/size/mtime_ns per file, hex sig, since None or a number,
    dict state); any other entry is skipped and its key folds cold. fold_lines still checks each seeded one
    (size, mtime, the bytes before its offset) and refolds from scratch when the file is not a pure append."""
    def _num(v):
        return isinstance(v, int) and not isinstance(v, bool)

    for e in entries if isinstance(entries, list) else []:
        try:
            ck = (e['key'], tuple(e['paths']))
            if ck in _FOLD:
                continue
            files = [dict(f, sig=bytes.fromhex(f['sig'])) for f in e['files']]
            if len(files) != len(ck[1]) or not all(
                    _num(f.get('offset')) and _num(f.get('size')) and _num(f.get('mtime_ns')) for f in files):
                continue
            since = e.get('since')
            if since is not None and (isinstance(since, bool) or not isinstance(since, (int, float))):
                continue
            if not isinstance(e['state'], dict):
                continue
            _FOLD[ck] = {'state': e['state'], 'files': files, 'since': since}
        except (KeyError, TypeError, ValueError, AttributeError):
            continue


class _AgentFold:
    def __init__(self, aid, meta):
        self.ag = Agent(aid=aid, type='main' if aid == 'MAIN' else agent_type(meta),
                        desc=meta.get('description') or '', kind=meta.get('taskKind'))
        self.msgs = {}
        self.t0 = None
        self.t1 = None
        self.first_user = True
        self.seg_open = False
        self.seen = {}


def _agent_step(fs, d, i):
    u = d.get('uuid')
    if u:
        if fs.seen.setdefault(u, i) != i:
            return  # copied from an earlier chain file (compact / resume re-copies)
    ag, msgs = fs.ag, fs.msgs
    ts = _ts(d['timestamp']) if d.get('timestamp') else None
    if ts is not None:
        fs.t0 = ts if fs.t0 is None else min(fs.t0, ts)
        fs.t1 = ts if fs.t1 is None else max(fs.t1, ts)
        if not fs.seg_open:
            ag.segments.append([ts, None])
            fs.seg_open = True
    if d.get('isCompactSummary'):
        ag.comp += 1
    typ = d.get('type')
    m = d.get('message') or {}
    if typ == 'assistant':
        blocks = m.get('content') or []
        ag.turn_ended = (m.get('stop_reason') == 'end_turn' and
                         not any(isinstance(b, dict) and b.get('type') == 'tool_use' for b in blocks))
        if ag.turn_ended and fs.seg_open and ts is not None:
            ag.segments[-1][1] = ts
            fs.seg_open = False
        mid = m.get('id')
        u = m.get('usage') or {}
        if mid and mid not in msgs:
            msgs[mid] = m.get('model')
            c = (u.get('input_tokens') or 0) + (u.get('cache_read_input_tokens') or 0) + \
                (u.get('cache_creation_input_tokens') or 0)
            ag.peak = max(ag.peak, c)
        if mid:
            cc = u.get('cache_creation')
            if isinstance(cc, dict):
                cc5 = cc.get('ephemeral_5m_input_tokens') or 0
                cc1h = cc.get('ephemeral_1h_input_tokens') or 0
            else:
                cc5, cc1h = u.get('cache_creation_input_tokens') or 0, 0
            row = (ts, m.get('model'),
                   u.get('input_tokens') or 0, u.get('output_tokens') or 0,
                   u.get('cache_read_input_tokens') or 0, cc5, cc1h)
            old = ag.usage.get(mid)
            if old is None:
                ag.usage[mid] = row
            else:
                tsx = [x for x in (old[0], row[0]) if x is not None]
                ag.usage[mid] = ((min(tsx) if tsx else None, old[1] or row[1]) +
                                 tuple(max(a, b) for a, b in zip(old[2:], row[2:])))
        for b in m.get('content') or []:
            if isinstance(b, dict) and b.get('type') == 'tool_use':
                ag.tools[b['name']] += 1
                inp = b.get('input') or {}
                ag.tu[b.get('id')] = (b['name'], inp)
                ag.seq.append((ts, b['name'], inp, mid))
    elif typ == 'user':
        ag.turn_ended = False
        if d.get('toolEndsTurn') is True and fs.seg_open and ts is not None:
            ag.segments[-1][1] = ts
            fs.seg_open = False
        c = m.get('content')
        if fs.first_user:
            fs.first_user = False
            mm = re.search(r'SUBTASK: (t\d+)', _text_of(c))
            ag.subtask = mm.group(1) if mm else None
        if isinstance(c, list):
            for b in c:
                if isinstance(b, dict) and b.get('type') == 'tool_result':
                    txt = _text_of(b.get('content'))
                    err = bool(b.get('is_error'))
                    # Grep/Glob success keeps the head: skills_used reads the result paths (plan K6)
                    head = not err and ag.tu.get(b.get('tool_use_id'), ('',))[0] in ('Grep', 'Glob')
                    ag.results[b.get('tool_use_id')] = (err, txt[:4000] if err else txt[:20000] if head else txt[-800:])
                    pdn = d.get('permissionDecision')
                    if err and (d.get('toolDenialKind') or (isinstance(pdn, dict) and pdn.get('decision') == 'reject')):
                        ag.not_run.add(b.get('tool_use_id'))


def _load_agent(aid, path, meta):
    """Agent for one transcript (`path`; for MAIN over a session chain, a list of them, oldest first), folded
    incrementally; the returned copy shares the fold-owned containers, so callers must not mutate them."""
    paths = list(path) if isinstance(path, (list, tuple)) else [path]
    fs = fold_lines(paths, 'agent', lambda: _AgentFold(aid, meta), _agent_step)
    ag = fs.ag
    ag.type = 'main' if aid == 'MAIN' else agent_type(meta)
    ag.desc = meta.get('description') or ''
    ag.kind = meta.get('taskKind')
    ag.model = collections.Counter(v for v in fs.msgs.values() if v).most_common(1)[0][0] if fs.msgs else None
    ag.t0, ag.t1 = fs.t0, fs.t1
    ag._msg_ids = list(fs.msgs)
    return copy.copy(ag)


def _events_init():
    return {'reqs': [], 'resp': collections.defaultdict(list), 'tool': []}


def _events_step(st, d, _i):
    e = d.get('event')
    a = d.get('attributes') or {}
    if e in ('api_request', 'api_response_body') and not a.get('event.timestamp'):
        return
    if e == 'api_request':
        st['reqs'].append(Req(t=_ts(a['event.timestamp']), pid=a.get('prompt.id'),
                              cost=float(a.get('cost_usd') or 0), inp=int(a.get('input_tokens') or 0),
                              out=int(a.get('output_tokens') or 0), cr=int(a.get('cache_read_tokens') or 0),
                              cc=int(a.get('cache_creation_tokens') or 0), model=a.get('model'),
                              dur_ms=int(a.get('duration_ms') or 0), qs=a.get('query_source'),
                              ttft_ms=int(a.get('ttft_ms') or 0)))
    elif e == 'api_response_body':
        st['resp'][a.get('prompt.id')].append((_ts(a['event.timestamp']), a.get('message.id')))
    elif e in ('tool_decision', 'tool_result', 'subagent_completed'):
        st['tool'].append((e, dict(a)))


_EVENTS_SKIP = event_skip(('api_request', 'api_response_body', 'tool_decision', 'tool_result', 'subagent_completed'))


def load_run(layout):
    files = {}
    if layout.get('main_chain'):
        files['MAIN'] = [Path(p) for p in layout['main_chain']]
    elif layout.get('main_jsonl'):
        files['MAIN'] = Path(layout['main_jsonl'])
    sdirs = layout.get('subagent_dirs') or ([layout['subagent_dir']] if layout.get('subagent_dir') else [])
    for sdir in sdirs:  # oldest first: an id seen twice keeps the newest dir's file
        for f in sorted(Path(sdir).glob('agent-*.jsonl')):
            files[f.stem[len('agent-'):]] = f
    agents = {}
    msg2agent = {}
    tu2agent = {}
    for aid, f in files.items():
        meta = _json(f.with_suffix('.meta.json')) if aid != 'MAIN' else None
        ag = _load_agent(aid, f, meta or {})
        agents[aid] = ag
        for mid in ag._msg_ids:
            msg2agent[mid] = aid
        for tid in ag.tu:
            tu2agent[tid] = aid
    reqs = []
    resp = {}
    events = collections.defaultdict(list)
    if layout.get('events'):
        t0s = [a.t0 for a in agents.values() if a.t0 is not None] if layout.get('events_window') else []
        st = fold_lines([layout['events']], 'events', _events_init, _events_step, skip=_EVENTS_SKIP,
                        since=min(t0s) if t0s else None)
        reqs = [dataclasses.replace(r) for r in st['reqs']]
        resp = st['resp']
        for e, a in st['tool']:
            a2 = dict(a)
            a2['agent'] = tu2agent.get(a.get('tool_use_id'))
            events[e].append(a2)
    unm = 0
    for r in reqs:
        best = None
        for t, mid in resp.get(r.pid, []):
            if abs(t - r.t) < 0.05 and (best is None or abs(t - r.t) < abs(best[0] - r.t)):
                best = (t, mid)
        if best:
            r.mid = best[1]
            r.agent = msg2agent.get(r.mid)
        if r.agent is None:
            unm += 1
    meta = _json(layout.get('resolve_meta')) or {}
    main = agents.get('MAIN')
    t0 = main.t0 if main and main.t0 is not None else (min((r.t for r in reqs), default=0.0))
    ends = [a.t1 for a in agents.values() if a.t1 is not None] + [r.t for r in reqs]
    return Run(agents=agents, reqs=reqs, events=dict(events), meta=meta, t0=t0, t_end=max(ends, default=t0),
               task_dir=layout.get('task_dir'), unattributed=unm)


# ----------------------------------------------------------------------------- cost

def _type_of(run, aid):
    if aid is None or aid not in run.agents:
        return 'compaction/other'
    return run.agents[aid].type


def cost_by(run, key):
    usd = collections.Counter()
    n = collections.Counter()
    for r in run.reqs:
        if key == 'type':
            k = _type_of(run, r.agent)
        elif key == 'model':
            k = r.model or '?'
        elif key == 'agent':
            k = r.agent or 'compaction/other'
        else:
            raise ValueError(key)
        usd[k] += r.cost
        n[k] += 1
    return sorted(((k, v, n[k]) for k, v in usd.items()), key=lambda x: -x[1])


def phases(run, spec=None):
    end = (run.t_end - run.t0) / 60
    if spec:
        bounds = []
        for part in spec.split(','):
            name, rng = part.split(':')
            a, b = rng.split('-')
            bounds.append((name.strip(), float(a), float(b)))
    else:
        mins = lambda a, attr: (getattr(a, attr) - run.t0) / 60
        by_type = lambda t: sorted((a for a in run.agents.values() if a.type == t and a.t0 is not None),
                                   key=lambda a: a.t0)
        scopes, plans, impls, dbgs = by_type('scope'), by_type('plan'), by_type('implement'), by_type('debug')
        s1 = max((mins(a, 't1') for a in scopes if a.t1 is not None), default=0.0)
        b1 = max(s1, mins(plans[0], 't1')) if plans else s1
        b2 = max(b1, mins(impls[0], 't0')) if impls else b1
        if dbgs:
            b3 = max(b2, mins(dbgs[0], 't0'))
        elif impls:
            b3 = max(b2, max(mins(a, 't1') for a in impls))
        else:
            b3 = b2
        end = max(end, b3)
        bounds = [('design', s1, b1), ('level-2', b1, b2), ('implement', b2, b3), ('validate', b3, end)]
        if scopes:
            bounds.insert(0, ('scope', 0.0, s1))
    out = []
    for name, s, e in bounds:
        split = collections.Counter()
        for r in run.reqs:
            m = (r.t - run.t0) / 60
            if s <= m < e or (e == end and m == e and not spec):
                split[_type_of(run, r.agent)] += r.cost
        out.append(dict(name=name, start=s, end=e, usd=sum(split.values()), split=dict(split)))
    return out


def billable_tokens(agent):
    """Billable tokens of one agent from its transcript usage: sum over messages of input + output + cache_create
    (5m + 1h); cache_read excluded (same formula as harness-monitor collect.py)."""
    return sum(u[2] + u[3] + u[5] + u[6] for u in agent.usage.values())


def token_efficiency(run):
    """C-MET2: 1 - billable(rework) / billable(all), from transcript run.agents[*].usage (every agent incl. MAIN,
    each once); billable = inp + out + cc5 + cc1h (cache_read excluded). Rework = debug agents plus plan/scope
    agents whose t0 is after the first implement t0, the whole agent billed. Telemetry requests are not used.
    None when no agent has usage."""
    ts = [a.t0 for a in run.agents.values() if a.type == 'implement' and a.t0 is not None]
    impl_t = min(ts) if ts else None
    tot = rework = 0
    for a in run.agents.values():
        b = billable_tokens(a)
        tot += b
        if a.type == 'debug' or (a.type in ('plan', 'scope') and impl_t is not None and a.t0 is not None
                                 and a.t0 > impl_t):
            rework += b
    return round(1 - rework / tot, 4) if tot else None


def scope_stats(run, task_dir=None):
    """Scope-stage cost/tokens/wall and counters: cost = scope-agent telemetry requests (None without telemetry);
    tokens = scope agents' billable transcript tokens; wall = union of scope spawn intervals (min);
    revisions = scope.json revision - 1; replan_count = plan spawns that start after the first implement spawn."""
    cost = round(sum(r.cost for r in run.reqs if _type_of(run, r.agent) == 'scope'), 2) if run.reqs else None
    tokens = sum(billable_tokens(a) for a in run.agents.values() if a.type == 'scope')
    iv = sorted((a.t0, a.t1) for a in run.agents.values() if a.type == 'scope' and a.t0 is not None and a.t1 is not None)
    wall, cur = 0.0, None
    for a, b in iv:
        if cur and a <= cur[1]:
            cur[1] = max(cur[1], b)
        else:
            if cur:
                wall += cur[1] - cur[0]
            cur = [a, b]
    if cur:
        wall += cur[1] - cur[0]
    sj = _json(Path(task_dir) / 'scope' / 'scope.json') if task_dir else None
    rev = sj.get('revision') if isinstance(sj, dict) else None
    ts = [a.t0 for a in run.agents.values() if a.type == 'implement' and a.t0 is not None]
    replans = sum(1 for a in run.agents.values()
                  if a.type == 'plan' and a.t0 is not None and ts and a.t0 > min(ts))
    return dict(cost=cost, tokens=tokens, wall_min=round(wall / 60, 1) if iv else None,
                revisions=max(0, rev - 1) if isinstance(rev, int) else None, replan_count=replans)


def _agent_cost(run):
    c = collections.Counter()
    for r in run.reqs:
        if r.agent:
            c[r.agent] += r.cost
    return c


def ledger_groups(run, subtasks):
    items = _items(subtasks)
    cost = _agent_cost(run)
    subs = [a for a in run.agents.values() if a.aid != 'MAIN']
    plans = sorted((a for a in subs if a.type == 'plan'), key=lambda a: a.t0 or 0)
    dbgs = sorted((a for a in subs if a.type == 'debug'), key=lambda a: a.t0 or 0)
    first_plan = plans[0] if plans else None
    first_dbg_t0 = dbgs[0].t0 if dbgs else None

    def grp(a):
        d = a.desc
        if a.type == 'research' or (a.type in ('plan', 'research') and re.search(r'(?i)level-?2|L2 ', d)):
            return 'level-2'
        if a is first_plan:
            return 'design L1'
        if (a.type == 'plan' and re.search(r'(?i)audit', d)) or (a.type == 'implement' and re.search(r'\bFIX\d', d)):
            return 'plan audit + fixes'
        if a.type == 'implement':
            m = re.search(r'WP[-\w]*?\d+|WP-V', d)
            w = re.sub(r'[abc]$', '', m.group(0)) if m else d
            return 'implement ' + w
        if a.type == 'debug' or (a.type == 'runner' and first_dbg_t0 is not None and (a.t0 or 0) >= first_dbg_t0):
            return 'debug loop'
        if a.type == 'runner':
            return 'runner (pre-debug)'
        return a.type

    g = {}
    for a in subs:
        x = g.setdefault(grp(a), dict(item=grp(a), usd=0.0, agent_min=0.0, calls=0, t0=None, t1=None, tids=[],
                                      est=None, act=None, titles=[]))
        x['usd'] += cost[a.aid]
        if a.t0 is not None:
            x['agent_min'] += (a.t1 - a.t0) / 60
            x['t0'] = a.t0 if x['t0'] is None else min(x['t0'], a.t0)
            x['t1'] = a.t1 if x['t1'] is None else max(x['t1'], a.t1)
        x['calls'] += sum(a.tools.values())
        it = items.get(a.subtask)
        if it:
            x['tids'].append(a.subtask)
            x['titles'].append(it.get('title'))
            for k, f in (('est', 'est_calls'), ('act', 'actual_calls')):
                if it.get(f) is not None:
                    x[k] = (x[k] or 0) + it[f]
    out = []
    for x in g.values():
        x['span_min'] = (x['t1'] - x['t0']) / 60 if x['t0'] is not None else 0.0
        x['start_min'] = (x['t0'] - run.t0) / 60 if x['t0'] is not None else None
        del x['t0'], x['t1']
        out.append(x)
    return sorted(out, key=lambda x: -x['usd'])


def main_idle(run, ttl_s=300, min_cc=20000):
    mr = sorted((r for r in run.reqs if r.agent == 'MAIN'), key=lambda r: r.t)
    lst = []
    for a, b in zip(mr, mr[1:]):
        gap = b.t - a.t - a.dur_ms / 1000
        if gap > ttl_s and b.cc > min_cc:
            lst.append(((b.t - run.t0) / 60, gap, b.cc, b.cost))
    return dict(events=len(lst), usd=sum(x[3] for x in lst), cc_tokens=sum(x[2] for x in lst), list=lst)


# ----------------------------------------------------------------------------- agents

def _bash_cat(c):
    c0 = c.strip()
    if re.search(r'cargo\s+(\+\S+\s+)?test', c0):
        return 'test'
    if re.search(r'cargo\s+(build|check|clippy)', c0):
        return 'build'
    if re.search(r'validation_status|pytest', c0):
        return 'val'
    if re.match(r'(cd \S+ && )?git ', c0):
        return 'git'
    if re.search(r'^(cd \S+ &&\s*)?(grep|rg|find|ls|cat|head|tail|sed -n|wc|awk)\b', c0):
        return 'explore'
    return 'other'


def agent_profiles(run, subtasks):
    items = _items(subtasks)
    out = []
    for a in sorted((a for a in run.agents.values() if a.aid != 'MAIN'), key=lambda a: a.t0 or 0):
        calls = list(a.tu.items())
        first_edit = next((i for i, (_, (n, _i)) in enumerate(calls, 1) if n in ('Edit', 'Write')), None)
        reads = [inp.get('file_path') for _, (n, inp) in calls if n == 'Read']
        rc = collections.Counter(reads)
        cats = collections.Counter({k: 0 for k in ('explore', 'test', 'build', 'val', 'git', 'other')})
        build_fails = 0
        for tid, (n, inp) in calls:
            if n != 'Bash':
                continue
            cat = _bash_cat(inp.get('command') or '')
            cats[cat] += 1
            res = a.results.get(tid)
            if cat in ('test', 'build') and res and BUILD_FAIL_RE.search(res[1]):
                build_fails += 1
        it = items.get(a.subtask) or {}
        out.append(dict(aid=a.aid, type=a.type, desc=a.desc, calls=len(calls), first_edit_idx=first_edit,
                        reads=len(reads), dup_reads=len(reads) - len(rc),
                        top_reread=[(f, n) for f, n in rc.most_common(3) if n > 1],
                        bash_cats=dict(cats), build_fails=build_fails,
                        errors=sum(1 for e, _ in a.results.values() if e),
                        est=it.get('est_calls'), act=it.get('actual_calls'),
                        peakK=a.peak / 1e3, comp=a.comp, subtask=a.subtask))
    return out


# ----------------------------------------------------------------------------- validation

def validation_summary(task_dir, t0):
    out = dict(outcomes={}, per_commit={}, non_pass=[], forced=[], at_base=0, gpu_s=0.0, local_s=0.0,
               first_record_min=None, first_status_case_min=None, records=0, status=None)
    if task_dir is None:
        return out
    task_dir = Path(task_dir)
    runs_p = task_dir / 'validation-runs.jsonl'
    rows = list(_jsonl(runs_p)) if runs_p.exists() else []
    minute = lambda r: (_ts(r['timestamp']) - t0) / 60 if r.get('timestamp') and t0 is not None else None
    oc = collections.Counter()
    pc = collections.defaultdict(collections.Counter)
    mins = []
    head_mins = []
    for r in rows:
        oc[r.get('outcome')] += 1
        pc[(r.get('commit') or '')[:8]][r.get('outcome')] += 1
        m = minute(r)
        if m is not None:
            mins.append(m)
            if not r.get('at_base'):
                head_mins.append(m)
        dur = r.get('duration_s') or 0
        if r.get('machine') != 'local':
            out['gpu_s'] += dur
        else:
            out['local_s'] += dur
        if r.get('at_base'):
            out['at_base'] += 1
        row = dict(min=m, case=r.get('case'), outcome=r.get('outcome'), commit=(r.get('commit') or '')[:8],
                   tier=r.get('tier'), machine=r.get('machine'), duration_s=dur,
                   inconclusive_reason=r.get('inconclusive_reason'), forced=bool(r.get('forced')),
                   at_base=bool(r.get('at_base')), has_tree=('tree' in r), evidence=r.get('evidence'))
        if r.get('outcome') != 'PASS':
            out['non_pass'].append(row)
        if r.get('forced'):
            out['forced'].append(row)
    out.update(records=len(rows), outcomes=dict(oc), per_commit={k: dict(v) for k, v in pc.items()},
               first_record_min=min(mins) if mins else None,
               first_status_case_min=min(head_mins) if head_mins else None)
    st = _json(task_dir / 'validation-status.json')
    if st:
        out['status'] = dict(summary=st.get('summary'), head_commit=st.get('head_commit'),
                             lint_warnings=st.get('lint_warnings'), lint_errors=st.get('lint_errors'))
    return out


# ----------------------------------------------------------------------------- debug / deny

def debug_rounds(run):
    cost = _agent_cost(run)
    subs = [a for a in run.agents.values() if a.aid != 'MAIN' and a.t0 is not None]
    runners = sorted((a for a in subs if a.type == 'runner'), key=lambda a: a.t0)
    rows = []
    for d in sorted((a for a in subs if a.type == 'debug'), key=lambda a: a.t0):
        nxt = next((r for r in runners if r.t0 > d.t0), None)
        rows.append(dict(kind='debug', aid=d.aid, tid=d.subtask, desc=d.desc, usd=cost[d.aid],
                         min=(d.t1 - d.t0) / 60, calls=sum(d.tools.values()),
                         next_runner=(dict(aid=nxt.aid, usd=cost[nxt.aid], min=(nxt.t1 - nxt.t0) / 60)
                                      if nxt else None),
                         **{'class': ''}))
    gfiles = sorted(Path(run.task_dir).glob('debug-graph*.json'), key=lambda f: (f.stat().st_mtime, f.name)) if run.task_dir else []
    for gf in gfiles:
        for e in (_json(gf) or {}).get('experiments') or []:
            rows.append(dict(kind='experiment', id=e.get('id'), command=e.get('command'), status=e.get('status'),
                             raw_data_path=e.get('raw_data_path'), graph=gf.name))
    return rows


def deny_summary(run):
    by = collections.Counter()
    rows = []
    for a in run.agents.values():
        for tid, (err, txt) in a.results.items():
            if not err:
                continue
            name = a.tu.get(tid, ('?', {}))[0]
            m = GATE_RE.search(txt)
            gate = (m.group(1) or m.group(2)) if m else ('exit' if 'Exit code' in txt else 'other')
            by[(a.type, gate)] += 1
            rows.append(dict(aid=a.aid, type=a.type, tool=name, gate=gate, text=re.sub(r'\s+', ' ', txt)[:260]))
    rej = []
    for x in run.events.get('tool_decision', []):
        if x.get('decision') != 'accept':
            ag = run.agents.get(x.get('agent'))
            rej.append(dict(tool=x.get('tool_name'), source=x.get('source'), agent=x.get('agent'),
                            type=ag.type if ag else '?', params=str(x.get('tool_parameters') or '')[:160]))
    return dict(by=[dict(type=t, gate=g, n=n) for (t, g), n in by.most_common()], rows=rows,
                n_gate=sum(n for (t, g), n in by.items() if g not in ('exit', 'other')),
                n_total=sum(by.values()), tool_decision_rejects=rej)


# ----------------------------------------------------------------------------- metrics

def run_metrics(layout, run):
    meta = run.meta
    M = {}
    M['rc'] = meta.get('returncode')
    cl = meta.get('cost_limit_usd')
    M['cap'] = f"{meta.get('cost_limit_exceeded')} (${cl:.0f})" if cl is not None else str(meta.get('cost_limit_exceeded'))
    M['base_sha'] = (meta.get('base_sha') or '')[:9]
    M['source'] = f"{meta.get('source')}#{meta.get('source_ref')}"
    td = layout.get('task_dir')
    vs = _json(Path(td) / 'validation-status.json') if td else None
    cases = []
    if vs:
        for g in (vs.get('taxonomy') or {}).values():
            for lst in g.values():
                cases.extend(lst)
    pas = [c for c in cases if c.get('state') == 'fresh' and c.get('last_outcome') == 'PASS']
    sm = [c for c in cases if c.get('tier') in ('tier0', 'smoke') or c.get('smoke')]
    gpu = lambda c: c.get('machine_required') != 'local'
    M['gate_ready'] = ((vs or {}).get('summary') or {}).get('gate_ready')
    M['cases'] = len(cases)
    M['tier0_pass'] = f"{sum(c in pas for c in sm)}/{len(sm)}"
    M['all_pass'] = f"{len(pas)}/{len(cases)}"
    M['gpu_pass'] = f"{sum(gpu(c) for c in pas)}/{sum(gpu(c) for c in cases)}"
    subs = {a: g for a, g in run.agents.items() if a != 'MAIN'}
    M['check_ran'] = sum(g.type == 'check' for g in subs.values())
    tot = sum(r.cost for r in run.reqs)
    M['cost_meta'] = meta.get('resolve_cost_usd')
    M['cost'] = round(tot, 2)
    M['cost_telemetry'] = round(tot, 2)
    M['unattributed'] = run.unattributed
    rs = meta.get('resolve_seconds')
    M['wall_min'] = round(rs / 60) if rs is not None else None
    cost = collections.Counter()
    for r in run.reqs:
        cost[_type_of(run, r.agent)] += r.cost
    for k in ('main', 'scope', 'plan', 'implement', 'debug', 'runner', 'check', 'research', 'red-team', 'compaction/other'):
        M['$' + k] = round(cost.get(k, 0), 2)
    M['n_agents'] = len(subs)
    M['agents_by_type'] = dict(collections.Counter(g.type for g in subs.values()))
    items = _items(_json(layout.get('subtasks')))
    imp = [i for i in items.values() if i.get('owner') == 'implement' and i.get('est_calls') and i.get('actual_calls')]
    e = sum(i['est_calls'] for i in imp)
    a_ = sum(i['actual_calls'] for i in imp)
    M['impl_est_vs_act'] = (f"{e}/{a_} ({a_ / e:.2f}x, {sum(i['actual_calls'] > 2 * i['est_calls'] for i in imp)}"
                            f"/{len(imp)} >2x)") if e else 'n/a (no est in ledger)'
    ncalls = {k: sum(g.tools.values()) for k, g in run.agents.items()}
    ia = [k for k, g in subs.items() if g.type == 'implement']
    M['impl_calls_transcript'] = sum(ncalls[k] for k in ia)
    M['impl_agents'] = len(ia)
    M['impl_over60'] = sum(ncalls[k] > 60 for k in ia)
    M['compactions'] = sum(g.comp for g in run.agents.values())
    M['compact_by'] = dict(collections.Counter(g.type for g in run.agents.values() for _ in range(g.comp)))
    if subs:
        mx = max(subs, key=lambda k: ncalls[k])
        M['max_calls'] = f"{subs[mx].type} {ncalls[mx]} ({subs[mx].desc[:40]})"
    else:
        M['max_calls'] = None
    main = run.agents.get('MAIN')
    M['main_calls'] = ncalls.get('MAIN')
    M['main_peak_ctxK'] = round(main.peak / 1e3) if main else None
    pl = sorted((g for g in subs.values() if g.type == 'plan'), key=lambda g: g.t0 or 0)
    if pl:
        p = pl[0]
        n = next((i for i, s in enumerate(p.seq)
                  if s[1] in ('Write', 'Edit') or (s[1] == 'Bash' and re.search(
                      r'cat\s*>|>\s*\S*plan\.md|tee ', json.dumps(s[2])))), len(p.seq))
        pc = sum(r.cost for r in run.reqs if r.agent == p.aid)
        M['plan_L1'] = (f"{n} calls before 1st write / {ncalls[p.aid]} total, ${pc:.2f}, "
                        f"{(p.t1 - p.t0) / 60:.0f} min, peak {p.peak / 1e3:.0f}K")
    else:
        M['plan_L1'] = None
    M['plan_spawns'] = len(pl)
    M['plan_l1_calls'] = n if pl else None
    ss = scope_stats(run, td)
    M['scope_cost_usd'] = ss['cost']
    M['scope_billable_tokens'] = ss['tokens']
    M['scope_wall_min'] = ss['wall_min']
    M['token_efficiency'] = token_efficiency(run)
    M['scope_revisions'] = ss['revisions']
    M['replan_count'] = ss['replan_count']
    vsum = validation_summary(td, run.t0)
    M['first_val_run_min'] = round(vsum['first_record_min']) if vsum['first_record_min'] is not None else None
    M['val_records'] = vsum['records']
    oc = vsum['outcomes']
    M['FAIL/INC'] = f"{oc.get('FAIL', 0)}/{oc.get('INCONCLUSIVE', 0)}"
    runs_p = Path(td) / 'validation-runs.jsonl' if td else None
    M['infra_classified'] = sum(1 for r in (_jsonl(runs_p) if runs_p and runs_p.exists() else [])
                                if 'machine' in str(r.get('inconclusive_reason', '')))
    rej = [x for x in run.events.get('tool_decision', []) if x.get('decision') != 'accept']
    M['denies'] = len(rej)
    M['denies_by'] = dict(collections.Counter(
        f"{run.agents[x['agent']].type if x.get('agent') in run.agents else '?'}:{x.get('tool_name')}" for x in rej))
    idle = main_idle(run)
    M['main_idle_rewrites'] = f"{idle['events']} events ${idle['usd']:.2f}"
    M['$per_pass_case'] = round(tot / max(1, len(pas)), 2)
    M['research_agents'] = M['agents_by_type'].get('research', 0)
    return M
