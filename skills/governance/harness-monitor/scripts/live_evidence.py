# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""live_evidence.py (plan Part L K9, §21-§23): Live debug usage of the monitor page.

`capture_rows` = automatic captures / STUCK verdicts of validation_status (run records + `runs/*.log` lines),
`call_rows` = agent Bash calls that execute a live-capture tool (`_tool_call`), `use_rows` = one row per use of a
live-debug means (cap-timeout capture, moment dump, agent capture / probe, experiment capture, missed),
`means_cards` = the six per-means cards computed from that same list, `section` = `{uses, cards}`.
Pure read, never raises out of `section`."""
import functools
import json
import os
import re
from datetime import datetime
from pathlib import Path

DEFAULTS = {'uses': [], 'cards': []}
_LOG_TAIL = 64 * 1024
_FILES_MAX = 50
_TARGET_MAX = 120
_RECORD_FILES = ('validation-runs.jsonl', 'validation-pending.jsonl')
_LINE_RE = re.compile(r'^\[validation_status\] (CAPTURE|STUCK) (.*)$', re.M)
_ROOT_CASE = re.compile(r'^(.+?)(?:-rerun)?-\d{8}T\d{6}Z-capture$')
_EXEC_LOG = re.compile(r'^exp-(.+)-\d{8}T\d{6}Z\.log$')
_ASSIGN = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*=')
_GRAMMAR = ('!', '{', 'do', 'then', 'else', 'elif', 'time')
_INTERP = re.compile(r'^(?:(?:python|pypy)[0-9.]*(?:\.exe)?|py(?:\.exe)?)$')
_ESC_NEXT = ' \t"\'$;&|()<>\\#`\n'
_FRAMES_MAX = 6
_FRAME_LINES = 8
_FRAME_CHARS = 160
_RANK = {'spinning': 0, 'gpu-wait': 1, 'blocked': 2}
_HEREDOC = re.compile(r'<<-?\s*[\'"]?(\w+)[\'"]?[^\n]*\n.*?\n\s*\1[ \t]*(?=\n|$)', re.S)
_LC_LINE = re.compile(r'^LIVE-CAPTURE (.*)$', re.M)
_OTHER_LINE = re.compile(r'^(LIVENESS-SAMPLE|LIVENESS-REAP|MACHINE-SAMPLE)\b', re.M)
_EXIT_RE = re.compile(r'^\s*Exit code (-?\d+)')
_CLASSES = ('spinning', 'blocked', 'gpu-wait')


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


def _read_json(p):
    try:
        with open(p, 'r', encoding='utf-8') as f:
            d = json.load(f)
        return d if isinstance(d, dict) else None
    except Exception:
        return None


def _epoch(s):
    if isinstance(s, (int, float)) and not isinstance(s, bool):
        return float(s)
    try:
        return datetime.fromisoformat(str(s).replace('Z', '+00:00')).timestamp()
    except Exception:
        return None


def _repo_root(task_dir):
    for p in (task_dir, *task_dir.parents):
        if (p / '.laiath').is_dir():
            return p
    return task_dir.parents[2] if len(task_dir.parents) > 2 else task_dir


def _abs(repo, text):
    """Absolute Path of a repo-relative posix or absolute path text."""
    p = Path(str(text))
    return p if p.is_absolute() else repo / p


def _under_runs(task_dir, repo, dir_text):
    """Path parts of `dir_text` below `<task>/runs/` when its first component (the capture root) ends `-capture`,
    else None."""
    if not dir_text or dir_text == '-':
        return None
    try:
        rel = _abs(repo, dir_text).resolve().relative_to((task_dir / 'runs').resolve())
    except Exception:
        return None
    parts = rel.parts
    return list(parts) if parts and parts[0].endswith('-capture') else None


def _classes(summary_path):
    s = _read_json(summary_path) if summary_path else None
    out = {}
    if not s:
        return out
    for t in s.get('targets') or []:
        for g in (t.get('groups') or []) if isinstance(t, dict) else []:
            if not isinstance(g, dict):
                continue
            c = g.get('class')
            c = c if c in _CLASSES else 'other'
            try:
                out[c] = out.get(c, 0) + int(g.get('count') or 0)
            except Exception:
                pass
    return out


def _case_from_dir(dir_text, parts):
    root = parts[0] if parts else os.path.basename(str(dir_text).rstrip('/\\'))
    if not parts:  # a dir outside <task>/runs/: look for the root component anywhere in the path
        for comp in reversed(re.split(r'[\\/]+', str(dir_text))):
            if comp.endswith('-capture'):
                root = comp
                break
    m = _ROOT_CASE.match(root)
    return m.group(1) if m else None


def _link(task_dir, repo, live, dir_text):
    """(href, files) of a capture dir (C-LINK): only entries that exist; `href` = `summary.json` when it exists, else
    the first listed file, else None. No links outside `<task>/runs/<..>-capture` or in a static dump."""
    parts = _under_runs(task_dir, repo, dir_text)
    if not (live and parts):
        return None, []
    base = '/capture/' + '/'.join(parts)
    files = []
    try:
        for name in sorted(os.listdir(_abs(repo, dir_text)))[:_FILES_MAX]:
            isf = (_abs(repo, dir_text) / name).is_file()
            files.append({'name': name, 'href': base + '/' + name if isf else None})
    except Exception:
        return None, []
    has_summary = any(f['name'] == 'summary.json' and f['href'] for f in files)
    href = base + '/summary.json' if has_summary else next((f['href'] for f in files if f['href']), None)
    return href, files


def _row(task_dir, repo, live, source, typ, case, t, kind, status, reason, dir_text, summary):
    summ_path = None
    if summary and summary != '-':
        summ_path = _abs(repo, summary)
    elif dir_text and dir_text != '-':
        summ_path = _abs(repo, dir_text) / 'summary.json'
    href, files = _link(task_dir, repo, live, dir_text)
    return {'source': source, 'type': typ, 'case': case, 't': t, 'kind': kind, 'status': status, 'reason': reason,
            'dir': dir_text, 'summary': summary, 'classes': _classes(summ_path), 'href': href, 'files': files,
            'exp': None}


def _key(typ, dir_text, case, kind, reason):
    return (typ, dir_text) if dir_text and dir_text != '-' else (typ, case, kind, reason)


def _kv(text):
    out = {}
    for tok in text.split():
        k, sep, v = tok.partition('=')
        if sep:
            out[k] = v
    return out


def _tail(path):
    """Last `_LOG_TAIL` bytes of a file as text, and its mtime."""
    with open(path, 'rb') as f:
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(max(0, size - _LOG_TAIL))
        text = f.read().decode('utf-8', 'replace')
    return text, Path(path).stat().st_mtime


def _strip_exp(case):
    """`exp-<tag>` (the case of an `exec` capture dir name) -> `<tag>`."""
    return case[4:] if case and case.startswith('exp-') and len(case) > 4 else case


def _graph_capture_rows(task_dir, repo, live, graph_paths, map_path, new_key):
    """Rows (source `graph`) of the LIVE-CAPTURE lines in the file named by the `raw_data_path` of every `done`
    experiment of the given debug graphs."""
    out = []
    for gp in graph_paths:
        g = _read_json(gp)
        exps = g.get('experiments') if g else None
        for e in exps if isinstance(exps, list) else []:
            try:
                if not isinstance(e, dict) or e.get('status') != 'done' or not e.get('raw_data_path'):
                    continue
                raw = Path(map_path(e['raw_data_path']))
                raw = raw if raw.is_absolute() else repo / raw
                if not raw.is_file():
                    continue
                text, t = _tail(raw)
                for m in _LC_LINE.finditer(text):
                    f = _kv(m.group(1))
                    d = f.get('dir') or f.get('out') or '-'
                    parts = _under_runs(task_dir, repo, d)
                    case = _strip_exp(_case_from_dir(d, parts)) if d != '-' else None
                    case = case or (e.get('case') if isinstance(e.get('case'), str) else None) or e.get('id')
                    r = _row(task_dir, repo, live, 'graph', 'capture', case, t, f.get('kind'), f.get('status'),
                             f.get('reason'), d, f.get('summary'))
                    r['exp'] = e.get('id') if isinstance(e.get('id'), str) else None
                    if new_key(r):
                        out.append(r)
            except Exception:
                continue
    return out


def capture_rows(task_dir, live, graph_paths=None, map_path=None):
    """Newest-first rows of `{source, type, case, t, kind, status, reason, dir, summary, classes, href, files, exp}` (`exp` = the experiment id
    of an `exec` / `graph` row, else None).
    Sources: `record` (run records), `log` (`runs/<case>-*.log`), `exec` (`runs/exp-<tag>-<ts>.log`, case `<tag>`),
    `graph` (LIVE-CAPTURE lines of the files named by `raw_data_path` in `graph_paths`, default the task dir's
    `debug-graph*.json`; `map_path` rewrites a recorded path, default identity)."""
    if task_dir is None:
        return []
    task_dir = Path(task_dir)
    repo = _repo_root(task_dir)
    rows, keys = [], set()

    def add(r):
        rows.append(r)
        keys.add(_key(r['type'], r['dir'], r['case'], r['kind'], r['reason']))

    for fn in _RECORD_FILES:
        for rec in _rjsonl(task_dir / fn):
            try:
                case, t = rec.get('case'), _epoch(rec.get('timestamp'))
                for c in rec.get('capture') or []:
                    if isinstance(c, dict):
                        add(_row(task_dir, repo, live, 'record', 'capture', case, t, c.get('kind'), c.get('status'),
                                 c.get('reason'), c.get('dir'), c.get('summary')))
                st = rec.get('stuck')
                if isinstance(st, dict):
                    caps = [x for x in (st.get('captures') or []) if isinstance(x, str)]
                    add(_row(task_dir, repo, live, 'record', 'stuck', case, t, st.get('kind'), None,
                             st.get('reason'), caps[-1] if caps else '-', None))
            except Exception:
                continue
    seen_log = set()
    try:
        logs = sorted((task_dir / 'runs').glob('*.log'))
    except Exception:
        logs = []
    for lp in logs:
        prefix = lp.name.split('-', 1)[0]
        if prefix == 'probe':
            continue
        em = _EXEC_LOG.match(lp.name)
        try:
            text, t = _tail(lp)
        except Exception:
            continue
        for m in _LINE_RE.finditer(text):
            try:
                typ = 'capture' if m.group(1) == 'CAPTURE' else 'stuck'
                f = _kv(m.group(2))
                d = f.get('dir') if typ == 'capture' else f.get('capture')
                d = d or '-'
                parts = _under_runs(task_dir, repo, d)
                case = _case_from_dir(d, parts) if d != '-' else None
                if em:
                    case = em.group(1)
                elif case is None and d == '-' and prefix not in ('job', 'probe'):
                    case = prefix
                r = _row(task_dir, repo, live, 'exec' if em else 'log', typ, case, t, f.get('kind'),
                         f.get('status') if typ == 'capture' else None, f.get('reason'), d,
                         f.get('summary') if typ == 'capture' else None)
                if em:
                    r['exp'] = 'exp-' + em.group(1)
                k = _key(typ, d, case, r['kind'], r['reason'])
                if k in keys or k in seen_log:
                    continue
                seen_log.add(k)
                rows.append(r)
            except Exception:
                continue
    if graph_paths is None:
        try:
            graph_paths = sorted(task_dir.glob('debug-graph*.json'))
        except Exception:
            graph_paths = []

    def new_key(r):
        k = _key(r['type'], r['dir'], r['case'], r['kind'], r['reason'])
        if k in keys or k in seen_log:
            return False
        seen_log.add(k)
        return True

    rows += _graph_capture_rows(task_dir, repo, live, graph_paths, map_path or (lambda p: Path(str(p))), new_key)
    rows.sort(key=lambda r: r['t'] if r['t'] is not None else 0, reverse=True)
    return rows


def _tool_names(repo):
    """File names of the live-capture tools: the `*.py` files (not `__init__.py`) in `<repo>/skills/debug/live_capture/`,
    else in this checkout's own `skills/debug/live_capture/`, else `{'proc_snapshot.py'}` (a directory listing)."""
    for d in (Path(repo) / 'skills' / 'debug' / 'live_capture',
              Path(__file__).resolve().parents[3] / 'debug' / 'live_capture'):
        try:
            names = {p.name for p in d.iterdir() if p.is_file() and p.suffix == '.py' and p.name != '__init__.py'}
        except Exception:
            names = set()
        if names:
            return names
    return {'proc_snapshot.py'}


def _segments(body):
    """Quote-aware shell split: a list of command segments, each a list of words. `;`, `&`, `|`, `(`, `)` and an
    unquoted newline end a segment; a redirection (and its target word, and a leading fd digit) is dropped.
    Raises ValueError on an unbalanced quote."""
    segs, words, cur = [], [], []
    has = [False]
    skip = [False]
    q = None  # open quote char

    def end_word():
        if has[0]:
            w = ''.join(cur)
            if skip[0]:
                skip[0] = False
            else:
                words.append(w)
        cur.clear()
        has[0] = False

    def end_seg():
        end_word()
        if words:
            segs.append(list(words))
        words.clear()
        skip[0] = False

    i, n = 0, len(body)
    while i < n:
        c = body[i]
        if q == "'":
            if c == "'":
                q = None
            else:
                cur.append(c)
        elif q == '"':
            if c == '"':
                q = None
            elif c == '\\' and i + 1 < n and body[i + 1] in '"\\$`\n':
                i += 1
                if body[i] != '\n':
                    cur.append(body[i])
            else:
                cur.append(c)
        elif c in '\'"':
            q = c
            has[0] = True
        elif c == '\\' and i + 1 < n and body[i + 1] in _ESC_NEXT:
            i += 1
            if body[i] != '\n':
                cur.append(body[i])
                has[0] = True
        elif c in ' \t\r':
            end_word()
        elif c in '\n;|()' or (c == '&' and body[i + 1:i + 2] != '>'):
            end_seg()
        elif c in '<>&':
            if has[0] and ''.join(cur).isdigit():
                cur.clear()
                has[0] = False
            end_word()
            while i + 1 < n and body[i + 1] in '<>&|-':
                i += 1
            skip[0] = True
        else:
            cur.append(c)
            has[0] = True
        i += 1
    if q:
        raise ValueError('unbalanced quote')
    end_seg()
    return segs


def _base(word):
    return re.split(r'[\\/]', word)[-1].lower() if word else ''


def _interp_operand(rest, tools):
    """(tool, words after it) of an interpreter's argument list when it runs a live-capture tool; 'stop' when the
    interpreter runs code (`-c`); None otherwise."""
    j = 0
    while j < len(rest):
        w = rest[j]
        if w == '-c':
            return 'stop'
        if w == '-m':
            if j + 1 < len(rest):
                tool = rest[j + 1].rsplit('.', 1)[-1] + '.py'
                return (tool, rest[j + 2:]) if tool in tools else None
            return None
        if w.startswith('-') and w != '-':
            j += 2 if w in ('-W', '-X') else 1
            continue
        return (_base(w), rest[j + 1:]) if _base(w) in tools else None
    return None


def _fields(tool, rest):
    """(tool, sub, target, case) of the words after the matched tool word."""
    sub = next((x for x in rest if not x.startswith('-')), None)
    target = None
    for flag in ('--tree', '--case-tag'):
        if flag in rest and rest.index(flag) + 1 < len(rest):
            target = rest[rest.index(flag) + 1]
            break
    if target is None and '--' in rest:
        target = ' '.join(rest[rest.index('--') + 1:]).strip()[:_TARGET_MAX] or None
    case = rest[rest.index('--case-tag') + 1] if '--case-tag' in rest and rest.index('--case-tag') + 1 < len(rest) \
        else None
    return tool, sub, target, case


def _tool_call(cmd, tools, _depth=0):
    """`(tool, sub, target, case)` when the command line executes a live-capture tool (the command word is the tool, or
    an interpreter runs it as `-m` module or first operand; a quoted command string of any other command is re-scanned
    as a command line), else None. No command, wrapper or agent list: the tool set is `tools`."""
    try:
        segs = _segments(_HEREDOC.sub(' ', cmd or ''))
    except ValueError:
        return None
    for words in segs:
        i = 0
        while i < len(words) and (_ASSIGN.match(words[i]) or words[i] in _GRAMMAR):
            i += 1
        if i >= len(words):
            continue
        w, rest = words[i], words[i + 1:]
        if _base(w) in tools:
            return _fields(_base(w), rest)
        if _INTERP.match(_base(w)) or w.startswith('$(') or w.startswith('`'):
            r = _interp_operand(rest, tools)
            if isinstance(r, tuple):
                return _fields(r[0], r[1])
            continue
        if _depth < 3:
            for x in rest:
                if re.search(r'\s', x):
                    r = _tool_call(x, tools, _depth + 1)
                    if r is not None:
                        return r
    return None


@functools.lru_cache(maxsize=8192)
def _tool_call_cached(cmd, tools):
    """`_tool_call` memo (pure in `cmd` and the frozen tool set; call_rows runs twice per collect over the same calls)."""
    return _tool_call(cmd, tools)


def _never_ran(obj, tid, res):
    try:
        import flow_state
        return flow_state._never_ran(obj, tid, res)
    except Exception:
        return bool(res and res[0] and tid in getattr(obj, 'not_run', ()))


def _detached(summary, status, reason, end):
    if isinstance(summary, dict) and isinstance(summary.get('detached'), bool):
        return summary['detached']
    if reason == 'debugger-outlived':
        return False
    if end == 'target-exit':
        return None
    return True if status == 'ok' else None


def call_rows(units, task_dir):
    """Newest-first rows of `{aid, seg, type, t, tool, sub, target, case, status, reason, exit, hits, end, detached, out,
    kind, dir, summary}`, one per Bash call of a unit (`(aid, key, obj, t_min)`) whose command executes a live-capture
    tool (`_tool_call`). `kind` / `dir` / `summary` / `out` are the fields of the call's last LIVE-CAPTURE line (`out`
    only for probe lines), `case` the `--case-tag` value."""
    task_dir = Path(task_dir) if task_dir is not None else None
    repo = _repo_root(task_dir) if task_dir is not None else Path.cwd()
    tools = frozenset(_tool_names(repo))
    rows = []
    for aid, key, obj, t_min in units or ():
        try:
            seq = getattr(obj, 'seq', None)
            tu = list(getattr(obj, 'tu', {}).items())
            aligned = isinstance(seq, list) and len(seq) == len(tu)
            seg = str(key).split('#', 1)[1] if '#' in str(key) else None
            for k, (tid, (name, inp)) in enumerate(tu):
                if name != 'Bash' or not isinstance(inp, dict):
                    continue
                cmd = inp.get('command')
                parsed = _tool_call_cached(cmd, tools) if isinstance(cmd, str) or cmd is None else _tool_call(cmd, tools)
                if parsed is None:
                    continue
                t = seq[k][0] if aligned else None
                if t_min is not None and (t is None or t < t_min):
                    continue
                res = obj.results.get(tid)
                if res and _never_ran(obj, tid, res):
                    continue
                tool, sub, target, case = parsed
                text = (res[1] or '') if res else ''
                m = _EXIT_RE.match(text) if res and res[0] else None
                code = int(m.group(1)) if m else (0 if res and not res[0] else None)
                lines = _LC_LINE.findall(text)
                status = reason = hits = end = out = detached = kind = dir_text = summary = None
                if lines:
                    f = _kv(lines[-1])
                    status, reason, end, kind = f.get('status'), f.get('reason'), f.get('end'), f.get('kind')
                    out = f.get('out')
                    hits = int(f['hits']) if f.get('hits', '').isdigit() else None
                    if f.get('kind') == 'probe' or sub == 'probe':
                        summ = None
                        if out:
                            summ = _read_json(_abs(repo, out) / 'summary.json')
                        detached = _detached(summ, status, reason, end)
                    else:
                        hits = end = out = None
                        dir_text, summary = f.get('dir'), f.get('summary')
                else:
                    o = _OTHER_LINE.search(text)
                    status = o.group(1) if o else ('no-line' if res else 'pending')
                rows.append({'aid': aid, 'seg': seg, 'type': getattr(obj, 'type', None), 't': t, 'tool': tool,
                             'sub': sub, 'target': target, 'case': case, 'status': status, 'reason': reason,
                             'exit': code, 'hits': hits, 'end': end, 'detached': detached, 'out': out, 'kind': kind,
                             'dir': dir_text, 'summary': summary})
        except Exception:
            continue
    rows.sort(key=lambda r: r['t'] if r['t'] is not None else 0, reverse=True)
    return rows


def _named(x):
    return x not in (None, '', '-')


def is_use(row):
    """True when an agent call row is a use of a live-capture tool: its own LIVE-CAPTURE line names an output dir
    (`dir=` of a capture, `out=` of a probe). A sample, a preflight, a reader or a redirected run prints none."""
    return _named(row.get('dir')) or _named(row.get('out'))


def _cut(lines):
    return [str(x)[:_FRAME_CHARS] for x in lines[:_FRAME_LINES]]


def _frames(summary_path, dir_path, kind):
    """`(frames, fsum)` of a capture (C-FRAMES): at most 6 entries x 8 frames x 160 chars. `kind` 'moment': one entry per
    `moment-<n>.txt` of `dir_path` (n ascending); else the groups with frames of the `targets[]` of `summary.json`: the
    best-ranked group (spinning, gpu-wait, blocked, other; then count) of each target first, then the rest by rank.
    `fsum` = `{targets, spinning, gpu_wait}` over all groups before the cut (None for moment / no frames)."""
    try:
        if kind == 'moment':
            files = []
            for p in dir_path.iterdir():
                m = re.fullmatch(r'moment-(\d+)\.txt', p.name)
                if m and p.is_file():
                    files.append((int(m.group(1)), p))
            out = []
            for _n, p in sorted(files)[:_FRAMES_MAX]:
                lines = [x.rstrip() for x in p.read_text(encoding='utf-8', errors='replace').splitlines() if x.strip()]
                out.append({'image': p.name, 'pid': None, 'class': 'moment', 'count': 1, 'top': _cut(lines)})
            return out, None
        s = _read_json(summary_path)
        if not s:
            return [], None
        cands, ntargets, spin, gpuw, order = [], 0, 0, 0, 0
        for t in s.get('targets') or []:
            if not isinstance(t, dict):
                continue
            had = False
            for g in t.get('groups') or []:
                if not isinstance(g, dict):
                    continue
                had = True
                cls = g.get('class') if isinstance(g.get('class'), str) else 'other'
                try:
                    cnt = int(g.get('count') or 0)
                except Exception:
                    cnt = 0
                spin += cnt if cls == 'spinning' else 0
                gpuw += cnt if cls == 'gpu-wait' else 0
                top = g.get('top')
                if isinstance(top, list) and top:
                    cands.append(((_RANK.get(cls, 3), -cnt, order), ntargets,
                                  {'image': t.get('image'), 'pid': t.get('pid'), 'class': cls, 'count': cnt,
                                   'top': _cut(top)}))
                order += 1
            ntargets += 1 if had else 0
        best = {}
        for key, tid, ent in cands:
            if tid not in best or key < best[tid][0]:
                best[tid] = (key, tid, ent)
        pick = sorted(best.values(), key=lambda x: x[1])[:_FRAMES_MAX]
        chosen = {id(x[2]) for x in pick}
        rest = sorted((x for x in cands if id(x[2]) not in chosen), key=lambda x: x[0])
        pick = pick + rest[:_FRAMES_MAX - len(pick)]
        frames = [x[2] for x in sorted(pick, key=lambda x: x[0])]
        return frames, ({'targets': ntargets, 'spinning': spin, 'gpu_wait': gpuw} if frames else None)
    except Exception:
        return [], None


_XE_VERDICTS = 5
_XE_CHARS = 480


def _xe_fault(dir_path):
    """`{faults, attributed, verdicts}` from the `xe_fault` key `proc_snapshot.py gpu` writes into `<dir>/gpu.json`
    (xe journal page faults placed on a buffer / kernel by skills/debug/xe_gpu_fault), else None."""
    try:
        x = (_read_json(dir_path / 'gpu.json') or {}).get('xe_fault')
        if not isinstance(x, dict) or not x.get('faults'):
            return None
        v = [str(s)[:_XE_CHARS] for s in (x.get('verdicts') or [])][:_XE_VERDICTS]
        return {'faults': int(x['faults']), 'attributed': int(x.get('attributed') or 0), 'verdicts': v}
    except Exception:
        return None


_CAPTURE_MEANS = ('cap-timeout capture', 'moment dump', 'agent capture', 'experiment capture')


def _oc(means, status, reason, hits):
    """Outcome class of a use row (C-OC)."""
    if means == 'missed':
        return 'missed'
    if status in (None, 'pending'):
        return 'pending'
    if means == 'agent probe':
        if status in ('ok', 'partial'):
            return 'hit' if (hits or 0) > 0 else 'no-hit'
        return 'failed'
    if status == 'ok':
        return 'ok'
    if str(reason or '').startswith('attach-failed'):
        return 'proc-only'
    return 'partial' if status == 'partial' else 'failed'


def _status_text(status, reason, fmt):
    s = str(status) if status is not None else 'pending'
    return (s + fmt % reason) if _named(reason) else s


def _norm(repo, text):
    return os.path.normcase(os.path.normpath(str(_abs(repo, text))))


def _known_cases(task_dir, captures):
    known = {r['case'] for r in captures if r.get('case')}
    for fn in _RECORD_FILES:
        for rec in _rjsonl(task_dir / fn):
            if isinstance(rec.get('case'), str):
                known.add(rec['case'])
    return known


def use_rows(task_dir, captures, calls, live, misses=(), unit_cases=None, unit_types=None, map_path=None):
    """Newest-first (`t` None last) use rows `{t, means, group, detail, by, case, outcome, oc, frames, fsum, dir, href}`:
    one per capture row of type `capture`, per agent call that `is_use`, per missed row (C-USES rev12, C-USE, C-DEDUPE,
    C-BYEXP, C-WHERE). An agent use whose resolved dir equals a capture row's is dropped (one capture, one row)."""
    task_dir = Path(task_dir)
    repo = _repo_root(task_dir)
    mp = map_path or (lambda p: p)

    def res(text):
        if not _named(text):
            return text
        try:
            return str(mp(text))
        except Exception:
            return text

    def make(means, group, detail, by, case, t, status, reason, text, shown, d, s, hits=None):
        outcome, frames, fsum = text, [], None
        href, _files = _link(task_dir, repo, live, d)
        if means in _CAPTURE_MEANS:
            dir_ok = _named(d) and _abs(repo, d).is_dir()
            if dir_ok:
                summ = _abs(repo, s) if _named(s) else _abs(repo, d) / 'summary.json'
                frames, fsum = _frames(summ, _abs(repo, d), 'moment' if means == 'moment dump' else 'stack')
            if not frames:
                if status in ('ok', 'partial') and _named(d) and not dir_ok:
                    outcome += ' · frames not readable here (%s)' % shown
                else:
                    outcome += ' · no frames'
        row = {'t': t, 'means': means, 'group': group, 'detail': detail, 'by': by, 'case': case or '-',
               'outcome': outcome, 'oc': _oc(means, status, reason, hits), 'frames': frames, 'fsum': fsum,
               'dir': shown if shown is not None else '-', 'href': href}
        xe = _xe_fault(_abs(repo, d)) if means in _CAPTURE_MEANS and _named(d) else None
        if xe:  # key only when the gpu capture found xe page faults, so other rows keep their shape
            row['xe'] = xe
        return row

    uses, cap_dirs = [], set()
    for r in captures or ():
        try:
            if r.get('type') != 'capture':
                continue
            moment = r.get('kind') == 'moment'
            auto = r.get('source') in ('record', 'log')
            means = 'moment dump' if moment else ('cap-timeout capture' if auto else 'experiment capture')
            group = 'auto' if (moment or auto) else 'exp'
            by = 'run' if auto else ('runner ' + r['exp'] if r.get('exp') else 'runner experiment')
            d, s = res(r.get('dir')), res(r.get('summary'))
            uses.append(make(means, group, '-' if moment else (r.get('kind') or '-'), by, r.get('case'), r.get('t'),
                             r.get('status'), r.get('reason'), _status_text(r.get('status'), r.get('reason'), ': %s'),
                             r.get('dir'), d, s))
            if _named(d):
                cap_dirs.add(_norm(repo, d))
        except Exception:
            continue
    known = _known_cases(task_dir, captures or ())
    for r in calls or ():
        try:
            if not is_use(r):
                continue
            probe = r.get('kind') == 'probe' or r.get('sub') == 'probe'
            shown = (r.get('out') or r.get('dir')) if probe else (r.get('dir') or r.get('out'))
            d, s = res(shown), res(r.get('summary'))
            if not probe and _named(d) and _norm(repo, d) in cap_dirs:
                continue
            key = '%s#%s' % (r['aid'], r['seg']) if r.get('seg') else r['aid']
            case = r.get('case') or ', '.join(c for c in (unit_cases or {}).get(key, ()) if c in known)
            text = _status_text(r.get('status'), r.get('reason'), ' (%s)')
            if r.get('exit') is not None:
                text += ' exit %s' % r['exit']
            if r.get('hits') is not None:
                text += ' hits %s' % r['hits']
            if r.get('end'):
                text += ' end %s' % r['end']
            if isinstance(r.get('detached'), bool):
                text += ' detached %s' % ('yes' if r['detached'] else 'no')
            uses.append(make('agent probe' if probe else 'agent capture', 'agent',
                             '%s %s' % (r.get('tool') or '-', r.get('sub') or '-'),
                             '%s %s' % (r.get('type') or '-', key), case, r.get('t'), r.get('status'), r.get('reason'),
                             text, shown, d, s, hits=r.get('hits')))
        except Exception:
            continue
    for m in misses or ():
        try:
            key = str(m.get('id') or '').split(':', 1)[-1]
            uses.append({'t': _epoch(m.get('started_at')), 'means': 'missed', 'group': 'miss', 'detail': '-',
                         'by': '%s %s' % ((unit_types or {}).get(key) or '-', key),
                         'case': ', '.join(str(c) for c in m.get('cases') or ()) or '-',
                         'outcome': 'missed: %s' % (m.get('impact') or ''), 'oc': 'missed', 'frames': [],
                         'fsum': None, 'dir': '-', 'href': None})
        except Exception:
            continue
    uses.sort(key=lambda u: (u['t'] is None, -(u['t'] or 0)))
    return uses


_CARDS = (('cap-timeout capture', 'Cap-timeout capture', 'auto'), ('moment dump', 'Moment dump', 'auto'),
          ('agent capture', 'Agent capture', 'agent'), ('agent probe', 'Agent probe', 'agent'),
          ('experiment capture', 'Experiment capture', 'exp'), ('missed', 'Missed', 'miss'))
_SPLIT = ('ok', 'hit', 'no-hit', 'partial', 'proc-only', 'pending', 'failed')


def means_cards(uses):
    """The six per-means cards `{means, label, group, used, split}` of a use-row list (C-CARDS). `used` = rows of that
    means (Missed: distinct case ids over the missed rows); `split` = `[[oc, n], ...]` in `_SPLIT` order, n > 0."""
    cards = []
    for means, label, group in _CARDS:
        rows = [u for u in uses or () if u.get('means') == means]
        if means == 'missed':
            cases = {c.strip() for u in rows for c in str(u.get('case') or '').split(',')} - {'', '-'}
            used, split = len(cases), []
        else:
            used = len(rows)
            split = [[oc, n] for oc in _SPLIT for n in [sum(1 for u in rows if u.get('oc') == oc)] if n > 0]
        cards.append({'means': means, 'label': label, 'group': group, 'used': used, 'split': split})
    return cards


def section(task_dir, units, live, unit_cases=None, misses=None, map_path=None):
    out = {'uses': [], 'cards': []}
    if task_dir is None:
        return out
    task_dir = Path(task_dir)
    try:
        caps = capture_rows(task_dir, live, map_path=map_path)
    except Exception:
        caps = []
    try:
        calls = call_rows(units, task_dir)
    except Exception:
        calls = []
    types = {}
    for u in units or ():
        try:
            types[u[1]] = getattr(u[2], 'type', None)
        except Exception:
            continue
    try:
        out['uses'] = use_rows(task_dir, caps, calls, live, misses or (), unit_cases, types, map_path)
    except Exception:
        pass
    try:
        out['cards'] = means_cards(out['uses'])
    except Exception:
        pass
    return out
