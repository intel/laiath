# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Main's hands-on work (headless-main-gate deny classes) and the End user's interaction events (plan R5b D39a-D44).

Calls are classified by the real hook (loaded lazily, never at import time of collect / flow_state), not by a copy.
"""
import contextlib
import importlib.util
import io
import re
import sys
import time
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import collect  # noqa: E402

HOOK_REL = Path('.claude') / 'hooks' / 'headless-main-gate.py'
MAX_ITEMS = 100
_FILE_TOOLS = ('Read', 'Edit', 'Write', 'MultiEdit', 'NotebookEdit')
_EDIT_TOOLS = ('Edit', 'Write', 'MultiEdit', 'NotebookEdit')


# ----------------------------------------------------------------------------- hook loading (D40a)

_HOOKS = {}  # path str -> (module or None, error string)


def hook_candidates(laiath):
    """The run's own repo hook first (`--laiath` root), then the monitor's repo (parents[4])."""
    out = []
    if laiath:
        out.append(Path(laiath) / HOOK_REL)
    out.append(Path(__file__).resolve().parents[4] / HOOK_REL)
    return out


def load_hook(laiath=None):
    """(module|None, status, hook_path). The first existing candidate is loaded (no second try on failure)."""
    path = next((p for p in hook_candidates(laiath) if p.is_file()), None)
    if path is None:
        return None, 'unavailable: headless-main-gate.py not found', ''
    key = str(path)
    if key not in _HOOKS:
        saved = list(sys.path)
        had = '_hook_errors' in sys.modules
        mod, err = None, ''
        try:
            spec = importlib.util.spec_from_file_location('hm_headless_main_gate_%d' % len(_HOOKS), key)
            m = importlib.util.module_from_spec(spec)
            with contextlib.redirect_stdout(io.StringIO()):
                spec.loader.exec_module(m)
            mod = m
        except BaseException as e:  # the hook sys.exit(0)s at import when _hook_errors is missing
            err = '%s: %s' % (type(e).__name__, e)
        finally:
            sys.path[:] = saved
            if not had:
                sys.modules.pop('_hook_errors', None)
        _HOOKS[key] = (mod, err)
    mod, err = _HOOKS[key]
    if mod is None:
        return None, 'unavailable: ' + err, key
    return mod, 'ok', key


# ----------------------------------------------------------------------------- path normalisation (D40e)

_MSYS = re.compile(r'(?<![\w/.:~$}-])/([A-Za-z])(?=/|[\s\'";&|)]|$)')
_WINBS = re.compile(r'[A-Za-z]:\\[^\s\'";&|<>()]*')
_ABS = re.compile(r'(?<![\w.:~$}/-])((?:[A-Za-z]:/|/)[^\s\'";&|<>()`]*)')


def _cwd_norm(cwd):
    return (cwd or '').replace('\\', '/').rstrip('/')


def _norm_text(s, cwd):
    """Windows session cwd: `\\` -> `/` in drive paths, Git-Bash `/x/...` -> `X:/...`, cwd prefix case-folded to cwd."""
    cwd = _cwd_norm(cwd)
    if not re.match(r'^[A-Za-z]:', cwd):
        return s
    s = _WINBS.sub(lambda m: m.group(0).replace('\\', '/'), s)
    s = _MSYS.sub(lambda m: m.group(1).upper() + ':', s)
    return re.sub(r'(?<![\w:])' + re.escape(cwd) + r'(?=/|[\s\'"\\;&|)]|$)', lambda m: cwd, s, flags=re.I)


def _inside(tok, cwd):
    cwd = _cwd_norm(cwd)
    a, b = tok.rstrip('/'), cwd
    if re.match(r'^[A-Za-z]:', cwd):
        a, b = a.lower(), b.lower()
    return a == b or a.startswith(b + '/')


def _abs_paths(text, cwd=''):
    """D40d path tokens: `X:/...` under a drive-letter cwd, `/x...` under any other cwd (`//`, `/=` and the like are not paths)."""
    keep = r'^[A-Za-z]:/' if re.match(r'^[A-Za-z]:', _cwd_norm(cwd)) else r'^/[\w.-]'
    return [t for t in _ABS.findall(text) if not t.startswith('/dev/') and re.match(keep, t)]


def _is_abs(p):
    return p.startswith('/') or re.match(r'^[A-Za-z]:/', p) is not None


# ----------------------------------------------------------------------------- classification (D40, D40d)

def _call_text(name, inp):
    inp = inp or {}
    if name == 'Bash':
        return (str(inp.get('command') or '').strip().split('\n') or [''])[0][:160]
    if name in _FILE_TOOLS:
        return str(inp.get('file_path') or inp.get('notebook_path') or '')[:160]
    return ('%s %s' % (inp.get('pattern') or '', inp.get('path') or '')).strip()[:160]


def classify(hook, name, inp, cwd):
    """Display class of a call the hook would deny / record-deny, else None (in-role)."""
    inp = inp or {}
    pd = _cwd_norm(cwd)
    if name == 'Bash':
        cmd = _norm_text(str(inp.get('command') or ''), cwd)
        body = hook._strip_heredocs(cmd) if hasattr(hook, '_strip_heredocs') else cmd  # heredoc text is data
        if hook.bash_verdict(cmd, pd):
            if re.search(r'\bcargo\b', body):
                cls = 'cargo'
            elif re.search(r'LAIATH_GPU_EXEC|remote_client_exec', body):
                cls = 'gpu exec'
            elif re.search(r'\bsed\b[^|;&]*\s-[A-Za-z]*i', body) or '--in-place' in body:
                cls = 'source edit'
            else:
                cls = 'source read'
        elif hook.record_bash_verdict(cmd):
            cls = 'check verdict'
        else:
            return None
        toks = _abs_paths(body, cwd)
        if pd and toks and not any(_inside(t, pd) for t in toks):
            return 'outside the repo'
        return cls
    if name in _FILE_TOOLS:
        raw = str(inp.get('file_path') or inp.get('notebook_path') or '')
        p = _norm_text(raw.replace('\\', '/'), cwd)
        if hook.is_source(p, pd):
            cls = 'source edit' if name in _EDIT_TOOLS else 'source read'
        elif hook.record_file_verdict(name, dict(inp, file_path=p)):
            cls = 'escalation record' if p.rsplit('/', 1)[-1] == 'plan.md' else 'check verdict'
        else:
            return None
    elif name in ('Grep', 'Glob'):
        raw = str(inp.get('path') or '')
        p = _norm_text(raw.replace('\\', '/'), cwd)
        if not p or hook.is_root(p, pd):
            return 'repo-root search'
        if not hook.is_source(p, pd):
            return None
        cls = 'source read'
    else:
        return None
    if pd and p and _is_abs(p) and not _inside(p, pd):
        return 'outside the repo'
    return cls


def not_executed_why(text):
    """D40b: why an error result means the call never ran, else None."""
    t = (text or '').lstrip()
    if 'headless-main-gate' in t:
        return 'denied by headless-main-gate'
    if t.startswith('PreToolUse:'):
        i = t.find('hook error: ')
        name = t[i + len('hook error: '):].split(':', 1)[0][:40].strip() if i >= 0 else 'hook'
        return 'denied by ' + name
    if t.startswith('Permission to use '):
        return 'denied by permission'
    if "doesn't want to proceed" in t or 'doesn\u2019t want to proceed' in t:
        return 'rejected by the user'
    if t.startswith('<tool_use_error>'):
        return 'not executed (tool error)'
    return None


def agent_calls(agent):
    """[(t, name, input, result|None)] aligned like flow_state._bash_calls; None when seq / tu lengths differ."""
    ids = list(agent.tu.keys())
    if len(ids) != len(agent.seq):
        return None
    return [(t, name, inp, agent.results.get(ids[k])) for k, (t, name, inp, _m) in enumerate(agent.seq)]


def session_cwd(path):
    return _scan(path)[1]


def classify_run(ctx):
    """-> dict(status, hook_path, items (chronological), hands_on, hands_on_denied). Items carry node None, why '' for
    executed calls (stage attribution is a later package)."""
    run = getattr(ctx, 'run', None)
    laiath = getattr(getattr(ctx, 'args', None), 'laiath', None)
    out = dict(status='ok', hook_path='', items=[], hands_on=0, hands_on_denied=0)
    hook, status, hp = load_hook(laiath)
    out['hook_path'] = hp
    if hook is None:
        out['status'] = status
        return out
    cwd = session_cwd(collect.main_paths(ctx))
    # a local session may run several tasks: Main's calls before this task's start belong to an earlier task
    cut = collect.task_cut(ctx) if getattr(ctx, 'mode', None) == 'local' else None
    degraded = False
    for aid, a in ((run.agents if run is not None else {}) or {}).items():
        if not collect.is_main(a):
            continue
        calls = agent_calls(a)
        if calls is None:
            degraded = True
            calls = [(t, name, inp, None) for t, name, inp, _m in a.seq]
        for t, name, inp, res in calls:
            if cut is not None and (t or 0) < cut:
                continue
            try:
                cls = classify(hook, name, inp, cwd)
            except Exception:
                cls = None  # the hook fails open
            if cls is None:
                continue
            why = ''
            denied = False
            if not degraded and res and res[0]:
                w = not_executed_why(res[1])
                if w:
                    denied, why = True, w
            out['items'].append(dict(t=float(t or 0.0), node=None, tool=name, **{'class': cls}, call=_call_text(name, inp),
                                     denied=denied, why=why))
    if degraded:
        out['status'] = 'degraded: seq/tu mismatch'
        for it in out['items']:
            it['why'] = 'not counted: seq/tu mismatch'
        return out
    out['hands_on'] = sum(1 for it in out['items'] if not it['denied'])
    out['hands_on_denied'] = sum(1 for it in out['items'] if it['denied'])
    return out


def block(res):
    """flow.main_work for a classify_run result: newest first, at most MAX_ITEMS."""
    items = sorted(res['items'], key=lambda i: -i['t'])
    return dict(status=res['status'], hook_path=res['hook_path'], items=items[:MAX_ITEMS],
                truncated=max(0, len(items) - MAX_ITEMS), during_summary=during_summary(res))


def during_summary(res):
    """D48 / R5d.6: [{rel, nodes, count}] over ALL non-denied items (before the item cap), count desc then first item
    time; [] unless the status is ok."""
    if res['status'] != 'ok':
        return []
    groups = {}
    for it in sorted(res['items'], key=lambda i: i['t']):
        d = it.get('during')
        if it.get('denied') or not d:
            continue
        g = groups.setdefault((d['rel'], tuple(d['nodes'])), [0, len(groups)])
        g[0] += 1
    return [dict(rel=k[0], nodes=list(k[1]), count=g[0]) for k, g in sorted(groups.items(), key=lambda kv: (-kv[1][0], kv[1][1]))]


# ----------------------------------------------------------------------------- user events (D39a, D44)

_PREFIXES = ('<task-notification>', '<local-command-', '<system-reminder>', 'Stop hook feedback', '[Request interrupted',
             'Another Claude session sent a message', '<teammate-message', '<agent-message')
_SCAN = {}


def _is_message(text, origin):
    if not text.strip():
        return False
    if isinstance(origin, dict):
        return origin.get('kind') == 'human'
    t = text.lstrip()
    return not t.startswith(_PREFIXES) and 'stopped by the user' not in text


def _scan_init():
    return dict(events=[], cwd='', asks=set())


def _scan_step(st, d, _i):
    if not isinstance(d, dict):
        return
    if not st['cwd'] and d.get('cwd'):
        st['cwd'] = str(d['cwd'])
    t = collect._its(d.get('timestamp')) or 0.0
    typ = d.get('type')
    m = d.get('message') or {}
    c = m.get('content') if isinstance(m, dict) else None
    events, asks = st['events'], st['asks']
    if typ == 'assistant':
        for b in c if isinstance(c, list) else []:
            if isinstance(b, dict) and b.get('type') == 'tool_use' and b.get('name') == 'AskUserQuestion':
                asks.add(b.get('id'))
    elif typ == 'user':
        texts = [c] if isinstance(c, str) else [b.get('text', '') for b in c or [] if isinstance(b, dict) and b.get('type') == 'text']
        if any(isinstance(x, str) and x.lstrip().startswith('[Request interrupted by user') for x in texts):
            events.append((t, 'interrupt'))
        tur = d.get('toolUseResult')
        if isinstance(c, list) and isinstance(tur, dict) and tur.get('answers'):
            for b in c:
                if isinstance(b, dict) and b.get('type') == 'tool_result' and b.get('tool_use_id') in asks:
                    events.append((t, 'answer'))
        if not d.get('isMeta') and not d.get('isCompactSummary') and _is_message(collect._text_blocks(c), d.get('origin')):
            events.append((t, 'message'))
    elif typ == 'attachment':
        at = d.get('attachment') or {}
        p = at.get('prompt')
        if at.get('type') == 'queued_command' and not at.get('isMeta') and isinstance(p, str) and _is_message(p, at.get('origin')):
            events.append((t, 'message'))


def _scan(path):
    """([(t, kind)] sorted by time, session cwd) of the main transcript(s): `path` is one file or a list (the chain,
    oldest first). One C-FOLD pass (key 'userscan'); the sorted result is cached per (paths, sizes, mtime_ns)."""
    paths = [path] if isinstance(path, (str, Path)) else list(path or [])
    if not paths:
        return [], ''
    try:
        sts = [Path(p).stat() for p in paths]
        key = ('|'.join(str(p) for p in paths), tuple(s.st_size for s in sts), tuple(s.st_mtime_ns for s in sts))
    except Exception:
        return [], ''
    if key in _SCAN:
        return _SCAN[key]
    fs = collect.hra_lib.fold_lines(paths, 'userscan', _scan_init, _scan_step)
    events = sorted(fs['events'], key=lambda e: e[0])
    for k in [k for k in _SCAN if k[0] == key[0]]:  # one entry per path set: a growing transcript must not pile up keys
        del _SCAN[k]
    _SCAN[key] = (events, fs['cwd'])
    return _SCAN[key]


def user_events(path):
    """[(t, kind)] with kind in message / interrupt / answer, oldest first."""
    return _scan(path)[0]


def user_messages(path):
    return [t for t, k in user_events(path) if k == 'message']


def summary(events):
    ev = list(events)
    last = ev[-1] if ev else None
    return dict(messages=sum(1 for _t, k in ev if k == 'message'), interrupts=sum(1 for _t, k in ev if k == 'interrupt'),
                answers=sum(1 for _t, k in ev if k == 'answer'),
                last_t=last[0] if last else None, last_kind=last[1] if last else None)


# ----------------------------------------------------------------------------- stage attribution (D41, D41a)

_ALL = frozenset(('source read', 'source edit', 'cargo', 'gpu exec', 'check verdict', 'repo-root search'))
BADGE_POLICY = {  # node id -> display classes that badge it; absent = no badge (plan D41 table, yes rows only)
    'implement': _ALL, 'fix_implement': _ALL,
    'dbg_debug': frozenset(('source read', 'source edit', 'cargo', 'gpu exec')),
    'plan': frozenset(('source read', 'repo-root search')), 'gguf': frozenset(('source read', 'repo-root search')),
    'fix_plan': frozenset(('source read', 'repo-root search')),
    'code_review': frozenset(('check verdict',)), 'result_review': frozenset(('check verdict',)),
    'dbg_code_gate': frozenset(('check verdict',)),
}


def _hms(t):
    return time.strftime('%H:%M:%S', time.gmtime(t))


def _seg_end(ag, seg, t):
    """End of a segment as of call time t: a running agent's open last segment lasts up to t1 + RUNNING_PENDING_TOOL_S."""
    if seg[1] is not None:
        return seg[1]
    t1 = ag.get('t1') or seg[0]
    return t1 + collect.RUNNING_PENDING_TOOL_S if ag.get('running') and t <= t1 + collect.RUNNING_PENDING_TOOL_S else t1


def attribute(items, agents, acts, events):
    """Fill `node` / `why` of the executed items in place (D41 rules (0)-(5), precision first). `agents` = non-MAIN
    agents (dicts: aid, type, t0, t1, running, segments); `acts` = node id -> act dicts; `events` = [(t, kind)]."""
    ag_node = {}
    for nid, al in acts.items():
        for x in al:
            ag_node.setdefault(x['aid'], []).append((x['t'], nid))

    def node_of(ag, t):
        c = sorted(ag_node.get(ag['aid'], ()))
        before = [n for ct, n in c if ct <= t]
        return before[-1] if before else (c[0][1] if c else None)

    def label(ag, t):
        return node_of(ag, t) or ag['type']

    for it in items:
        if it.get('denied'):
            continue  # (0) not executed: the WP30c reason stays
        t, cls = it['t'], it['class']
        if cls == 'outside the repo':
            it['node'], it['why'] = None, 'outside the repo'
            continue
        opened, last_end = [], None  # open (agent, segment); latest (end, agent) at or before t
        for ag in agents:
            for seg in ag.get('segments') or ():
                end = _seg_end(ag, seg, t)
                if seg[0] <= t <= end:
                    opened.append((ag, seg))
                elif end < t and (last_end is None or end > last_end[0]):
                    last_end = (end, ag)
        it['node'] = None
        if not opened:  # (1)
            it['why'] = ('no open act: %s ended %ds earlier' % (label(last_end[1], t), int(t - last_end[0]))
                         if last_end else 'no open act: before the first act')
            continue
        if len(opened) >= 2:  # (2)
            it['why'] = 'ambiguous: %d open (%s)' % (len(opened), ', '.join(label(a, t) for a, _s in opened))
            continue
        ag, seg = opened[0]
        nid = node_of(ag, t)
        if nid is None:
            it['why'] = 'open agent %s is not a stage act' % ag['type']
            continue
        ev = next((et for et, _k in events if seg[0] < et <= t), None)  # (3)
        if ev is not None:
            it['why'] = 'user input at %s inside the window' % _hms(ev)
            continue
        if cls not in BADGE_POLICY.get(nid, ()):  # (4)
            it['why'] = '%s does not badge %s' % (nid, cls)
            continue
        hb = next(((o['type'], e) for o in agents if o is not ag for s in o.get('segments') or ()
                   for e in (_seg_end(o, s, t),)
                   if not (s[1] is None and o.get('running') and e > t) and seg[0] < e <= t), None)  # (5) D41a end
        if hb is not None:
            it['why'] = 'handback of %s at %s inside the window' % (hb[0], _hms(hb[1]))
            continue
        it['node'] = nid
        it['why'] = 'only open act %s %s, class %s' % (str(ag['aid'])[:8], nid, cls)


def during(items, agents, acts, now):
    """D48: set `during` = {rel: in|after|before, nodes} on EVERY item (context only: never touches node / why / badges).
    `in`: credited-act nodes of the agents whose span t0..t1 (running: ..now) holds t, in `acts` (flow) order; `after`: the
    node of the agent whose span ended last before t; `before`: none ended yet. Agents with no credited act are ignored."""
    ag_node = {}
    for nid, al in acts.items():
        for x in al:
            ag_node.setdefault(x['aid'], []).append((x['t'], nid))
    order = {nid: i for i, nid in enumerate(acts)}

    def node_of(ag, t):
        c = sorted(ag_node[ag['aid']])
        before = [n for ct, n in c if ct <= t]
        return before[-1] if before else c[0][1]

    spans = []
    for ag in agents:
        if ag['aid'] not in ag_node or ag.get('t0') is None:
            continue
        t1 = ag.get('t1') if ag.get('t1') is not None else ag['t0']
        spans.append((ag, ag['t0'], max(t1, now) if ag.get('running') else t1))
    for it in items:
        t = it['t']
        holding = [(a, e) for a, s0, e in spans if s0 <= t <= e]
        if holding:
            it['during'] = dict(rel='in', nodes=sorted({node_of(a, t) for a, _e in holding}, key=order.get))
            continue
        ended = [(e, a) for _a, s0, e in spans for a in (_a,) if e < t]
        if ended:
            it['during'] = dict(rel='after', nodes=[node_of(max(ended, key=lambda x: x[0])[1], t)])
        else:
            it['during'] = dict(rel='before', nodes=[])
