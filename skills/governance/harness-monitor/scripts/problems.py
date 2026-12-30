# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Fixed-problems list + debug-graph tree from debug agents (plan §4.1 `problems`/`debug_graph`). Never raises."""
import functools
import json
import os
import re
import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import collect  # noqa: E402

_ID = re.compile(r'\b[A-Z]+\d{2,}[a-z]?\b')
_OBS = re.compile(r'^\s*(?:-\s*)?Observed:\s*(.*)', re.M)
_ROOT = re.compile(r'^\s*(?:-\s*)?Root cause:\s*(.*)', re.M)
# line start, or after a sentence ("... nothing committed. Verdict: fixed.")
_VERD = re.compile(r'(?:^\s*(?:[-*]\s+)?|(?<=[.!?] ))\*{0,2}Verdict[^:\n]{0,40}:\*{0,2}\s*(\S.*)', re.M)
_NEXT = re.compile(r'^\s*NEXT:\s*(.*)', re.M)
# a report line that starts with the token and names a real item (not a `<placeholder>`); a prose mention never matches
_TOKLINE = r'^[ \t>*`-]*({}[ \t]+(?=[^\s<])[^\n]*)'
_ENV = re.compile(_TOKLINE.format('ENV-MISSING'), re.M)
_TOOL = re.compile(_TOKLINE.format('TOOL-OBTAINED'), re.M)


_VERD_WORD = re.compile(r'(?i)(fixed|stability unconfirmed|fail|not fixed)')
_VERD_CANON = {'fixed': 'fixed', 'stability unconfirmed': 'stability unconfirmed', 'fail': 'FAIL', 'not fixed': 'not fixed'}


def _verdict(text):
    """Canonical debug.md verdict word of the first Verdict line whose value starts with one, else ''."""
    # finditer consumes the line, so a Verdict quoted inside another Verdict value is never a candidate
    for m in _VERD.finditer(text or ''):
        w = _VERD_WORD.match(re.sub(r'[*`]', '', m.group(1)).strip())
        if w:
            return _VERD_CANON[w.group(1).lower()]
    return ''


def _first(rx, text):
    m = rx.search(text or '')
    return m.group(1).strip() if m else ''


_REPRO = re.compile(r'^#{2,4}\s*Reproduction\b[^\n]*\n([\s\S]*?)(?=^#{1,4}\s|\Z)|^\s*(?:[-*]\s+)?\*{0,2}Reproduction\b[^\n]*', re.M)
_VLINE = re.compile(r'(?:TESTSET-WRONG|CANNOT-FIX)\s+`?\*{0,2}([A-Z]+\d{2,}[a-z]?)\b', re.M)
_TSW = re.compile(r'^(?!\s*NEXT:)[^\n]*?TESTSET-WRONG\s+`?\*{0,2}[A-Z]+\d{2,}\*{0,2}`?[ :]*([^\n]*)\n?([^\n]*\n?[^\n]*)', re.M)
_PASSED = re.compile(r'\b[A-Z]+\d{2,}(?:\s*[/,&]\s*[A-Z]+\d{2,}|\s+and\s+[A-Z]+\d{2,})*\s+PASS(?:ED)?\b')
_NOTPASS = re.compile(r'\b([A-Z]+\d{2,}[a-z]?)\s+(?:FAIL|INCONCLUSIVE|REFUSED|BLOCKED)')
_TAGLN = re.compile(r'\s*(?:SUBTASK|WP-BRIEF|CHECK-MODE)\b')
_PATHTOK = re.compile(r'^[`*]*\S+:\d+(?:-\d+)?[`*]*[.:,]?\s*')
_FENCE = re.compile(r'^```[\s\S]*?^```[^\n]*$', re.M)
_MECH = re.compile(r'CONFIRMED[\s\S]*?^\s*(?:[-*]\s+)?\*{0,2}(?:Mechanism|Root cause)\*{0,2}:\*{0,2}\s*(\S.*)', re.M)
_FIXH = re.compile(r'^#{2,4}\s*(?:Fix Applied|Solution|Fix)\b.*$', re.M)
_ROOTH = re.compile(r'^#{2,4}\s*Root causes?\b.*$', re.M)
_FIXI = re.compile(r'(?:^|(?<=\s))Fix(?: applied)?(?: \([^)\n]*\))?:\s*(.+?\.)(?=\s+[A-Z]|\s*$)', re.M)
_HEAD = re.compile(r'^#{1,3}\s*Debug Report:\s*(\S.*)$', re.M)
_SUMM = re.compile(r'<teammate-message\b[^>]*\bsummary="([^"]*)"')
_RPATH = re.compile(r'[A-Za-z]:[/\\][^\s`\'"<>|]*report[^\s`\'"<>|]*\.md', re.I)
_ITEM = re.compile(r'^\s*(?:[-*]|\d+[.)])\s+(.*)')
FIELD_MAX = 600
REPORT_MAX = 20000
# K1 Build+ULT close rule: a debug hands a ULT fix to the Build+ULT stage, the stage runs green, main commits
_BUILD_ULT_NEXT = re.compile(r'(?m)^\s*NEXT:\s*build-ult\b')
_BUILD_ULT_LINE = re.compile(r'(?m)^\s*NEXT:\s*build-ult\b[^\n]*')
# the string flow.json `build_ult.detect.prompt_re` carries (drift-guarded by a test)
_STAGE_PROMPT_RE = re.compile(r'(?m)^\s*WP-BRIEF:[^\n]*WP-BUILD-ULT(?:-\d+)?\.md')
# red report forms with their payload (implement.md): the bare words in `No NOT-MINE and no LINT-TESTSET items.` are green
_STAGE_RED = re.compile(r'NOT-MINE:\s*(?:FAIL|KERNEL|INCONCLUSIVE)\b|\bLINT-TESTSET\s+[A-Z][\w-]*\d[\w-]*\s+[a-z][\w-]+')
_GIT_COMMIT = re.compile(r'(?m)(?:^|[;&|(]\s*)git(?:\s+-[cC]\s+(?:"[^"\n]*"|\'[^\'\n]*\'|\\.|[^\s"\'\\])+)*\s+commit(?![-\w])')
_TASK_NAMED = re.compile(r'\.laiath[/\\]+tasks[/\\]+([^/\\\s`\'",;)]+)')
_TASK_WPLINE = re.compile(r'WP-BRIEF:[^\n]*\.laiath[/\\]+tasks[/\\]+([^/\\\s]+)[/\\]')
BUILD_ULT_CLOSED_BY = 'Build+ULT green, committed'


def _clean(s):
    return re.sub(r'[*`]', '', s or '').strip()


def _join(items):
    """Items as one line: '; ' between them unless an item already ends a sentence."""
    return ' '.join(i if i[-1:] in '.!?;' else i + ';' for i in items if i).rstrip(';')


def _cap(s, n=FIELD_MAX):
    return s if len(s) <= n else s[:n - 1] + '…'


def _section(text, head):
    """(items, is_list) of the first `head` section (fences dropped): its bullets / numbered items, else its first
    long paragraph."""
    m = head.search(text or '')
    if not m:
        return [], False
    body = text[m.end():]
    nxt = re.search(r'^#{2,4}\s', body, re.M)
    body = _FENCE.sub('', body[:nxt.start()] if nxt else body)
    items = []
    for ln in body.splitlines():
        b = _ITEM.match(ln)
        if b and not re.match(r'(?i)root cause:', b.group(1)):
            items.append(b.group(1).strip())
    if items:
        return items, True
    paras = [p.strip() for p in re.split(r'\n\s*\n', body) if p.strip()]
    paras = [p for p in paras if not re.match(r'(?i)root cause:', p)]
    long_ = [p for p in paras if len(p) >= 40]
    para = (long_ or paras or [''])[0]
    return ([' '.join(para.split())] if para else []), False


def _root(text):
    r = _first(_ROOT, text)
    if r:
        return _clean(r)
    m = _MECH.search(text or '')
    if m:
        return _clean(m.group(1))
    # `### Root causes` section; an inline "Fix: ..." tail of an item belongs to the solution
    items, _l = _section(text, _ROOTH)
    return _clean(_join(re.split(r'\s+Fix(?: applied)?(?: \([^)]*\))?:', i, maxsplit=1)[0] for i in items))


def _solution(text, nxt=True):
    items, is_list = _section(text, _FIXH)
    if items:
        return _join(items) if is_list else _clean(items[0])
    inl = [m.group(1).strip() for m in _FIXI.finditer(text or '')]
    if inl:
        return _clean(_join(inl))
    return _first(_NEXT, text) if nxt else ''


_MSG_CACHE = {}


def _messages(path):
    """Report candidates of a transcript, oldest first: assistant text blocks and SendMessage `message` strings
    (an in-process teammate reports to the lead by SendMessage and has no SubagentHandback). Cached per size."""
    if path is None:
        return []
    try:
        key = (str(path), Path(path).stat().st_size)
    except Exception:
        return []
    if key in _MSG_CACHE:
        return _MSG_CACHE[key]
    out = []
    try:
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    d = json.loads(line)
                except Exception:
                    continue
                if d.get('type') != 'assistant':
                    continue
                for b in (d.get('message') or {}).get('content') or []:
                    if not isinstance(b, dict):
                        continue
                    if b.get('type') == 'text' and str(b.get('text') or '').strip():
                        out.append(b['text'].strip())
                    elif b.get('type') == 'tool_use' and b.get('name') == 'SendMessage':
                        msg = (b.get('input') or {}).get('message')
                        if isinstance(msg, str) and msg.strip():
                            out.append(msg.strip())
    except Exception:
        out = []
    if len(_MSG_CACHE) > 64:
        _MSG_CACHE.clear()
    _MSG_CACHE[key] = out
    return out


def _newest(texts, fn):
    for t in reversed(texts):
        v = fn(t)
        if v:
            return v
    return ''


def _report_message(texts, running):
    """The one message a problem row is read from: newest with a heading, else a verdict line, else root/fix content."""
    for pick in (lambda t: _HEAD.search(t), lambda t: _VERD.search(t),
                 lambda t: _root(t) or _solution(t, nxt=False)):
        for t in reversed(texts):
            if pick(t):
                return t
    return texts[-1] if texts and not running else ''


def _tsw_root(text):
    """Evidence of a `TESTSET-WRONG <id> <loc>` line: the rest of the line after the location, else the next item."""
    m = _TSW.search(text or '')
    if not m:
        return ''
    rest = _clean(_PATHTOK.sub('', m.group(1).strip()))
    if len(rest) < 20:
        nxt = [ln for ln in m.group(2).splitlines() if ln.strip()]
        rest = _clean(re.sub(r'^\s*[-*]\s+', '', nxt[0])) if nxt else rest
    return rest


def _task_line(prompt):
    """First line of the prompt's `## Your Task` section (the whole prompt when it has none) that is not a tag line."""
    lines = (prompt or '').splitlines()
    for i, ln in enumerate(lines):
        if ln.strip() == '## Your Task':
            lines = lines[i + 1:]
            break
    return next((ln for ln in lines if ln.strip() and not _TAGLN.match(ln)), '')


def _task_section(prompt):
    """Text after the prompt's `## Your Task` line (the whole prompt when it has none), same rule as `_task_line`."""
    lines = (prompt or '').splitlines()
    for i, ln in enumerate(lines):
        if ln.strip() == '## Your Task':
            return '\n'.join(lines[i + 1:])
    return '\n'.join(lines)


def _case_ids(r, prompt):
    """Case ids of a problem: report Reproduction / TESTSET-WRONG / CANNOT-FIX lines, else the prompt's first line."""
    ids = list(dict.fromkeys(_ID.findall(' '.join(m.group(0) for m in _REPRO.finditer(r or '')))
                             + _VLINE.findall(r or '')))
    if ids:
        return ids
    ln = _task_line(prompt)
    failing = list(dict.fromkeys(_NOTPASS.findall(ln)))  # "V12 INCONCLUSIVE" names the target outright
    if failing:
        return failing
    ctx_ids = set(_ID.findall(' '.join(m.group(0) for m in _PASSED.finditer(ln))))  # "V01/V02 PASS" is context, not the target
    return [i for i in dict.fromkeys(_ID.findall(ln)) if i not in ctx_ids]


def _committed_pass(ctx, ids, t0):
    """True when every id's last committed status is pass, recorded after `t0` (the debug spawn)."""
    if not ids or t0 is None:
        return False
    try:
        rows = {r['id']: r for r in collect.validation_rows(ctx)['committed']['rows']}
    except Exception:
        return False
    return all(i in rows and rows[i]['status'] == 'pass' and (rows[i]['last_run_at'] or 0) > t0 for i in ids)


def _resumed(a, path, now, ended):
    """True for a SendMessage-resumed debug: not ended, it handed back before, its newest transcript entry is not a
    handback (tool calls after the last one), and the transcript is younger than RUNNING_STALE_S, or younger than
    RUNNING_PENDING_TOOL_S while one of its tool calls is still unanswered (as collect.agent_running)."""
    if ended or collect.handback(a) is None or not a.seq or a.seq[-1][1] == 'SubagentHandback' or path is None:
        return False
    m = collect._mtime(path)
    if m is None:
        return False
    age = now - m
    pending = any(tid not in a.results for tid in a.tu)
    return age < collect.RUNNING_STALE_S or (pending and age < collect.RUNNING_PENDING_TOOL_S)


def _stage_green(hb):
    """A Build+ULT stage handback is green: non-empty, no red report form, first line not BLOCKED:/INCOMPLETE:."""
    if not hb or not hb.strip() or _STAGE_RED.search(hb):
        return False
    first = next((ln for ln in hb.splitlines() if ln.strip()), '')
    return not re.match(r'\s*(?:BLOCKED|INCOMPLETE):', first)


def _stage_close_data(ctx):
    """K1 step 8: ([(t0, task_s, t_s)] of finished green Build+ULT stages sorted by t0, sorted times of the MAIN Bash
    calls that finished a `git commit`), computed once per ctx."""
    cache = getattr(ctx, 'cache', None)
    if cache is not None and 'prob_stage_close' in cache:
        return cache['prob_stage_close']
    import flow_state  # lazy: flow_state does not import problems at module level (no cycle)
    agents = ctx.run.agents
    ended = collect.resolve_ended(ctx)
    stages = []
    for sid, s in agents.items():
        if s.type != 'implement' or s.t0 is None:
            continue
        path = collect.agent_path(ctx, sid)
        pr = collect.first_prompt(path)
        if not _STAGE_PROMPT_RE.search(pr) or collect.agent_running(s, path, ctx.now, ended=ended):
            continue
        hb = collect.handback(s)
        if not _stage_green(hb):
            continue
        t_s = next((t for t, n, _i, _m in reversed(s.seq) if n == 'SubagentHandback'), None)
        t_s = t_s if t_s is not None else s.t1
        m = _TASK_WPLINE.search(pr)
        stages.append((s.t0, m.group(1) if m else None, t_s))
    stages.sort(key=lambda x: x[0])
    main = agents.get('MAIN')
    commits = sorted(t for t, cmd, err, pending, _sf, ran in (flow_state._bash_calls(main) if main is not None else [])
                     if t is not None and not err and not pending and ran and _GIT_COMMIT.search(flow_state._cmd_text(cmd)))
    out = (stages, commits)
    if cache is not None:
        cache['prob_stage_close'] = out
    return out


def _build_ult_close_t(ctx, a, prompt):
    """K1: time T_c of the MAIN `git commit` that closes a debug row handed to Build+ULT (None = not closed)."""
    hbs = [(t, (inp or {}).get('message') or '') for t, n, inp, _m in a.seq if n == 'SubagentHandback']
    if not hbs:
        return None
    last_t = hbs[-1][0]
    if last_t is not None and any(e[0] is not None and e[0] > last_t for e in a.seq):
        return None  # a resumed turn is still running or ended without a handback
    hand = [x for x in hbs if _BUILD_ULT_NEXT.search(x[1])]
    if not hand or hand[-1][0] is None:
        return None
    t_h, msg = hand[-1]
    line = _BUILD_ULT_LINE.search(msg).group(0)
    named = set(_TASK_NAMED.findall(line)) or set(_TASK_NAMED.findall(prompt or ''))
    stages, commits = _stage_close_data(ctx)
    for t0, task_s, t_s in stages:
        if t0 <= t_h or t_s is None or not (task_s is None or not named or task_s in named):
            continue
        return next((c for c in commits if c > t_s), None)  # the first qualifying green stage decides
    return None


def _problem(ctx, aid, a, known):
    path = collect.agent_path(ctx, aid)
    prompt = collect.first_prompt(path)
    hb = collect.handback(a)
    ended = collect.resolve_ended(ctx)
    running = collect.agent_running(a, path, ctx.now, ended=ended)
    # one report message R per problem; every content field is read from R only (no cross-message mixing).
    # Known trade-off: a later delta report with no heading/verdict of its own is not merged into the row;
    # it stays in the transcript the report link points to.
    texts = [hb] if hb is not None else _messages(path)
    r = hb if hb is not None else _report_message(texts, running)
    ids = _case_ids(r, prompt)
    if known:
        ids = [i for i in ids if i in known]
    head = _first(_HEAD, r)
    obs = _first(_OBS, r) or (_first(_OBS, prompt) if hb is None else '')
    title = (getattr(a, 'desc', '') or _first(_SUMM, prompt) or _clean(head)).strip()
    if not obs and head and _clean(head) != title:
        obs = _clean(head)  # the report heading names the symptom
    pre = ', '.join(ids)
    impact = obs if not ids or obs.startswith(ids[0]) else pre + (f': {obs}' if obs else '')
    # verdict is run status: the newest message's debug.md verdict word
    verdict = _newest(texts, _verdict)
    closed_by = ''
    close_t = None
    if running:
        state = 'fixing'
    elif _committed_pass(ctx, ids, a.t0) or verdict.lower().startswith('fixed'):
        state = 'fixed'
        if _committed_pass(ctx, ids, a.t0):
            closed_by = f"{', '.join(ids)} PASS at HEAD"
    elif (not ids or not known) and (close_t := _build_ult_close_t(ctx, a, prompt)) is not None:
        state = 'fixed'  # K1: handed to Build+ULT, green stage, then a MAIN git commit
        closed_by = BUILD_ULT_CLOSED_BY
    elif _ENV.search(r or ''):
        state = 'env'
    elif _TOOL.search(r or ''):
        state = 'tool'  # debug obtained a missing tool (debug.md); the case is not proven yet
    else:
        state = 'open'
    solution = _solution(r, nxt=False)
    if not solution or re.match(r'(?i)[\W]*(?:Fix[\W]*)?none\b', solution):
        solution = (_first(_TOOL, r).rstrip('`*') if state == 'tool' else '') or _first(_NEXT, r) or solution
    # a closing message often only names the report file (it is not the report), so fall back to the newest mention
    rpath = ((_RPATH.findall(r) or [''])[-1] or _newest(texts, lambda t: (_RPATH.findall(t) or [''])[-1])
             or (str(path) if path else ''))
    row = dict(id=aid, graph_file=None, agent_id=aid, state=state, cases=ids, title=title, impact=_cap(impact),
               root_cause=_cap(_root(r) or _tsw_root(r)), solution=_cap(solution), verdict=_cap(verdict),
               started_at=a.t0, report=_cap(r, REPORT_MAX), report_path=rpath or None,
               in_debug=running or _resumed(a, path, ctx.now, ended), closed_by=closed_by, probe_named=bool(re.search(r'(?i)\bprobe\b', title + ' ' + r)))
    if close_t is not None:
        row['close_t'] = close_t  # only the Build+ULT close path carries it (read by _debug_last_seen)
    return row



def _problems(ctx):
    run = ctx.run
    if run is None:
        return []
    known = set(collect._testset(ctx.task_dir)) if ctx.task_dir is not None else set()
    dbg = sorted(((a.t0, aid, a) for aid, a in collect.task_agents(ctx).items() if a.type == 'debug' and a.t0 is not None),
                 key=lambda x: (x[0], x[1]))
    return [_problem(ctx, aid, a, known) for _t, aid, a in dbg]


def _graph_paths(ctx):
    """Every debug graph of the task (`debug-graph*.json` in the task dir), plus workspace graphs newer than those (all of them when the task dir has none); oldest first."""
    found = []
    if ctx.task_dir is not None:
        found = [p for p in Path(ctx.task_dir).glob('debug-graph*.json') if p.is_file()]
    newest = max((collect._mtime(p) or 0 for p in found), default=None)
    lj = getattr(ctx.args, 'laiath', None)
    if lj:
        # a running debug may write its graph into the workspace: those newer than every task-dir graph count too
        found += [p for p in Path(lj).glob('.laiath/workspace/*/debug-graph-*.json')
                  if newest is None or (collect._mtime(p) or 0) > newest]
    return sorted(found, key=lambda p: (collect._mtime(p) or 0, str(p)))


def _trunc(s, n=80):
    s = str(s or '')
    return s if len(s) <= n else s[:n - 1] + '…'


# hyp-box label capacity at WH-16 (index.html); a longer sole hypothesis is shown as the row's `what`
_HYP_SHOWN = 30
_CONCL = ('CONFIRMED', 'SUPPORTED', 'REFUTED', 'INCONCLUSIVE', 'FAILED')


def _node(id_, parent, label, tooltip, status, kind, sub=None, cmd=None, conclusion=None, note=None, what=None):
    return dict(id=id_, parent=parent, label=label, tooltip=tooltip, status=status, kind=kind,
                sub=sub or None, cmd=cmd or None, conclusion=conclusion, note=note or None, what=what or None)


def _now(exps):
    """What the debug agent is doing: running / pending / last finished experiment (`exps` in file order)."""
    ident = lambda n: n['id'][4:]
    running = [ident(n) for n in exps if n['status'] == 'running']
    pending = [ident(n) for n in exps if n['status'] == 'pending']
    fin = [n for n in exps if n['status'] in ('done', 'failed')]
    last = ident(fin[-1]) if fin else None
    if running:
        r = [n for n in exps if n['status'] == 'running'][0]
        text = f"running {ident(r)}: {r.get('what') or r['cmd'] or ''}"
    elif pending:
        text = f"waiting: {len(pending)} pending ({', '.join(pending)})"
    elif last:
        n = fin[-1]
        text = f"last: {last} {n['conclusion'] or n['note'] or n['status']}"
    else:
        text = 'no experiments'
    return dict(running=running, pending=pending, last=last, text=text)


def _one_graph(ctx, p):
    """Parse one graph file -> dict(path, bug, nodes, ids) or None (warning added)."""
    try:
        # a graph written by a Windows tool in the ANSI code page must not hide the whole tree: decode leniently
        with open(p, 'r', encoding='utf-8', errors='replace') as f:
            d = json.load(f)
        if not isinstance(d, dict):
            raise ValueError('not an object')
        bug = str(d.get('bug') or '')
        pids = d.get('problem_ids')
        pids = [str(x) for x in pids if isinstance(x, (str, int))] if isinstance(pids, list) else []
        exps = [e for e in (d.get('experiments') or []) if isinstance(e, dict)]
        nodes = [_node('bug', None, _trunc(bug) or 'bug', bug, '', 'bug',
                       sub=' '.join(x for x in [str(d.get('branch') or '')] + pids if x))]
        hyps = {}
        exp_nodes = []
        titles = {}
        for i, e in enumerate(exps):
            h = str(e.get('hypothesis') or '').strip() or '(no hypothesis)'
            if h not in hyps:
                hyps[h] = dict(id=f'hyp:{len(hyps)}', kids=[], covers=[])
                for c in (e.get('covers') or []) if isinstance(e.get('covers'), list) else []:
                    hyps[h]['covers'].append(str(c))
            else:
                for c in (e.get('covers') or []) if isinstance(e.get('covers'), list) else []:
                    if str(c) not in hyps[h]['covers']:
                        hyps[h]['covers'].append(str(c))
            eid = str(e.get('id') or f'exp{i}')
            tip = chr(10).join(f'{k}: {e[k]}' for k in ('hypothesis', 'title', 'command', 'conclusion', 'failure_reason')
                            if e.get(k))
            concl = str(e.get('conclusion') or '').strip()
            word = concl.split(None, 1)[0] if concl else ''
            cw = word.rstrip(':,.;').upper()
            if cw in _CONCL:
                note = concl[len(word):].lstrip(' :-	')
            else:
                cw, note = None, concl
            note = note or str(e.get('failure_reason') or '')
            label = eid + (f" {e['technique']}" if e.get('technique') else '')
            sub = ' · '.join(str(e[k]) for k in ('technique', 'layer') if e.get(k))
            st = str(e.get('status') or 'pending')
            cmd = str(e.get('command') or '')
            en = _node(f'exp:{eid}', hyps[h]['id'], label, tip, st, 'experiment', sub=sub, cmd=cmd[:60],
                       conclusion=cw, note=note[:80] if note else None)
            hyps[h]['kids'].append(en)
            titles[id(en)] = e.get('title')
            exp_nodes.append(en)
        for h, hd in hyps.items():
            for k in hd['kids']:
                t = titles.get(id(k))
                if isinstance(t, str) and t.strip():
                    k['what'] = _trunc(t.strip())
                elif len(hd['kids']) == 1 and h != '(no hypothesis)' and len(h) > _HYP_SHOWN:
                    k['what'] = _trunc(h)
                else:
                    k['what'] = k['cmd'] or None
            kc = [k['conclusion'] for k in hd['kids']]
            if 'CONFIRMED' in kc:
                hs = 'confirmed'
            elif ([c for c in kc if c in ('SUPPORTED', 'REFUTED')][-1:] == ['REFUTED']
                  and all(k['status'] in ('done', 'failed') for k in hd['kids'])):
                hs = 'refuted'  # the last SUPPORTED/REFUTED kid in graph order decides
            else:
                hs = 'open'
            nodes.append(_node(hd['id'], 'bug', _trunc(h), h, hs, 'hypothesis', sub=' '.join(hd['covers'])))
            nodes.extend(hd['kids'])
        now = _now(exp_nodes)
        ids = set(_ID.findall(bug + ' ' + ' '.join(str(e.get('command') or '') for e in (d.get('experiments') or [])
                                                    if isinstance(e, dict))))
        return dict(path=str(p), bug=bug, nodes=nodes, ids=ids, mtime=collect._mtime(p) or 0, problem_ids=pids, now=now)
    except Exception as ex:
        ctx.warnings.append(f'debug_graph: {type(ex).__name__}: {ex}')
        return None


class _Ev(str):
    """Evidence kind (`write` / `task_line` / `report`) that also carries its strength (`.strong`)."""
    strong = False


def _evidence(ctx, gs, probs):
    """Per problem index: {graph index: evidence kind}, first match in the order `write` (a successful Write / Edit /
    MultiEdit of the graph file in the problem's own agent), `task_line` (the debug's task line names the graph),
    `report` (its report names the graph). STRONG = `write`, `task_line`, or a report whose WAITING ON EXPERIMENT line
    cites the graph; a report that cites it only elsewhere is WEAK (`_holders`). A case overlap is never evidence."""
    import flow_state
    agents = ctx.run.agents if ctx.run is not None else {}
    out = []
    for p in probs:
        aid = p.get('agent_id')
        ev = {}
        out.append(ev)
        if not aid or not gs:
            continue
        a = agents.get(aid)
        wr = []
        if a is not None:
            for tid, (name, inp) in a.tu.items():
                if name not in ('Write', 'Edit', 'MultiEdit'):
                    continue
                res = a.results.get(tid)
                if res and not (res[0] or flow_state._never_ran(a, tid, res)):
                    wr.append((inp or {}).get('file_path'))
        tl = _task_line(collect.first_prompt(collect.agent_path(ctx, aid)))
        rep = p.get('report') or ''
        w = _WAIT.search(rep)
        for k, g in enumerate(gs):
            path = g['path']
            if any(_cites(f, path) for f in wr if isinstance(f, str)):
                kind, strong = 'write', True
            elif _cites(tl, path):
                kind, strong = 'task_line', True
            elif _cites(rep, path):
                kind, strong = 'report', bool(w and _cites(w.group(0), path))
            else:
                continue
            ev[k] = _Ev(kind)
            ev[k].strong = strong
        if any(e == 'write' for e in ev.values()):
            for e in ev.values():  # a debug that wrote a graph names other graphs only as context (HG-019)
                if e != 'write':
                    e.strong = False
    return out


def _holders(ev, k):
    """Problem indexes holding graph k: those with strong evidence; only when none is strong, those with weak evidence."""
    held = [i for i, d in enumerate(ev) if k in d]
    return [i for i in held if ev[i][k].strong] or held


def _assign(graphs, probs, ev):
    """Map each graph to a problem index: the holders of the graph (`_holders` of the `_evidence` table); among them the
    one whose cases overlap the graph's `problem_ids` most, ties to the latest; a holder with no cases yet (a running
    resume-debug) counts as a full overlap. No holder -> None (never a guess by case overlap or position)."""
    out = []
    for k, g in enumerate(graphs):
        cand = _holders(ev, k)
        if not cand:
            out.append(None)
            continue
        pids = set(g['problem_ids'] or [])
        out.append(max(cand, key=lambda i: (len(pids & set(probs[i]['cases'])) if probs[i]['cases'] else len(pids), i)))
    return out


def _handback_t(a):
    """Time of the agent's last SubagentHandback, else its last activity (None when unknown)."""
    if a is None:
        return None
    ts = [t for t, n, _i, _m in a.seq if n == 'SubagentHandback' and t is not None]
    return ts[-1] if ts else getattr(a, 't1', None)


_GREF = re.compile(r'''([^\s`'"<>|()\[\]]*?)(debug-graph[\w.-]*?\.json)''', re.I)
_WAIT = re.compile(r'WAITING ON EXPERIMENT\s+\S+[^\n]*')


@functools.lru_cache(maxsize=1024)
def _grefs(text):
    """(file name, last directory part or '') of every graph reference in `text`, in order; cached: the same prompt or
    report is tested against every graph."""
    out = []
    for m in _GREF.finditer(text):
        pre = re.sub(r'/+', '/', m.group(1).replace('\\', '/')).rstrip('/').lower()
        out.append((m.group(2).lower(), pre.split('/')[-1] if pre else ''))
    return tuple(out)


def _cites(text, gpath):
    """True when `text` names the graph file `gpath`: same file name, and a directory part (if any) that ends in the
    graph's own directory (any drive / container prefix: G:/..., /work/laiath/..., repo-relative)."""
    gp = Path(gpath)
    name, par = gp.name.lower(), gp.parent.name.lower()
    return any(n == name and (not last or last == par) for n, last in _grefs(text or ''))


def _cites_any(text):
    return bool(_grefs(text or ''))


def _exp_named(text, eid):
    return bool(eid) and re.search(r'(?<![\w-])' + re.escape(eid) + r'(?![\w-])', text or '') is not None


def _episode(ctx, gs, probs, owners, ev):
    """Per graph: (member problem indexes, linked runner agent ids). The members of a graph's episode are its evidence
    holders (`_holders`: a debug that wrote the graph, whose task line cites it (`resume-debug <graph>`), or whose report
    cites it); a debug with no evidence for a graph is not a member. A runner belongs to it when its prompt cites the
    graph file, else (prompt citing no graph) names an experiment id only this graph has."""
    mem = [sorted(_holders(ev, k)) for k in range(len(gs))]
    exp_ids = [{n['id'][4:] for n in g['nodes'] if n['kind'] == 'experiment'} for g in gs]
    runs = [[] for _ in gs]
    agents = ctx.run.agents if ctx.run is not None else {}
    for aid, a in agents.items():
        if a.type != 'runner':
            continue
        prompt = collect.first_prompt(collect.agent_path(ctx, aid))
        for k, g in enumerate(gs):
            if _cites(prompt, g['path']):
                runs[k].append(aid)
            elif not _cites_any(prompt):
                uniq = exp_ids[k] - set().union(*(e for j, e in enumerate(exp_ids) if j != k))
                if any(_exp_named(prompt, e) for e in uniq):
                    runs[k].append(aid)
    return mem, runs


def _graphs(ctx, probs):
    paths = _graph_paths(ctx)
    gs = [g for g in (_one_graph(ctx, p) for p in paths) if g is not None]
    ev = _evidence(ctx, gs, probs)
    owners = _assign(gs, probs, ev)
    mem, runs = _episode(ctx, gs, probs, owners, ev) if gs else ([], [])
    ended = collect.resolve_ended(ctx)
    agents = ctx.run.agents if ctx.run is not None else {}
    for k, g in enumerate(gs):
        # one debug episode per graph: debug -> WAITING ON EXPERIMENT -> runner -> resume-debug ... until it stops
        # handing off; it is live while any member debug or linked runner runs, or while its newest debug is waiting
        o = owners[k]
        g['problem_index'], g['members'] = o, mem[k]
        g['problem'] = probs[o]['agent_id'] if o is not None else None
        g['evidence'] = str(ev[o][k]) if o is not None else None
        by = None
        if not ended:
            dbg = [probs[i]['agent_id'] for i in mem[k] if probs[i]['state'] == 'fixing']
            rn = [r for r in runs[k] if collect.agent_running(agents[r], collect.agent_path(ctx, r), ctx.now, ended=ended)]
            if dbg:
                by = 'debug ' + ', '.join(dbg)
            elif rn:
                by = 'runner ' + ', '.join(rn)
            elif o is not None and probs[o]['state'] != 'fixed':
                w = _WAIT.search(probs[o].get('report') or '')
                hb_t = _handback_t(agents.get(probs[o]['agent_id']))
                # a linked runner started after that handback and since ended: the wait is over (HG-019)
                served = hb_t is not None and any((getattr(agents[r], 't0', None) or 0) > hb_t for r in runs[k])
                if w and _cites(w.group(0), g['path']) and not served:
                    by = 'waiting: ' + _trunc(w.group(0).split(' — ')[0].split(' - ')[0], 60)
        g['live'], g['live_by'] = by is not None, by
        if g['live']:
            for i in g['members']:
                probs[i]['in_debug'] = True
    for i, p in enumerate(probs):
        mine = [k for k, g in enumerate(gs) if i in g['members']]
        p['graph'] = mine[-1] if mine else None
        p['graph_ids'] = sorted(gs[mine[-1]]['ids']) if mine else []
        p['graph_evidence'] = str(ev[i][p['graph']]) if p['graph'] is not None and p['graph'] in ev[i] else None
    out = []
    for g in gs:
        out.append({k: g[k] for k in ('path', 'bug', 'nodes', 'problem', 'live', 'live_by', 'problem_ids', 'now', 'evidence')})
    return out


SCOPE_MAX_CALLS = 60


def _scope_row(kind, impact, t0=None, title=None):
    return dict(id=kind, graph_file=None, agent_id=None, state='open', cases=[], title=title or kind, kind=kind, impact=impact, root_cause='', solution='',
                verdict='', started_at=t0, report='', report_path=None, graph=None)


def _feature_graph_problems(ctx):
    """feature-graph-lint row: one row when the graph's lint has an error-level entry."""
    doc = collect._feature_graph_doc(ctx)
    if not doc.get('present'):
        return []
    errs = [x for x in doc.get('lint') or [] if x.get('level') == 'error']
    if not errs:
        return []
    row = _scope_row('feature-graph-lint', 'feature graph lint: %d error(s), first %s %s: %s' % (
        len(errs), errs[0].get('rule'), errs[0].get('id'), errs[0].get('msg')))
    row['solution'] = 'python .laiath/scripts/feature_graph.py lint <task>'
    return [row]


def _created_before_scope_stage(td, ctx=None):
    return collect._scope_validate(ctx).created_before_scope_stage(td)


def _scope_problems(ctx):
    """scope-missing-at-plan / scope-legacy / scope-revised-after-plan / scope-over-budget rows."""
    td = ctx.task_dir
    if td is None:
        return []
    collect._flow_res(ctx)
    acts = ctx.cache.get('flow_acts') or {}
    plan_t = min((x['t'] for x in acts.get('plan', []) if x.get('t') is not None), default=None)
    sv = collect._scope_validate(ctx)
    sc = sv.load_scope(td)
    out = []
    try:
        import task_types
        light = task_types.task_type(td) in ('feature-lite', 'debug')  # lite types have no scope stage
    except Exception:
        light = False
    if plan_t is not None:
        if sc is None and _created_before_scope_stage(td, ctx):
            row = _scope_row('scope-legacy', 'task created before the scope stage existed: no scope/scope.json expected', plan_t)
            row['state'] = 'info'
            out.append(row)
        elif sc is None or sc.get('schema') not in getattr(sv, 'SCHEMA_IDS', ('laiath.scope/v1',)):
            if not light:
                out.append(_scope_row('scope-missing-at-plan', f'{Path(td).name}: a plan agent ran with no valid scope/scope.json (gate bypassed)', plan_t))
        else:
            bad = sv.validate(td)
            if bad:
                out.append(_scope_row('scope-invalid', f'{Path(td).name}: scope.json fails {bad[0][0]}: {bad[0][1]}', plan_t,
                                      title=f'scope-invalid: {bad[0][0]} ({Path(td).name})'))
    if sc is not None and plan_t is not None:
        rev = sc.get('revision') or 1
        if rev > 1 and (collect._mtime(sv.scope_path(td)) or 0) > plan_t:
            out.append(_scope_row('scope-revised-after-plan', f'scope.json revision {rev} written after the first plan spawn', plan_t))
    calls = sum(sum(x['agent'].tools.values()) for x in acts.get('scope', [])
                if x.get('agent') is not None and not collect.is_main(x['agent']))
    if calls > SCOPE_MAX_CALLS:
        out.append(_scope_row('scope-over-budget', f'scope agent used {calls} tool calls (> {SCOPE_MAX_CALLS})'))
    return out


def _gguf_problems(ctx):
    """gguf-scope-held (info) / gguf-uncited / gguf-analysis-stale rows. Display only."""
    td = ctx.task_dir
    if td is None:
        return []
    sv = collect._scope_validate(ctx)
    name = Path(td).name
    out = []
    required = sv.gguf_stage_required(td)
    if required and sv.gguf_analysis_findings(td):
        row = _scope_row('gguf-scope-held', f'{name}: scope is held until gguf-analysis.md is complete; '
                         f'dispatch plan with `GGUF-ANALYSIS: .laiath/tasks/{name}`')
        row['state'] = 'info'
        out.append(row)
    sc = sv.load_scope(td)
    if required and sc is not None and sc.get('gguf_analysis') != sv.GGUF_ANALYSIS_FILE:
        out.append(_scope_row('gguf-uncited', f'{name}: scope.json does not cite gguf_analysis: "{sv.GGUF_ANALYSIS_FILE}"'))
    collect._flow_res(ctx)
    acts = [x for x in (ctx.cache.get('flow_acts') or {}).get('scope', []) if x.get('t') is not None]
    if acts:
        last = max(acts, key=lambda x: x.get('t_end') or x['t'])
        text = last.get('hb') or (collect.last_text(last['path']) if last.get('path') else '') or ''
        if 'GGUF-ANALYSIS-STALE' in text:
            row = _scope_row('gguf-analysis-stale', f'{name}: the scope agent stopped on a stale gguf-analysis.md', last['t'])
            row['solution'] = (f'delete gguf-analysis.md in .laiath/tasks/{name}, then re-run the '
                               f'`GGUF-ANALYSIS: .laiath/tasks/{name}` plan spawn, then re-run scope')
            out.append(row)
    return out


def _probe_ok(ctx, t0):
    """True when <task>/probe.json has every check ok and was written after `t0`."""
    if ctx.task_dir is None or t0 is None:
        return False
    try:
        d = json.loads((Path(ctx.task_dir) / 'probe.json').read_text(encoding='utf-8'))
        checks = d.get('checks') or []
        ts = collect._its(d.get('ts'))
    except Exception:
        return False
    return bool(checks) and all(c.get('ok') is True for c in checks) and ts is not None and ts > t0


def _close_by_validation(ctx, probs):
    """An issue whose cases all PASS at HEAD (or whose probe is OK) is closed, whatever its debug graph says."""
    known = set(collect._testset(ctx.task_dir)) if ctx.task_dir is not None else set()
    for p in probs:
        if p['state'] not in ('open', 'env', 'tool') or p.get('agent_id') is None or p['cases']:
            continue
        ids = [i for i in p.get('graph_ids') or [] if i in known]
        p['cases'] = ids
        if _committed_pass(ctx, ids, p['started_at']):
            p['state'], p['closed_by'] = 'fixed', f"{', '.join(ids)} PASS at HEAD"
        elif p.get('probe_named') and _probe_ok(ctx, p['started_at']):
            p['state'], p['closed_by'] = 'fixed', 'probe OK'


_PLAN_KINDS = ('scope-legacy', 'scope-missing-at-plan', 'scope-invalid')


def _first_pass_times(ctx):
    """case -> sorted epochs of its non-at_base PASS records (validation-runs + validation-pending-history)."""
    out = {}
    td = ctx.task_dir
    if td is None:
        return out
    for name in ('validation-runs.jsonl', 'validation-pending-history.jsonl'):
        for r in collect._rjsonl(Path(td) / name):
            t = collect._its(r.get('timestamp'))
            if r.get('case') is not None and r.get('outcome') == 'PASS' and not r.get('at_base') and t is not None:
                out.setdefault(str(r['case']), []).append(t)
    return {c: sorted(v) for c, v in out.items()}


def _debug_last_seen(p, a, passes):
    """K1: max of the last segment start (else t0), the last segment end and, for a PASS-at-HEAD close, close_t."""
    seg = (getattr(a, 'segments', None) or [None])[-1]
    vals = [seg[0] if seg and seg[0] is not None else a.t0]
    if seg and len(seg) > 1:
        vals.append(seg[1])
    if p.get('close_t') is not None:
        vals.append(p['close_t'])
    if str(p.get('closed_by') or '').endswith('PASS at HEAD'):
        closes = []
        for cid in p.get('cases') or []:
            first = next((t for t in passes().get(str(cid), []) if a.t0 is not None and t > a.t0), None)
            if first is not None:
                closes.append(first)
        if closes and len(closes) == len(p.get('cases') or []):
            vals.append(max(closes))
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None


def _scope_acts(ctx):
    return [x for x in ((ctx.cache.get('flow_acts') or {}).get('scope') or [])]


def _last_seen(ctx, p, agents, passes):
    kind = p.get('kind')
    if p.get('agent_id') is not None and kind is None:
        a = agents.get(p['agent_id'])
        v = _debug_last_seen(p, a, passes) if a is not None else None
    elif kind in _PLAN_KINDS or kind in ('scope-revised-after-plan', 'gguf-analysis-stale', 'hang-no-capture'):
        v = p.get('started_at')
    elif kind == 'scope-over-budget':
        ts = [x.get('t_end') if x.get('t_end') is not None else x.get('t') for x in _scope_acts(ctx)]
        ts = [t for t in ts if t is not None]
        v = max(ts) if ts else None
    elif kind == 'gguf-scope-held':
        v = collect._mtime(Path(ctx.task_dir) / collect._scope_validate(ctx).GGUF_ANALYSIS_FILE)
    elif kind == 'gguf-uncited':
        v = collect._mtime(collect._scope_validate(ctx).scope_path(ctx.task_dir))
    else:
        v = None
    s = p.get('started_at')
    return max(v, s) if v is not None and s is not None else v


def _seen_t(ctx, p, last_seen):
    """K2: the time the row first became observable, from a source later data cannot move."""
    kind = p.get('kind')
    if p.get('agent_id') is not None and kind is None:
        return p.get('started_at')
    if kind in _PLAN_KINDS or kind == 'gguf-analysis-stale':
        return p.get('started_at')
    if kind == 'scope-revised-after-plan':
        plan_t = p.get('started_at')
        ts = [x['t'] for x in _scope_acts(ctx) if x.get('t') is not None and plan_t is not None and x['t'] > plan_t]
        return min(ts) if ts else collect._mtime(collect._scope_validate(ctx).scope_path(ctx.task_dir))
    if kind == 'scope-over-budget':
        seen, calls = set(), []
        for x in _scope_acts(ctx):
            ag = x.get('agent')
            if ag is None or collect.is_main(ag) or id(ag) in seen:
                continue
            seen.add(id(ag))
            calls += [e[0] for e in ag.seq if e[0] is not None]
        calls.sort()
        return calls[SCOPE_MAX_CALLS] if len(calls) > SCOPE_MAX_CALLS else last_seen
    if kind in ('gguf-scope-held', 'gguf-uncited'):
        return last_seen
    return None


def _stamp(ctx, probs):
    """Add `last_seen` (K1) and `ordinal` (K2) to every row, in place. Reads no transcript."""
    agents = dict(getattr(ctx.run, 'agents', None) or {})
    cache = {}

    def passes():
        if 'p' not in cache:
            cache['p'] = _first_pass_times(ctx)
        return cache['p']

    seen = {}
    for i, p in enumerate(probs):
        try:
            p['last_seen'] = _last_seen(ctx, p, agents, passes)
        except Exception as e:
            ctx.warnings.append(f'problems last_seen: {type(e).__name__}: {e}')
            p['last_seen'] = None
        try:
            seen[i] = _seen_t(ctx, p, p['last_seen'])
        except Exception as e:
            ctx.warnings.append(f'problems seen_t: {type(e).__name__}: {e}')
            seen[i] = None
    order = sorted(range(len(probs)), key=lambda i: (seen[i] is None, seen[i] or 0, str(probs[i].get('id'))))
    for rank, i in enumerate(order, 1):
        probs[i]['ordinal'] = rank
    return probs


def newest_first(rows):
    """A new list: newest `last_seen` first; tie -> later started_at, then id; rows with no `last_seen` last, by id."""
    return sorted(rows, key=lambda r: (r.get('last_seen') is None, -(r.get('last_seen') or 0),
                                       -(r.get('started_at') or 0), str(r.get('id'))))


_CAP_LINE = re.compile(r'\[validation_status\] (?:CAPTURE|STUCK) .*')
_CAP_TIMEOUT = 'timeout-no-stuck-evidence'


def _call_text(inp):
    """All string values of a tool input, '/'-separated, one per line."""
    out = []

    def walk(o):
        if isinstance(o, str):
            out.append(o.replace('\\', '/'))
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, (list, tuple)):
            for v in o:
                walk(v)
    walk(inp)
    return '\n'.join(out)


def _cap_root(d):
    """Capture root basename of a capture/evidence dir: its first path component ending `-capture`, else the basename."""
    parts = [x for x in str(d or '').replace('\\', '/').split('/') if x]
    for x in parts:
        if x.endswith('-capture'):
            return x
    return parts[-1] if parts else ''


def _capture_records(td):
    """Run records of runs + pending as (epoch, record), those with a parsable `timestamp` only."""
    out = []
    for name in ('validation-runs.jsonl', 'validation-pending.jsonl'):
        for r in collect._rjsonl(Path(td) / name):
            t = collect._its(r.get('timestamp'))
            if t is not None and r.get('case'):
                out.append((t, r))
    return out


def _handed(rec):
    """Evidence names of a record when it is a handed case (stuck / ok capture / timeout without stuck evidence), else None."""
    caps = [c for c in (rec.get('capture') or []) if isinstance(c, dict)]
    stuck = rec.get('stuck') if isinstance(rec.get('stuck'), dict) else None
    reason = str(rec.get('inconclusive_reason') or '')
    if not (stuck or any(c.get('status') == 'ok' for c in caps) or reason.startswith(_CAP_TIMEOUT)):
        return None
    names = {_cap_root(c.get('dir')) for c in caps if c.get('dir')}
    if stuck:
        names |= {_cap_root(d) for d in (stuck.get('captures') or []) if d and d != '-'}
    art = str(rec.get('artifact') or '').replace('\\', '/').rsplit('/', 1)[-1]
    stem = art[:-4] if art.endswith('.log') else art
    if stem:
        names |= {f'{stem}-liveness.jsonl', f'{stem}-capture'}
    return {n for n in names if n}


def _capture_miss_problems(ctx):
    """`live-capture-miss` rows (plan K11): a debug unit handed a hang/timeout/stuck case that neither named its
    capture evidence nor ran proc_snapshot (D70); a runner unit whose report omits the CAPTURE/STUCK lines its run printed
    (D71). A running unit is never flagged. Display only."""
    td = ctx.task_dir
    if td is None:
        return []
    import live_evidence
    ended = collect.resolve_ended(ctx)
    recs = _capture_records(td)
    try:
        cap_rows = live_evidence.capture_rows(td, True)
    except Exception:
        cap_rows = []
    try:
        used = [r for r in live_evidence.call_rows(collect.skill_units(ctx), td) if live_evidence.is_use(r)]
    except Exception:
        used = []
    out = []
    for aid, key, obj, _t_min in collect.skill_units(ctx):
        typ = getattr(obj, 'type', None)
        if typ not in ('debug', 'runner') or aid == 'MAIN':
            continue
        path = collect.agent_path(ctx, aid)
        if collect.agent_running(obj, path, ctx.now, ended=ended):
            continue
        t0 = obj.t0
        if typ == 'debug':
            report = (collect.handback(obj) or '') + '\n' + (
                collect.last_text_between(path, t0 if t0 is not None else 0, getattr(obj, 'w_end', None)) or '')
            if _WAIT.search(report):  # the capture was handed to runner as an experiment
                continue
            prompt = obj.prompt if isinstance(obj, collect.Segment) else collect.first_prompt(path)
            earlier = [c for c in (getattr(obj.base, 'seq', ()) or ()) if t0 is not None and c[0] is not None and c[0] < t0]                 if isinstance(obj, collect.Segment) else []  # calls of the same agent's earlier segments (D41)
            cases = _debug_misses(obj, t0, recs, cap_rows, prompt, earlier, used=[r for r in used if r['aid'] == aid])
            if cases:
                out.append(_miss_row(key, aid, t0, cases, 'a debug item was handed a hang/timeout/stuck case and neither '
                                     'read its capture evidence nor ran proc_snapshot.py', 'no-capture-use'))
        else:
            if _runner_omits(obj, collect.last_text_between(path, t0 if t0 is not None else 0, getattr(obj, 'w_end', None))):
                out.append(_miss_row(key, aid, t0, [], 'a runner FAIL report omits the CAPTURE/STUCK lines its run printed',
                                     'report-omits'))
    return out


_TIMEOUT_LINE = re.compile(r'^\[validation_status\] (?:TIMEOUT after|TIMEOUT-SIGNAL)(?= |$)', re.M)
_NOCAP_MIN = 60.0


def _nocap_min():
    """Minutes a hang signal must be old before a capture-less case is flagged: env `LAIATH_MONITOR_NOCAP_MIN`, else 60."""
    try:
        v = float(os.environ.get('LAIATH_MONITOR_NOCAP_MIN', ''))
    except ValueError:
        return _NOCAP_MIN
    return v if v >= 0 else _NOCAP_MIN


def _hang_signals(td):
    """case -> earliest hang-signal time: a run record with `stuck` or an `inconclusive_reason` starting
    `timeout-no-stuck-evidence`, or a `[validation_status] TIMEOUT after` / `TIMEOUT-SIGNAL` line in `runs/<case>-*.log` (log mtime)."""
    import live_evidence
    sig = {}

    def note(case, t):
        if case and t is not None and t < sig.get(case, t + 1):
            sig[case] = t
    for t, r in _capture_records(td):
        if isinstance(r.get('stuck'), dict) or str(r.get('inconclusive_reason') or '').startswith(_CAP_TIMEOUT):
            note(r['case'], t)
    for lp in sorted((Path(td) / 'runs').glob('*.log')):
        prefix = lp.name.split('-', 1)[0]
        if prefix in ('probe', 'job', 'exp'):
            continue
        try:
            text, mt = live_evidence._tail(lp)
        except Exception:
            continue
        if _TIMEOUT_LINE.search(text):
            note(prefix, mt)
    return sig


def _hang_nocap_problems(ctx):
    """`hang-no-capture:<case>` rows (plan 16.6, D35): a case with a hang signal at least `LAIATH_MONITOR_NOCAP_MIN`
    minutes old (default 60) and no capture row with status ok (a `partial` / `failed` capture, e.g. proc-only
    `attach-failed/...`, does not count: the row shows its reason tokens). A later PASS record of the case ends the hang. Display only."""
    td = ctx.task_dir
    if td is None:
        return []
    import live_evidence
    sig = _hang_signals(td)
    if not sig:
        return []
    limit = _nocap_min() * 60
    rows = live_evidence.capture_rows(td, False, graph_paths=_graph_paths(ctx),
                                      map_path=lambda p: collect.map_path(p, ctx.path_map))
    passed = {}
    for t, r in _capture_records(td):
        if r.get('outcome') == 'PASS':
            passed[r['case']] = max(t, passed.get(r['case'], t))
    out = []
    for case, t_sig in sorted(sig.items()):
        if ctx.now - t_sig < limit or passed.get(case, t_sig) > t_sig:
            continue
        caps = [r for r in rows if r.get('type') == 'capture' and r.get('case') == case]
        if any(r.get('status') == 'ok' for r in caps):
            continue
        reasons = list(dict.fromkeys(str(r['reason']) for r in caps if r.get('reason') and r['reason'] != '-'))
        why = ('no capture with status ok: ' + ', '.join(reasons)) if reasons else (
            'no capture with status ok' if caps else 'no capture row')
        r = _scope_row('hang-no-capture', f'{case}: hang signal {int((ctx.now - t_sig) // 60)} min old, {why}', t_sig,
                       title=f'hang-no-capture {case}' + (f': {", ".join(reasons)}' if reasons else ''))
        r.update(id=f'hang-no-capture:{case}', cases=[case])
        out.append(r)
    return out


def _moment_missing_problems(ctx):
    """`moment-missing:<case>` rows (plan 17.6, D43): a case whose `CAPTURE kind=moment` rows (run logs, exec logs,
    graph raw logs) are failed / partial / unknown and none is ok, with the stated reason. Distinct from
    `hang-no-capture`; a later PASS record of the case ends it. Display only."""
    td = ctx.task_dir
    if td is None:
        return []
    import live_evidence
    rows = live_evidence.capture_rows(td, False, graph_paths=_graph_paths(ctx),
                                      map_path=lambda p: collect.map_path(p, ctx.path_map))
    moments = [r for r in rows if r.get('type') == 'capture' and r.get('kind') == 'moment' and r.get('case')]
    passed = {}
    for t, r in _capture_records(td):
        if r.get('outcome') == 'PASS':
            passed[r['case']] = max(t, passed.get(r['case'], t))
    out = []
    for case in dict.fromkeys(r['case'] for r in moments):
        mine = [r for r in moments if r['case'] == case]
        bad = [r for r in mine if r.get('status') in ('failed', 'partial', 'unknown')]
        t_row = max((collect._its(r.get('t')) or 0 for r in bad), default=0)
        if not bad or any(r.get('status') == 'ok' for r in mine) or passed.get(case, 0) > t_row:
            continue
        reasons = list(dict.fromkeys(str(r['reason']) for r in bad if r.get('reason') and r['reason'] != '-'))
        why = ', '.join(reasons) or 'no reason stated'
        r = _scope_row('moment-missing', f'{case}: no ok kind=moment dump ({bad[0].get("status")}): {why}', t_row or None,
                       title=f'moment-missing {case} {why}')
        r.update(id=f'moment-missing:{case}', cases=[case])
        out.append(r)
    return out


def _miss_row(key, aid, t0, cases, impact, cause=None):
    r = _scope_row('live-capture-miss', impact, t0, title=f'live-capture-miss {key}')
    r.update(id=f'live-capture-miss:{key}', agent_id=aid, cases=list(cases), cause=cause)
    return r


def _debug_misses(obj, t0, recs, cap_rows, prompt, earlier=(), used=None):
    """Handed case ids of a closed debug unit with no evidence read and no live-capture use. `prompt` is the unit's
    dispatch text (a Segment's own prompt, else the agent's first prompt: a whole agent carries no `prompt`).
    `earlier` = the calls of the same agent id in segments before this one: they credit the case like its own calls.
    `used` = the use rows (`live_evidence.is_use`) of this unit's agent id: one at or before the unit's window end
    (`w_end`, None = no bound) credits every case of the unit (C-MISSCREDIT)."""
    calls = list(earlier or ()) + list(getattr(obj, 'seq', ()) or ())
    w_end = getattr(obj, 'w_end', None)
    if t0 is None or any(w_end is None or r.get('t') is None or r['t'] <= w_end for r in (used or ())):
        return []
    text = '\n'.join(_call_text(i) for _t, _n, i, _m in calls)
    miss = []
    for cid in dict.fromkeys(_ID.findall(_task_section(prompt))):
        mine = [(t, r) for t, r in recs if r.get('case') == cid and t <= t0]
        newest_t, names = None, None
        if mine:
            newest_t, rec = max(mine, key=lambda x: x[0])
            names = _handed(rec)
        for row in cap_rows:  # job-lost run: a CAPTURE/STUCK log line no record carries
            rt = collect._its(row.get('t'))
            if row.get('source') == 'log' and row.get('case') == cid and rt is not None and rt <= t0 \
                    and (newest_t is None or rt > newest_t) and (row.get('type') == 'stuck' or row.get('status') == 'ok'):
                names = (names or set()) | ({_cap_root(row['dir'])} if row.get('dir') and row['dir'] != '-' else set())
        if names is not None and not any(n in text for n in names):
            miss.append(cid)
    return miss


def _runner_omits(obj, report):
    """True when a CAPTURE/STUCK line printed in a Bash result of the unit is not in its report (handback or last text)."""
    hay = (collect.handback(obj) or '') + '\n' + (report or '')
    for tid, (name, _inp) in (getattr(obj, 'tu', {}) or {}).items():
        res = (getattr(obj, 'results', {}) or {}).get(tid)
        if name != 'Bash' or not res:
            continue
        for m in _CAP_LINE.finditer(str(res[1])):
            if m.group(0).strip() not in hay:
                return True
    return False


def compute(ctx):
    try:
        probs = _problems(ctx)
    except Exception as e:
        ctx.warnings.append(f'problems: {type(e).__name__}: {e}')
        probs = []
    live_any = any(p['state'] == 'fixing' for p in probs)
    try:
        gs = _graphs(ctx, probs)
    except Exception as e:
        ctx.warnings.append(f'debug_graph: {type(e).__name__}: {e}')
        gs = []
    try:
        _close_by_validation(ctx, probs)
    except Exception as e:
        ctx.warnings.append(f'problems close: {type(e).__name__}: {e}')
    g = dict(present=False, live=False, path=None, bug=None, nodes=[], graphs=gs, selected=None)
    if gs:
        live_idx = [i for i, x in enumerate(gs) if x['live']]
        sel = live_idx[-1] if live_idx else len(gs) - 1
        x = gs[sel]
        # no problem owns the graph (e.g. no debug agent seen): keep the old "any fixing" meaning of live
        g.update(present=True, live=x['live'] if x['problem'] else live_any, path=x['path'], bug=x['bug'],
                 nodes=x['nodes'], selected=sel)
    try:
        probs += _scope_problems(ctx)
    except Exception as e:
        ctx.warnings.append(f'scope problems: {type(e).__name__}: {e}')
    try:
        probs += _gguf_problems(ctx)
    except Exception as e:
        ctx.warnings.append(f'gguf problems: {type(e).__name__}: {e}')
    try:
        probs += _capture_miss_problems(ctx)
    except Exception as e:
        ctx.warnings.append(f'capture miss problems: {type(e).__name__}: {e}')
    try:
        probs += _hang_nocap_problems(ctx)
    except Exception as e:
        ctx.warnings.append(f'hang no capture problems: {type(e).__name__}: {e}')
    try:
        probs += _moment_missing_problems(ctx)
    except Exception as e:
        ctx.warnings.append(f'moment missing problems: {type(e).__name__}: {e}')
    try:
        probs += _feature_graph_problems(ctx)
    except Exception as e:
        ctx.warnings.append(f'feature graph problems: {type(e).__name__}: {e}')
    try:
        _stamp(ctx, probs)
    except Exception as e:
        ctx.warnings.append(f'problems stamp: {type(e).__name__}: {e}')
    return dict(problems=probs, debug_graph=g)
