# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Map the live agent list onto flow.json (plan §4.2 matching rule). Transcript access goes through collect."""
import functools
import json
import re
import sys
from pathlib import Path
from copy import deepcopy

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import collect  # noqa: E402
import main_work  # noqa: E402
import runner_work  # noqa: E402


# validation_status.py's own per-case result line `<case> FAIL exit=<n> ...` (exit=-1 = timeout); script text such as `exit 2 ;;` never matches
_EXIT_NZ = re.compile(r'^[A-Za-z][\w-]* FAIL exit=-?\d+ ', re.M)
# a FAIL row of validation_status.py's sweep table (`CASE TIER MACHINE RESULT SECS LOG`, e.g. `V10 tier0 gpu FAIL 363 <log>`; a legacy table says smoke|full),
# as a runner's `sleep; tail` poll of a nohup sweep prints it
# (group 1 = case id, group 2 = tier word: C-SPLIT 5, the FAIL row's case routes the failed act to its tier's node)
_SWEEP_FAIL = re.compile(r'^([A-Za-z][\w-]*) (smoke|full|prep|tier[012]) \S+ FAIL \S+ ', re.M)


def _never_ran(agent, tid, res):
    """C-RAN: the Bash call `tid` never executed (permission / hook denial, user rejection, tool error). Reuses
    main_work.not_executed_why (D40b); the `Exit code ` guard keeps an executed call whose output merely mentions
    `headless-main-gate` ran; `agent.not_run` (hra_lib JSONL denial flag) covers hook reasons not wrapped `PreToolUse:`."""
    if not (res and res[0]):
        return False
    if tid in getattr(agent, 'not_run', ()):
        return True
    return not (res[1] or '').lstrip().startswith('Exit code ') and main_work.not_executed_why(res[1]) is not None


def _bash_calls(agent):
    """[(t, command, is_error, unanswered, sweep_fail, ran)] for the agent's Bash calls (result flags from agent.results);
    sweep_fail = (case id, tier word) of the result's first sweep-table FAIL row, else '' (also '' when not ran);
    ran = False for a call that never executed (C-RAN); is_error stays the result's flag."""
    calls = [(t, (inp or {}).get('command', '') or '') for t, name, inp, _m in agent.seq if name == 'Bash']
    ids = [tid for tid, (n, _i) in agent.tu.items() if n == 'Bash']
    out = []
    for k, (t, cmd) in enumerate(calls):
        err = pending = False
        ran = True
        sweep_fail = ''
        if len(ids) == len(calls):
            res = agent.results.get(ids[k])
            err = bool(res and (res[0] or _EXIT_NZ.search(res[1] or '')))  # validation_status result line `<case> FAIL exit=<n>`
            pending = ids[k] not in agent.results
            row = _SWEEP_FAIL.search(res[1] or '') if res else None  # a poll's own rc (e.g. pgrep found none) is no FAIL
            ran = not _never_ran(agent, ids[k], res)
            sweep_fail = row.groups() if row and ran else ''
        out.append((t, cmd, err, pending, sweep_fail, ran))
    return out


def _run_call_times(agent, task=None):
    """K5.1: times of the agent's executed Bash calls that start a `validation_status.py run` (collect._vs_run drops
    `--at-base` segments, `wait` / `probe` / `promote` are no run), minus a call answered `RUN-ACTIVE` (a refusal starts nothing)
    and a call whose every entry names a concrete task other than `task` (an unknown task `*` stays)."""
    calls = _bash_calls(agent)
    ids = [tid for tid, (n, _i) in agent.tu.items() if n == 'Bash']
    out = []
    for k, c in enumerate(calls):
        if not c[5]:
            continue
        runs = collect._vs_run(c[1])
        if not runs or (task and all(r[2] not in ('*', task) for r in runs)):
            continue
        res = agent.results.get(ids[k]) if len(ids) == len(calls) else None
        if res and 'RUN-ACTIVE' in (res[1] or ''):
            continue
        out.append(c[0] or 0)
    return out


def _task_records(td):
    """K5.1: [(case, end, start, record tier, outcome)] of the non-`at_base` run records in validation-runs / -pending /
    -pending-history (a record's timestamp is the case END, validation_status.py `_record`; start = end - duration_s)."""
    out = []
    for fn in ('validation-runs.jsonl', 'validation-pending.jsonl', 'validation-pending-history.jsonl'):
        for r in collect._rjsonl(td / fn):
            te = collect._its(r.get('timestamp'))
            if r.get('at_base') or not r.get('case') or te is None:
                continue
            d = r.get('duration_s')
            out.append((str(r['case']), te, te - d if isinstance(d, (int, float)) and not isinstance(d, bool) else te, r.get('tier'),
                        r.get('outcome')))
    return out


def _marker_case(ctx):
    """K5.1: (case, started_at) of the running marker exactly as `validation.running_case` reads it (collect.validation_rows),
    without its `_running_from_bash` half; a marker of an `--at-base` run is ignored."""
    td = ctx.task_dir
    fin = ctx.mode != 'local' and bool(ctx.layout.get('resolve_meta'))
    case = collect._running_marker(td, ctx.now, local=ctx.mode == 'local', finished=fin)
    ss = collect._sweep_mod(ctx)
    files = ss.marker_files(td) if ss is not None else [td / '.validation-running.json']
    d = None
    for f in files:  # the marker whose case is the running one (any box), else the first readable
        x = collect._rjson(f)
        if isinstance(x, dict) and x.get('case') == case:
            d = x
            break
        if d is None and isinstance(x, dict):
            d = x
    if not case or not isinstance(d, dict) or d.get('at_base'):
        return None, None
    return case, collect._its(d.get('started_at'))


def _write_calls(agent):
    """[(t, path, False, False, False, True)] for the agent's Write / Edit / MultiEdit calls (`_bash_calls` row shape)."""
    return [(t, str((inp or {}).get('file_path') or '').replace(chr(92), '/'), False, False, False, True)
            for t, name, inp, _m in agent.seq if name in ('Write', 'Edit', 'MultiEdit')]


def _lite_view(flow, lf):
    """C8: the lite view of `flow` (a new dict; `flow` is never mutated): the `keep` nodes (positions / labels from the
    lite block) + external nodes, main edges between kept (or external) nodes + the lite edges, counters whose nodes
    are all kept. Detector and node references to dropped nodes are removed so no lookup can dangle."""
    keep = set(lf.get('keep') or ())
    ids = keep | {n['id'] for n in flow.get('nodes', []) if n.get('external')}
    ext = ids - keep
    pos = lf.get('pos') or {}
    relabel = lf.get('relabel') or {}

    def clean(o, key=None):
        if isinstance(o, dict):
            out = {}
            for k, v in o.items():
                if k == 'detect' and isinstance(v, list):
                    dets = []
                    for d in v:
                        ev = d.get('evidence') if isinstance(d, dict) else None
                        if isinstance(d, dict) and ((isinstance(d.get('after'), str) and d['after'] not in ids)
                                                    or (isinstance(ev, dict) and isinstance(ev.get('since'), str)
                                                        and ev['since'] not in ids)):
                            continue
                        dets.append(clean(d))
                    out[k] = dets
                else:
                    out[k] = clean(v, k)
            return out
        if isinstance(o, list):
            if key in ('also', 'unless_later', 'any', 'fail_route', 'loop_origin_not', 'or_after', 'since'):
                return [x for x in o if not isinstance(x, str) or x in ids]
            return [clean(x) for x in o]
        return deepcopy(o)

    nodes = []
    for n in flow.get('nodes', []):
        if n['id'] not in ids:
            continue
        c = clean(n)
        if n['id'] in keep:
            if n['id'] in pos:
                c['x'], c['y'] = pos[n['id']][0], pos[n['id']][1]
            if n['id'] in relabel:
                c['label'] = relabel[n['id']]
        nodes.append(c)
    edges = [deepcopy(e) for e in flow.get('edges', [])
             if (e.get('from') in keep and e.get('to') in keep) or (e.get('from') in ext and e.get('to') in ext)]
    edges += deepcopy(lf.get('edges') or [])
    counters = {k: deepcopy(c) for k, c in (flow.get('counters') or {}).items()
                if isinstance(c, dict) and isinstance(c.get('nodes'), list) and set(c['nodes']) <= keep}
    out = dict(flow)
    out['nodes'], out['edges'], out['counters'] = nodes, edges, counters
    return out


def select_flow(flow, view):
    """C-SELECT / C8: the research view of `flow` for view == 'research' (research nodes + external nodes, research
    edges + edges between externals, no counters), the lite view for 'lite' (see `_lite_view`); any other input, or a
    missing block, returns `flow` itself."""
    if view == 'lite':
        lf = (flow.get('flows') or {}).get('lite')
        return _lite_view(flow, lf) if lf else flow
    workflow = view
    rf = (flow.get('flows') or {}).get('research') if workflow == 'research' else None
    if not rf:
        return flow
    ext = {n['id'] for n in flow.get('nodes', []) if n.get('external')}
    out = dict(flow)
    out['nodes'] = list(rf.get('nodes', [])) + [n for n in flow.get('nodes', []) if n.get('external')]
    out['edges'] = list(rf.get('edges', [])) + [e for e in flow.get('edges', []) if e.get('from') in ext and e.get('to') in ext]
    out['counters'] = {}
    return out


_VERDICT_REC = re.compile(r'^VERDICT-RECORDED\s+\S+\s+\S+\s+(\S+)\s*$', re.M)


def _recorded_verdict(agent):
    """<verdict> of the last VERDICT-RECORDED line in a check_verdict.py record Bash tool_result, else None."""
    ids = [tid for tid, (n, _i) in agent.tu.items() if n == 'Bash']
    calls = [(t, (inp or {}).get('command', '') or '') for t, name, inp, _m in agent.seq if name == 'Bash']
    verdict = None
    if len(ids) != len(calls):
        return None
    for tid, (_t, cmd) in zip(ids, calls):
        res = agent.results.get(tid)
        if res and not res[0] and 'check_verdict.py record' in cmd:
            m = _VERDICT_REC.findall(res[1] or '')
            if m:
                verdict = m[-1]
    return verdict


_IMPACT_CMD = re.compile(r'validation_status\.py\s+impact\b')
_IMPACT_TARGET = re.compile(r'--target[ =]([^\s;&|<>]+)')
_IMPACT_JSON = re.compile(r'^IMPACT\s+(\{.*\})\s*$', re.M)
_IMPACT_UNSTARTED = re.compile(r'^UNSTARTED(?:-WP)?\s+([A-Za-z][\w-]*)', re.M)
_IMPACT_RUN = re.compile(r'^run:.*\s([A-Za-z][\w-]*)\s*$', re.M)


def fixverify_not_needed(agents, own_call):
    """D38: the note `not needed: every target UNSTARTED (<ids>)` when the newest executed
    `validation_status.py impact <task> --target <ids>` output (any agent, MAIN calls of this task only) lists every
    target as `UNSTARTED` / `UNSTARTED-WP` and no `run:` line names a target (`run:` lines of affected non-target cases are
    ignored: they belong to the later `--stale` regression sweep); else None (plan.md §6.7)."""
    best = None  # (call time, command, result text)
    for a in agents.values():
        ids = [tid for tid, (n, _i) in a.tu.items() if n == 'Bash']
        calls = _bash_calls(a)
        if len(ids) != len(calls):
            continue
        for tid, c in zip(ids, calls):
            res = a.results.get(tid)
            if not res or res[0] or not c[5] or not _IMPACT_CMD.search(_cmd_text(c[1])):
                continue
            if collect.is_main(a) and not own_call(c):
                continue
            if best is None or (c[0] or 0) >= best[0]:
                best = (c[0] or 0, c[1], res[1] or '')
    if best is None:
        return None
    _t, cmd, text = best
    m = _IMPACT_TARGET.search(cmd)
    targets = [t for t in (m.group(1).strip('\'"').split(',') if m else []) if t]
    if not targets:  # no --target on the command line: the tool's own `targeted` list
        j = _IMPACT_JSON.search(text)
        try:
            targets = [str(t) for t in ((json.loads(j.group(1)).get('targeted') or []) if j else [])]
        except ValueError:
            targets = []
    if not targets or set(targets) & set(_IMPACT_RUN.findall(text)) or not set(targets) <= set(_IMPACT_UNSTARTED.findall(text)):
        return None
    return 'not needed: every target UNSTARTED (%s)' % ', '.join(targets)


_PLAN_BRIEF_KEY = re.compile(r'^\s*WP-BRIEF:\s*(\S*?\bWP(?!-BUILD-ULT)[\w.+-]*\.md)', re.M)  # same brief set as _PLAN_WP_BRIEF, path captured
_PLAN_WRITE_BRIEF = re.compile(r'/wp/WP[^/]*\.md$')


def _brief_key(prompt):
    """(brief key, WP id) of the plan WP brief a dispatch prompt names: the `WP-BRIEF:` path with backslashes turned into `/`, and its file
    stem (`WP3b`); (None, None) for a FIX / stage / no brief (RT-8)."""
    m = _PLAN_BRIEF_KEY.search(prompt or '')
    if not m:
        return None, None
    key = m.group(1).replace(chr(92), '/')
    return key, key.rsplit('/', 1)[-1][:-3]


def _replan_time(key, plan_briefs):
    """Earliest time a `plan` agent wrote the brief `key` (paths match when one is a `/`-suffix of the other), else None."""
    k = key[2:] if key.startswith('./') else key
    ts = [t for p, t in plan_briefs.items() if p == k or p.endswith('/' + k) or k.endswith('/' + p)]
    return min(ts) if ts else None


def impl_phase(acts, cases, recs, promotes, plan_briefs):
    """D36/D37 + plan.md 6.1: (phase k, whether any Prep act exists, opens). k = 1 + the number of real phase openings.
    `opens` maps id(implement act) -> the prep act that closed the phase that act opens.
    A plan WP-brief implement act x opens the next phase only when (1) its brief was not dispatched before, (2) its WP id
    is in no `wp:` of an already-closed prep case (a re-plan brief, one a `plan` agent wrote after the first dispatch, must
    instead own a not-yet-closed prep case), and (3) the open phase is closed at x.t: (a) a green `--tier prep` sweep ended
    in (L, x.t] with no later prep failure, or (b) after a prep failure a `validation_status.py promote` call happened and
    every runnable / run prep case's newest record is a PASS. A named-case run alone never closes a phase.
    cases = {id: {'tier', 'wp'}}; recs = _task_records rows; promotes / plan_briefs = C7 (sorted times / {path: t0})."""
    preps = acts.get('prep', [])
    impl = []
    for i, x in enumerate(acts.get('implement', [])):
        key, stem = _brief_key(x['prompt'])
        if key is not None:
            impl.append((x['t'], i, x, key, stem))
    impl.sort(key=lambda e: (e[0], e[1]))
    opens = {}
    if not impl:
        return 1, bool(preps), opens
    t1 = impl[0][0]
    prep_cases = {cid: c for cid, c in cases.items() if c.get('tier') == 'prep'}

    def runnable(t):  # prep cases whose every `wp:` id has a finished plan implement act before t (all-of, RT-3)
        done = {stem for _t, _i, y, _k, stem in impl if not y['running'] and y['t_end'] < t}
        return {cid for cid, c in prep_cases.items() if all(w in done for w in (c.get('wp') or []))}

    def newest_outcome(cid, t):
        rows = [(te, oc) for case, te, _ts, _tr, oc in recs if case == cid and te <= t]
        return max(rows, key=lambda r: r[0])[1] if rows else None

    def closer(lo, t, closed):
        """The prep act that closes the phase open since `lo` at t, else None."""
        ended = [y for y in preps if not y['running'] and lo < y['t_end'] <= t]
        greens = [y for y in ended if not y.get('span') and not y['failed']]
        if greens:
            g = max(greens, key=lambda y: y['t_end'])
            if not any(y['failed'] and y['t_end'] > g['t_end'] for y in ended):
                if not prep_cases or (runnable(g['t']) - closed):
                    return g
        fails = [y for y in ended if y['failed']]
        if not fails:
            return None
        f = max(fails, key=lambda y: y['t_end'])
        if not any(f['t_end'] < pt <= t for pt in promotes):
            return None
        need = (runnable(t) | {case for case, te, _ts, _tr, _oc in recs if case in prep_cases and lo < te <= t}) - closed
        if (need or not prep_cases) and all(newest_outcome(cid, t) == 'PASS' for cid in need):
            return max(ended, key=lambda y: y['t_end'])
        return None

    seen, closed, last = {impl[0][3]}, set(), t1
    for t, _i, x, key, stem in impl[1:]:
        fresh = key not in seen
        seen.add(key)
        if not fresh or any(stem in (c.get('wp') or []) for cid, c in prep_cases.items() if cid in closed):
            continue
        rp = _replan_time(key, plan_briefs)
        if rp is not None and rp > t1 and not any(stem in (c.get('wp') or []) for cid, c in prep_cases.items() if cid not in closed):
            continue
        y = closer(last, t, closed)
        if y is None:
            continue
        opens[id(x)] = y
        last = t
        closed |= runnable(t)
    return 1 + len(opens), bool(preps), opens


def _search(rx, text, flags=0):
    return bool(rx) and re.search(rx, text or '', flags) is not None


def _first_edit_bash_index(ctx, a, path, ea):
    """`also_after` rule: the number of Bash calls before the agent's first code edit (a tool of ea['tools'] whose path is
    in the repo working tree and not excluded by ea['exclude_path_re']), or None when it made no such edit."""
    root = None
    if ctx.task_dir is not None and len(Path(ctx.task_dir).parents) > 2:
        root = Path(ctx.task_dir).parents[2]
    elif path is not None:
        root = (collect._chain_facts(path) or {}).get('cwd')
    root = collect._norm_cwd(root).rstrip('/') + '/' if root else None
    nbash = 0
    for _t, name, inp, _m in a.seq:
        if name == 'Bash':
            nbash += 1
        elif name in ea.get('tools', ()):
            inp = inp or {}
            p = str(inp.get('notebook_path' if name == 'NotebookEdit' else 'file_path') or '').replace(chr(92), '/')
            if not p or _search(ea.get('exclude_path_re'), p):
                continue
            absolute = p.startswith('/') or re.match(r'^[A-Za-z]:', p)
            if absolute and root and not collect._norm_cwd(p).startswith(root):
                continue
            return nbash
    return None


_HEREDOC = re.compile(r'(?<!<)<<(?!<)-?\s*([\'"]?)([A-Za-z_]\w*)\1')


@functools.lru_cache(maxsize=8192)  # pure: the same command text is matched many times per collect
def _cmd_text(cmd):
    """Text a bash_re is searched in (re.M): backslash-newline continuations joined, newlines inside quotes
    turned into spaces, heredoc bodies dropped -- so a line start is a real command line start."""
    out, cur, q, end = [], [], None, None
    for ln in re.sub(r'\\\r?\n', ' ', cmd or '').split('\n'):
        if end is not None:
            if ln.strip() == end:
                end = None
            continue
        cur.append(ln)
        esc = False
        for ch in ln:
            if esc:
                esc = False
            elif ch == '\\' and q != "'":
                esc = True
            elif q is None and ch in '\'"':
                q = ch
            elif ch == q:
                q = None
        m = _HEREDOC.search(ln)
        if m:
            end = m.group(2)
        if q is None or end is not None:
            out.append(' '.join(cur))
            cur = []
    if cur:
        out.append(' '.join(cur))
    return '\n'.join(out)


# `[nohup] sh -c '<script>'` (also bash/dash/zsh, -lc): the quoted script's commands start inside a quote, where a
# bash_re's command-start anchor cannot see them (#60: `nohup sh -c 'python validation_status.py run <task> --remaining'`)
_SH_C = re.compile(r"""(?:^|[\s;&|(])(?:\S*/)?(?:ba|da|z)?sh\s+(?:-[A-Za-z]+\s+)*-[A-Za-z]*c\s+(?:'([^']*)'|"((?:[^"\\]|\\.)*)")""", re.M)


def _outside_quotes(text, pos):
    """True when `text[pos]` starts outside every quote of its line (same quote rules as _cmd_text)."""
    q, esc = None, False
    for ch in text[text.rfind('\n', 0, pos) + 1:pos]:
        if esc:
            esc = False
        elif ch == '\\' and q != "'":
            esc = True
        elif q is None and ch in '\'"':
            q = ch
        elif ch == q:
            q = None
    return q is None


@functools.lru_cache(maxsize=8192)  # pure: the same command text is matched many times per collect
def _match_text(cmd):
    """_cmd_text plus, one line each, the scripts of its `sh -c '...'` wrappers (so they start a command line).
    A wrapper counts only when its shell token starts outside every quote (not text inside an echo / commit message)."""
    text = _cmd_text(cmd)
    inner = [m.group(1) if m.group(1) is not None else m.group(2) for m in _SH_C.finditer(text)
             if _outside_quotes(text, m.start())]  # the optional leading separator is never a quote
    return '\n'.join([text] + [x.replace('\n', ' ') for x in inner])


def _match(det, atype, prompt, bash_cmds, t, first, last=None, main_bash=(), origin=None, hist=None, is_write=False,
           main_ran=()):
    """Return the matching bash index (-1 = agent-level match) or None. `unless_later`: node ids whose latest
    activity started after the `after` node's latest one block the match (an implement WP since the last debug
    means a check review is the main-line review, not the debug loop's code gate). `unless_bash_re`: an executed
    MAIN Bash call matching it in (`last[after]`, t) closes the match. `loop_origin`: the newest act on the `after`
    node must carry that loop origin (`origin` maps node id -> its newest act's `loop_origin`); `loop_origin_not`: no
    match when that origin is in the list. `pinned` ({bash_re, reset_re}): only when the newest MAIN Bash call (that
    ran, any exit status; `main_ran`, time order) before t matching either regex matched `bash_re` last (a pin made
    with `git commit-tree` and not yet committed: the review is the fix loop's code gate, whoever ran the fix proof)."""
    if det['agent'] != atype:
        return None
    if det.get('prompt_re') and not _search(det['prompt_re'], prompt):
        return None
    if det.get('exclude_re') and _search(det['exclude_re'], prompt):
        return None
    pn = det.get('pinned')
    if pn:  # fix-loop code gate: a MAIN pin (`git commit-tree`, any exit) before t with no `git commit` after it
        pinned = False
        for tc, c in main_ran:
            if tc >= t:
                break
            hits = [(m.start(), True) for m in re.finditer(pn['bash_re'], c, re.M)]
            hits += [(m.start(), False) for m in re.finditer(pn['reset_re'], c, re.M)]
            if hits:
                pinned = max(hits)[1]
        if not pinned:
            return None
    if det.get('after') is not None:
        f = first.get(det['after'])
        if f is None or not (t > f):
            return None
        la = (last or {}).get(det['after'], f)
        if any(la < x <= t for u in det.get('unless_later', ()) for x in (hist or {}).get(u, ())):  # a chained act dated after t has not happened yet
            return None
        if det.get('unless_bash_re') and any(la < tc < t and _search(det['unless_bash_re'], c, re.M) for tc, c in main_bash):
            return None  # a later MAIN Bash call (e.g. `git commit`) closed the window
        if det.get('loop_origin') and (origin or {}).get(det['after']) != det['loop_origin']:
            return None
        if det.get('loop_origin_not') and (origin or {}).get(det['after']) in det['loop_origin_not']:
            return None
    ev = det.get('evidence')
    if ev:  # a fix-verify / stale-sweep act since the node's own latest act must exist before this call
        since = (last or {}).get(ev['since'])
        if not any((last or {}).get(u) is not None and (last or {})[u] < t and (since is None or (last or {})[u] > since)
                   for u in ev['any']):
            return None
    if det.get('write_re') or is_write:
        return 0 if is_write and det.get('write_re') and _search(det['write_re'], bash_cmds[0][1]) else None
    if det.get('bash_re'):
        for i, c in enumerate(bash_cmds):
            if (len(c) < 6 or c[5]) and _search(det['bash_re'], _match_text(c[1]), re.M):  # C-PICK: a never-ran call is no match
                return i
        return None
    return -1


def _keys(prev, x):
    """Rank keys of predecessor activities for activity x: finished before x (by end), else started before x."""
    out = []
    for y in prev:
        if y['t_end'] <= x['t']:
            out.append((1, y['t_end']))
        elif y['t'] <= x['t']:
            out.append((0, y['t']))
    return out


_TASK_RE = re.compile(r'\.laiath/tasks/([\w.-]+)')


_PLAN_APPEND_RE = re.compile(r"""(>>?)\s*["']?([^\s;&|"'<>]*plan\.md)(?![\w.])""")


def _plan_touches(a):
    """Ordered (kind, path) plan.md touches of an agent: Write/Edit calls (kind = tool) and Bash `>>` (append) / `>` (Write)."""
    out = []
    for _t, name, inp, _m in a.seq:
        if name in ('Write', 'Edit'):
            hits = [(name, str((inp or {}).get('file_path', '')))]
        elif name == 'Bash':
            hits = [('append' if op == '>>' else 'Write', fp)
                    for op, fp in _PLAN_APPEND_RE.findall(str((inp or {}).get('command', '')))]
        else:
            continue
        out += [(k, fp.replace(chr(92), '/')) for k, fp in hits if fp.replace(chr(92), '/').split('/')[-1] == 'plan.md']
    return out


def replan_agents(ctx, agents):
    """Ids of `plan` agents that revise a plan.md: one whose plan.md write hits a task an earlier `plan` agent of this
    run already designed, or whose first plan.md touch is an Edit / `>>` append (the file already existed)."""
    plans = sorted(((a.t0 or 0, aid, a) for aid, a in agents.items() if a.type == 'plan'), key=lambda x: (x[0], x[1]))
    designed, out = set(), set()
    for _t, aid, a in plans:
        tasks = set(_TASK_RE.findall(collect.first_prompt(collect.agent_path(ctx, aid)).replace(chr(92), '/')))
        touches = _plan_touches(a)
        wrote = set()
        for _k, fp in touches:
            wrote |= set(_TASK_RE.findall(fp)) or tasks
        if wrote & designed or (touches and touches[0][0] in ('Edit', 'append')):
            out.add(aid)
        designed |= wrote
    return out


def plan_review_fails(ctx, agents, spec):
    """Failed plan reviews: red-team testset-mode handbacks carrying a BLOCK/HIGH DEMAND id, plus one `plan`
    re-spawn per `check` agent whose recorded verdict is `escalate` (the first plan agent started after it)."""
    spec = spec or {}
    n = 0
    rt, rt_re = spec.get('agent', 'red-team'), spec.get('handback_re')
    for aid, a in agents.items():
        if a.type != rt or not rt_re:
            continue
        prompt = collect.first_prompt(collect.agent_path(ctx, aid))
        # the DEMAND / VERDICT lines are the contract of the report file the red-team writes; the hand-back may only summarise it
        text = '\n'.join([collect.handback(a) or ''] + [str(inp.get('content') or '') for _t, nm, inp, _m in a.seq
                                                         if nm == 'Write' and isinstance(inp, dict)])
        if re.search(spec.get('prompt_re', 'testset'), prompt, re.I) and _search(rt_re, text):
            n += 1
    rs = spec.get('respawn') or {}
    if rs:
        plans = sorted(a.t0 or 0 for a in agents.values() if a.type == rs.get('agent'))
        used = set()
        hbs = sorted(a.t1 or 0 for a in agents.values()
                     if a.type == rs.get('after_agent') and _recorded_verdict(a) == rs.get('after_verdict'))
        for t in hbs:
            nxt = next((i for i, pt in enumerate(plans) if pt > t and i not in used), None)
            if nxt is not None:
                used.add(nxt)
                n += 1
    return n


_NEXT_LINE = re.compile(r'^\W*NEXT:(.*)$', re.M)
_CASE_ID = re.compile(r'\b[A-Z]{1,2}\d{2,3}[a-z]?\b')
_KEYWORD = re.compile(r'TESTSET-WRONG|CANNOT-FIX|LINT-TESTSET|NOT-MINE|contract-wrong|REDTEAM-FAILED|L2-RT|RT-DISPOSE')
_FIX_BRIEF = re.compile(r'wp/(FIX\d+)\.md')
_WP_BRIEF = re.compile(r'^\s*WP-BRIEF:\s*\S*?\b(WP\d+|FIX\d+)\.md', re.M)  # a dispatch line, not a quoted mention
# plan WP briefs only (incl. lettered ids WP1a / WP5a1): never FIX<n>.md, never the WP-BUILD-ULT*.md stage briefs
_PLAN_WP_BRIEF = re.compile(r'^\s*WP-BRIEF:\s*\S*?\bWP(?!-BUILD-ULT)[\w.+-]*\.md', re.M)
# an id-carrying keyword read from a prompt tail counts only with its cited id / file:line (`TESTSET-WRONG V10`, not
# "Two TESTSET-WRONG rounds."); no keyword counts when negated on its line
_ID_KEYWORDS = ('TESTSET-WRONG', 'CANNOT-FIX', 'LINT-TESTSET', 'NOT-MINE')
_CITE_AFTER = re.compile(r'\s+(?:[\w./-]*\d|[\w./-]+:\d)')


def _tail_keyword(tail):
    for m in _KEYWORD.finditer(tail):
        if m.group(0) in _ID_KEYWORDS and not _CITE_AFTER.match(tail, m.end()):
            continue
        if _names_tok(tail[tail.rfind('\n', 0, m.start()) + 1:m.end()], m.group(0), True):
            return m
    return None
NO_REQUEST = 'main (no open request names it)'


def _trigger(src_text, prompt, edge, atype):
    """Why a step was started (WP45): the keyword + case id of the sender's last `NEXT:` line (e.g. `TESTSET-WRONG V13`);
    else the carrying edge's own label (FAIL, NOT-MINE, ...); else what the dispatch text at the end of the prompt names
    (a keyword for a plan spawn or an edge-less start, a FIX brief, WP-BRIEF); else the head of that NEXT line."""
    nxt = _NEXT_LINE.findall(src_text or '')
    line = nxt[-1] if nxt else ''
    km = _KEYWORD.search(line)
    if km:
        cm = _CASE_ID.search(line[km.end():km.end() + 80]) or _CASE_ID.search(line)  # the id after the keyword, else any on the line
        return km.group(0) + (' ' + cm.group(0) if cm else '')
    if edge['kind'] in ('fail', 'return') and edge.get('label'):
        return edge['label']
    tail = (prompt or '')[-3000:]
    km = _tail_keyword(tail) if atype == 'plan' or edge['kind'] in ('entry', 'bypass') else None
    if km:
        cm = _CASE_ID.search(tail[km.end():km.end() + 80])
        return km.group(0) + (' ' + cm.group(0) if cm else '')
    fm = _FIX_BRIEF.search(tail) or _WP_BRIEF.search(tail)
    if fm:
        return (fm.group(1) + ' brief') if fm.group(1).startswith('FIX') else 'WP-BRIEF ' + fm.group(1)
    words = line.replace('`', '').replace('*', '').split()
    return ('NEXT: ' + ' '.join(words[:4])) if words else ''


_NEG = re.compile(r"\b(?:no|not|non|without|never)$", re.I)


def _names_tok(txt, tok, keyword):
    """tok occurs in txt; a keyword occurrence counts only when not negated on its line (no / not / non / without / never)."""
    if not keyword:
        return tok in txt
    for m in re.finditer(re.escape(tok), txt):
        before = txt[txt.rfind('\n', 0, m.start()) + 1:m.start()].rstrip('`*\'"( ')
        if not _NEG.search(before) and not before.lower().endswith('non-'):
            return True
    return False


def act_report(y):
    """The sender's closing report: its handback, else (headless agents) its last assistant text."""
    if y['hb'] is not None:
        return y['hb']
    if 'ft' not in y:
        ag = y.get('agent')
        if not y.get('path'):
            y['ft'] = ''
        elif isinstance(ag, collect.Segment):  # a resumed agent's segment reports its own window's last text (D42)
            y['ft'] = collect.last_text_between(y['path'], ag.t0, ag.w_end)
        else:
            y['ft'] = collect.last_text(y['path'])
    return y['ft']


def _credit_return_origin(flow_edges, stat, credited, origin_src, walk_src, acts, group):
    """Light a loop's return edge to the node the loop started from (C-RET): for an act credited over a `return` edge
    from dbg_promote_commit, walk back through the carrying acts while their node is in group `debug`; the first act
    outside the group gives the origin O. Move one count from promote->node(act) to promote->O. Edge sums are kept."""
    by_id = {id(x): x for al in acts.values() for x in al}
    node_of = {id(x): nid for nid, al in acts.items() for x in al}
    idx = {(e['from'], e['to']): k for k, e in enumerate(flow_edges) if e['kind'] == 'return'}

    def relast(k):
        ys = [by_id[i] for i, ks in credited.items() if k in ks and i in by_id]
        stat[k]['last'] = max(ys, key=lambda a: a['t']) if ys else None

    for i, ks in list(credited.items()):
        e = flow_edges[ks[0]]
        if i not in by_id or e['kind'] != 'return' or e['from'] != 'dbg_promote_commit':
            continue
        cur, seen = origin_src.get(i), set()
        while cur is not None and id(cur) not in seen and group.get(node_of.get(id(cur))) == 'debug':
            seen.add(id(cur))
            cur = origin_src.get(id(cur)) or walk_src.get(id(cur))
        if cur is None or group.get(node_of.get(id(cur))) == 'debug':
            continue
        k_new = idx.get(('dbg_promote_commit', node_of[id(cur)]))
        if k_new is None or k_new == ks[0]:
            continue
        stat[ks[0]]['count'] -= 1
        stat[k_new]['count'] += 1
        credited[i] = [k_new]
        relast(ks[0])
        relast(k_new)


_IMPL_WP_BRIEF = re.compile(r'(?:^|/)wp/WP[^/]*\.md$')


def impl_progress(ctx):
    """C-HM1: (done, total) of the plan WP items in the ledger, or None (no ledger, or no WP item). Counted: owner `implement`,
    brief `wp/WP*.md` (backslashes read as `/`) that is not a `WP-BUILD-ULT` stage brief; `cancelled` is in neither count;
    done = `completed`."""
    done = total = 0
    for item in (collect._find_ledger(ctx) or {}).values():
        if not isinstance(item, dict) or item.get('owner') != 'implement' or item.get('status') == 'cancelled':
            continue
        p = str(item.get('brief') or '').replace(chr(92), '/')
        if not _IMPL_WP_BRIEF.search(p) or p.rsplit('/', 1)[-1].startswith('WP-BUILD-ULT'):
            continue
        total += 1
        done += item.get('status') == 'completed'
    return (done, total) if total else None


def _light_task(ctx):
    """RT-H11: the bound task's `meta.task_type` is a light type (collect.task_is_light owns the task_types import)."""
    return collect.task_is_light(ctx)


def compute(ctx, flow):
    flow = select_flow(flow, collect.task_flow_view(ctx))
    nodes = flow.get('nodes', [])
    byid = {n['id']: n for n in nodes}
    dets = sorted(((d.get('order', 1000), i, n['id'], d) for i, n in enumerate(nodes) for d in n.get('detect', [])),
                  key=lambda x: (x[0], x[1]))
    # chronological activity list: (t, aid, agent, bash call idx or None)
    # agents / MAIN Bash calls from before this task, or citing only another task, belong to another task of the session
    agents = collect.task_agents(ctx)
    cut = collect.task_cut(ctx)
    bc_memo = {}  # id(agent or segment) -> (object, _bash_calls); one scan per object (MAIN items are per call)

    def bcalls(a):
        hit = bc_memo.get(id(a))
        if hit is None or hit[0] is not a:
            hit = bc_memo[id(a)] = (a, _bash_calls(a))
        return hit[1]

    def own_call(c):
        return (cut is None or (c[0] or 0) >= cut) and not collect.foreign_call(ctx, _cmd_text(c[1]))
    items = []
    for aid, a in agents.items():
        if collect.is_main(a):
            for k, c in enumerate(bcalls(a)):
                if own_call(c):
                    items.append((c[0] or 0, aid, a, k))
        else:  # one item per SUBTASK segment of a resumed agent (K6); other-task segments are not counted (D45)
            for seg in collect.own_segments(ctx, aid, a):
                items.append((seg.t0 or 0, aid, seg, None))
    if any(d.get('write_re') for _o, _i, _n, d in dets):  # C-WRITE: main file edits are items only for a flow that detects them
        for aid, a in agents.items():
            if collect.is_main(a):
                for j, c in enumerate(_write_calls(a)):
                    if cut is None or (c[0] or 0) >= cut:
                        items.append((c[0] or 0, aid, a, -(j + 1)))
    items.sort(key=lambda x: (x[0], x[1], -1 if x[3] is None else x[3]))
    replans = replan_agents(ctx, agents) if any(d.get('replan') for _o, _i, _n, d in dets) else set()
    main_bash = [(c[0] or 0, _cmd_text(c[1])) for _aid, a in agents.items() if collect.is_main(a) for c in bcalls(a) if not c[2] and own_call(c)]
    main_ran = sorted((c[0] or 0, _cmd_text(c[1])) for _aid, a in agents.items() if collect.is_main(a)
                      for c in bcalls(a) if (len(c) < 6 or c[5]) and own_call(c))
    # C7: the Bash times of the executed `validation_status.py promote` calls (MAIN, runner) and the plan-written WP briefs
    prom_re = {d['bash_re'] for n in nodes if n['id'] == 'dbg_promote_commit' for d in n.get('detect', ())
               if d.get('agent') in ('MAIN', 'runner') and 'promote' in (d.get('bash_re') or '')}
    promotes = sorted((c[0] or 0) for a in agents.values() if collect.is_main(a) or a.type == 'runner'
                      for c in bcalls(a) if c[5] and not c[2] and (not collect.is_main(a) or own_call(c))
                      and any(_search(rx, _match_text(c[1]), re.M) for rx in prom_re))
    plan_briefs = {}
    for a in agents.values():
        if not collect.is_main(a) and a.type == 'plan':
            for c in _write_calls(a):
                if _PLAN_WRITE_BRIEF.search(c[1]):
                    plan_briefs[c[1]] = min(plan_briefs.get(c[1], c[0] or 0), c[0] or 0)
    for item in (collect._find_ledger(ctx) or {}).values():
        if not isinstance(item, dict):
            continue
        p = str(item.get('brief') or '').replace(chr(92), '/')
        ct = collect._its(item.get('created_at'))
        if ct is not None and _PLAN_WRITE_BRIEF.search(p):
            plan_briefs[p] = min(plan_briefs.get(p, ct), ct)
    first, last, acts = {}, {}, {n['id']: [] for n in nodes}
    hist = {}  # node id -> every act time (window_as applied); `unless_later` looks at all of them

    origin = {}  # node id -> `loop_origin` of its newest act (debug-group nodes only)

    def loop_origin(det, t):
        """C-ORIGIN: the main-flow node a debug-group act left from. The matched detector's `after` names a main
        node -> that node; a debug node -> that node's newest act's origin; else the newest main act finished by t."""
        after = det.get('after')
        if after is not None and byid[after].get('group') == 'main':
            return after
        if after is not None and origin.get(after) is not None:
            return origin[after]
        main_ids = [n['id'] for n in nodes if n['group'] == 'main']
        done = [(x['t_end'], m) for m in main_ids for x in acts[m] if not x['running'] and x['t_end'] <= t]
        if not done:
            done = [(x['t'], m) for m in main_ids for x in acts[m] if x['t'] <= t]
        return max(done, key=lambda d: d[0])[1] if done else None

    def add(nid, t, a, aid, main, path, prompt, call, hb, tail=(), window=None, lo=None):
        if main:  # an unanswered MAIN Bash call (e.g. a `--remaining` sweep) is work in progress
            running = bool(call is not None and call[3] and not ctx.layout.get('resolve_meta'))
        else:
            running = collect.agent_running(a, path, ctx.now, ended=collect.resolve_ended(ctx))
        pass_re = byid[nid].get('pass_re')
        failed = False
        noverdict = False
        if pass_re == 'verdict':
            if hb is not None:
                v = _recorded_verdict(a)
                failed = v in ('not_clear', 'escalate')
                noverdict = v is None
        elif call is not None and pass_re == 'exit 0':  # a runner's later poll of a nohup sweep (tail) may show its FAIL row
            failed = call[2] or (not main and any(c[4] for c in (call,) + tuple(tail)))
        elif hb is not None and pass_re and pass_re != 'exit 0':
            failed = not _search(pass_re, hb)
        fail_re = byid[nid].get('fail_re')
        if fail_re and not main and not running:  # a diagnose-only report or `NEXT: check` is not a failure
            failed = _search(fail_re, hb if hb is not None else collect.last_text_between(path, a.t0, a.w_end)
                             if isinstance(a, collect.Segment) else collect.last_text(path), re.M)
        acts[nid].append(dict(t=t, aid=aid, running=running, failed=failed, noverdict=noverdict, finished=hb is not None, hb=hb,
                              t_end=t if main else (a.t1 or t), prompt=prompt, agent=a, path=path))
        if byid[nid].get('group') == 'debug':
            acts[nid][-1]['loop_origin'] = origin[nid] = lo
        wn = window or nid  # `window_as`: the act lives on nid but its window activity counts for another node
        first.setdefault(wn, t)
        last[wn] = t
        hist.setdefault(wn, []).append(t)

    case_tier = collect._case_tiers(ctx.task_dir) if ctx.task_dir is not None else {}

    # K5 inputs, read once: run records, the run-call times of every agent, the running marker (only for a spanning sweep)
    recs, run_ts, (rcase, rstart) = [], [], (None, None)
    if ctx.task_dir is not None and any(d.get('span') for _o, _i, _n, d in dets):
        recs = _task_records(ctx.task_dir)
        run_ts = sorted(x for a in agents.values() for x in _run_call_times(a, ctx.task_dir.name))
        rcase, rstart = _marker_case(ctx)

    def sweep_lit(nid, det, span, fr, call, t):
        """K5 started-cases rule: ([(node, act time)], credited, running node, newest node) for a spanning sweep call.
        A node is lit when a case of its tiers started in the act window [call time, next run call of any agent or now]
        (run record, or the running marker while no later run call exists) or when it owns the FAIL row (`fr`)."""
        tc = call[0] or t
        nxt = next((x for x in run_ts if x > tc), None)
        w_end = ctx.now if nxt is None else min(ctx.now, nxt)
        started = [(ts, case_tier.get(case) or collect._norm_tier({}, raw=rtier)) for case, te, ts, rtier, _oc in recs if tc <= te <= w_end]
        credited = rcase is not None and nxt is None and rstart is not None and rstart >= tc
        rtier = (case_tier.get(rcase) or collect._norm_tier({})) if credited else None
        if credited:
            started.append((rstart, rtier))
        cands = list(dict.fromkeys(x for x in list(det.get('fail_route') or ()) + [nid] + span if x in byid))
        want = {x: collect._norm_tiers(byid[x].get('committed_tiers') or ()) for x in cands}
        lit, out = [x for x in cands if x == fr or any(tr in want[x] for _s, tr in started)], []
        for x in lit:  # tier order: a lit tier never starts at or before a lower lit tier of the same sweep
            mine = [s for s, tr in started if tr in want[x]]
            tx = max(tc, min(mine)) if mine else tc
            out.append((x, max(tx, out[-1][1] + 0.001) if out else tx))
        newest = max(started)[1] if started else None  # tier of the newest started case
        newest_node = next((x for x in lit if newest in want[x]), None)
        run_node = next((x for x in lit if rtier in want[x]), None) if credited else newest_node
        return out, credited, run_node, newest_node

    def fail_route(det, main, call, tail):
        """C-SPLIT 4b: the node of `det['fail_route']` that owns the tier of the first FAIL row in (call,) + tail (the
        case's testset tier by id, else the row's tier word); None = no FAIL row, a MAIN act or no route (old behaviour)."""
        if main or call is None or not det.get('fail_route'):
            return None
        row = next((c[4] for c in (call,) + tuple(tail) if c[4]), None)
        if not row:
            return None
        ft = case_tier.get(row[0]) or collect._norm_tier({}, raw=row[1])
        return next((x for x in det['fail_route'] if x in byid and ft in collect._norm_tiers(byid[x].get('committed_tiers') or ())), None)

    for t, aid, a, k in items:
        main = collect.is_main(a)
        path = None if main else collect.agent_path(ctx, aid)
        prompt = '' if main else a.prompt if isinstance(a, collect.Segment) else collect.first_prompt(path)
        calls = bcalls(a)
        writes = _write_calls(a) if main and k is not None and k < 0 else ()
        atype = 'MAIN' if main else a.type
        for _o, _i, nid, det in dets:
            if det.get('replan') and aid not in replans:
                continue
            cands = ([writes[-k - 1]] if k < 0 else [calls[k]]) if main else calls
            m = _match(det, atype, prompt, cands, t, first, last, main_bash, origin, hist,
                       is_write=bool(main and k is not None and k < 0), main_ran=main_ran)
            if m is None:
                continue
            call = cands[m] if m >= 0 else None
            hb = None if main else collect.handback(a)
            chained = []  # (node, call index) a multi-stage runner (fix-verify, then --stale / promote) also acts on
            if not main:
                ea = byid[nid].get('also_after')  # a self-proof run counts only after the spawn's first code edit
                start = max(m, 0)
                if ea:
                    j = _first_edit_bash_index(ctx, a, path, ea)
                    if j is None and ea.get('or_after'):  # a fresh spawn after a finished loop stage proves without an edit
                        prev = acts[nid][-1]['t'] if acts[nid] else None
                        if any(not x['running'] and (prev is None or x['t_end'] > prev) and x['t_end'] <= t
                               for o in ea['or_after'] for x in acts.get(o, ())):
                            j = 0
                    start = None if j is None else max(start, j)
                    if _search(ea.get('drop_re'), hb, re.M):
                        start = None
                for cn in byid[nid].get('also', ()):
                    if start is None:
                        break
                    for cd in byid[cn].get('detect', ()):
                        if cd['agent'] not in ('runner', 'MAIN') or not cd.get('bash_re'):
                            continue
                        # from the matched call itself: `sh -c 'run --stale ... && ... promote ...'` is both stages
                        ci = next((i for i in range(start, len(calls)) if calls[i][5] and _search(cd['bash_re'], _match_text(calls[i][1]), re.M)), None)
                        if ci is not None:
                            chained.append((cn, ci))
                            break
            stops = sorted(ci for _cn, ci in chained) + [len(calls)]
            tail = () if main or m < 0 else calls[m + 1:next(s for s in stops if s > m)]
            span = [x for x in det.get('span', ()) if x in byid]  # C-SPLIT 4: nodes a spanning sweep also lights
            fr = fail_route(det, main, call, tail)
            if span:  # K5: a spanning sweep lights exactly the tier nodes whose cases started in its window
                lit, credited, run_node, newest_node = sweep_lit(nid, det, span, fr, call, t)
                added = []
                for x, tx in lit:
                    if x in (cn for cn, _ci in chained):  # the `also` chain already acts on it
                        continue
                    add(x, tx, a, aid, main, path, prompt, call, hb, tail, det.get('window_as'),
                        lo=loop_origin(det, t) if byid[nid].get('group') == 'debug' else None)
                    act = acts[x][-1]
                    act['span'] = True  # C4: a named-case run (FIX-VERIFY), never a phase-closing sweep
                    act['t_end'] = max(act['t_end'], tx)
                    act['running'] = x == run_node and (credited or act['running'])  # only the running case's tier runs
                    if fr is not None:  # one FAIL = one failed act, on the failing tier's node
                        act['failed'] = x == fr
                    elif act['failed']:  # a failed call without a FAIL row: the newest started tier
                        act['failed'] = x == newest_node
                    added.append(act)
                sweep_failed = any(act['failed'] for act in added)
            else:
                add(nid, t, a, aid, main, path, prompt, call, hb, tail, det.get('window_as'),
                    lo=loop_origin(det, t) if byid[nid].get('group') == 'debug' else None)
                sweep_failed = acts[nid][-1]['failed']
            if sweep_failed and byid[nid].get('also_after'):  # a failed fixer proved no fix
                chained = []
            for cn, ci in chained:
                add(cn, calls[ci][0] or t, a, aid, main, path, prompt, calls[ci], hb, calls[ci + 1:min(s for s in stops if s > ci)],
                    lo=acts[nid][-1].get('loop_origin') if byid[cn].get('group') == 'debug' else None)
                if sweep_failed and ci == m:  # `run ... && promote` in one call: run returns 7 on a FAIL, so promote never ran
                    acts[cn][-1]['failed'] = True
            break
    all_acts = {k: list(v) for k, v in acts.items()}  # unfiltered copy: cost accounting keeps every act
    for n in nodes:  # D41 / §K3: a debug act stays only with a later fix loop act, or when a failure opened it
        fl = n.get('fix_loop')
        if not fl:
            continue
        since = [z for s in fl['since'] for z in acts.get(s, [])]

        def between(u, v):
            return any(z is not u and u['t'] <= z['t'] <= v['t'] for z in since)

        fails_in = [e for e in flow.get('edges', []) if e.get('to') == n['id'] and e.get('kind') == 'fail' and e.get('from') != n['id']]

        outs = [e for e in flow.get('edges', []) if e.get('from') == n['id'] and e.get('to') != n['id'] and e.get('from_re')]

        def keep(d):
            if d['running']:
                return True
            if any(_search(e['from_re'], act_report(d), re.M) for e in outs):
                return True
            if any(f['t'] > d['t'] and not between(d, f) for u in fl['any'] for f in acts.get(u, [])):
                return True
            for e in fails_in:
                for y in acts.get(e['from'], []):
                    if y['running'] or y['t_end'] > d['t'] or between(y, d):
                        continue
                    if (_search(e['from_re'], act_report(y), re.M) if e.get('from_re') else y['failed']):
                        return True
            return False

        acts[n['id']] = [d for d in acts[n['id']] if keep(d)]
    out_nodes = []
    main_ids = [n['id'] for n in nodes if n['group'] == 'main']
    no_testset = ctx.task_dir is not None and not collect._testset(ctx.task_dir)  # D32: a task bound, with no test set
    fv_note = fixverify_not_needed(agents, own_call)  # D38
    ts_cases = collect._testset(ctx.task_dir) if ctx.task_dir is not None else {}
    ph, has_prep, opens = impl_phase(  # D36 / D37
        acts, {cid: dict(tier=case_tier.get(cid), wp=c.get('wp') or []) for cid, c in ts_cases.items()},
        recs or (_task_records(ctx.task_dir) if ctx.task_dir is not None else []), promotes, plan_briefs)
    for n in nodes:
        al = acts[n['id']]
        if n.get('external'):  # outside every stage: never has acts, never skipped
            out_nodes.append(dict(id=n['id'], label=n['label'], group=n['group'], optional=False, state='external',
                                  runs=0, fails=0, x=n.get('x', 0), y=n.get('y', 0), external=n['external']))
            continue
        if any(x['running'] for x in al):
            state = 'running'
        elif al:
            last = max(al, key=lambda x: x['t'])
            state = 'noverdict' if last['noverdict'] else 'failed' if last['failed'] else 'done'
        elif n.get('needs_testset') and no_testset:
            state = 'unobserved'
        else:
            state = 'idle'
            if n.get('optional') and n['group'] == 'main':
                idx = main_ids.index(n['id'])
                if any(acts[m] for m in main_ids[idx + 1:]):
                    state = 'skipped'
            elif n['id'] == 'dbg_fix_verify' and fv_note:  # D38: every fix target was UNSTARTED: nothing to verify, not a grey idle box
                state = 'skipped'
            elif n['id'] == 'scope' and n['group'] == 'main' and _light_task(ctx):  # R13 (b): a light type has no scope stage
                if any(acts[m] for m in main_ids[main_ids.index(n['id']) + 1:]):
                    state = 'skipped'
        label, note, progress = n['label'], None, None
        if n['id'] == 'implement' and (ph > 1 or has_prep):  # D36 / D37: which implement phase is active
            label = '%s (phase %d)' % (label, ph)
            note = 'phase%s %s done' % ('s' if ph > 2 else '', '1-%d' % (ph - 1) if ph > 2 else '1') if ph > 1 else None
        elif n['id'] == 'dbg_fix_verify' and state == 'skipped':
            note = fv_note
        if n['id'] == 'implement':  # R13 (c): `<done>/<total> WPs` first (the page cuts a note at 19 characters), then the phase note
            pr = impl_progress(ctx)
            if pr:
                progress = dict(done=pr[0], total=pr[1])
                note = '%d/%d WPs' % pr + ('; ' + note if note else '')
        out_nodes.append(dict(id=n['id'], label=label, group=n['group'], optional=bool(n.get('optional')),
                              state=state, runs=len(al), fails=sum(1 for x in al if x['failed']),
                              x=n.get('x', 0), y=n.get('y', 0), **({'note': note} if note else {}),
                              **({'progress': progress} if progress else {})))
    # Main's hands-on work and the End user's events (plan D39a-D44); stage attribution of the calls is a later package
    mw = main_work.classify_run(ctx)
    uev = main_work.user_events(collect.main_paths(ctx))
    if ctx.mode == 'local' and cut is not None:  # a session running several tasks: only this task's End user events
        uev = [e for e in uev if e[0] >= cut]
    usum = main_work.summary(uev)
    ev_t = [t for t, _k in uev]
    att = []
    if mw['items']:
        ended = collect.resolve_ended(ctx)
        att = [dict(aid=aid, type=a.type, t0=a.t0, t1=a.t1, segments=a.segments,
                    running=collect.agent_running(a, collect.agent_path(ctx, aid), ctx.now, ended=ended))
               for aid, a in agents.items() if not collect.is_main(a) and a.t0 is not None]
        main_work.during(mw['items'], att, acts, ctx.now)  # D48: context in every mode
    if mw['status'] == 'ok':  # D41: stage badge only when unambiguous (degraded / unavailable: no badges)
        main_work.attribute(mw['items'], att, acts, uev)
    for nd in out_nodes:
        nd['hands_on'] = 0
        if nd.get('external') == 'user':
            nd['runs'] = usum['messages']
            nd['user_events'] = usum
        elif nd.get('external') == 'main':
            nd['hands_on'] = mw['hands_on']
            nd['hands_on_denied'] = mw['hands_on_denied']
        else:
            nd['hands_on'] = sum(1 for it in mw['items'] if it['node'] == nd['id'] and not it['denied'])
    # A failed main-line stage whose successor stage started after its end is recovered (smoke FAIL -> debug -> `--remaining`
    # re-runs it under the Tier 1 (`full`) detector, which spans Tier 2); the failure stays in `fails` and the header counters.
    for i, n in enumerate(out_nodes):
        if n['group'] == 'main' and n['state'] == 'failed':
            last = max(acts[n['id']], key=lambda x: x['t'])['t_end']
            if any(x['t'] > last for m in main_ids[main_ids.index(n['id']) + 1:] for x in acts[m]):
                n['state'] = 'done'
    for n in out_nodes:  # R13 (c): acts done but ledger WPs still open -> `partial` (after the recovery above; failed / running stay)
        pg = n.get('progress')
        if n['id'] == 'implement' and n['state'] == 'done' and pg and pg['done'] < pg['total']:
            n['state'] = 'partial'
    # C-COMMIT: a Smoke / Full PASS shows `done` only when the committed validation status backs it (display state only)
    tiers_of = {n['id']: n['committed_tiers'] for n in nodes if n.get('committed_tiers')}
    if ctx.task_dir is not None and not no_testset:
        for n in out_nodes:
            if n['state'] == 'done' and n['id'] in tiers_of and not collect.committed_backed(ctx.task_dir, tiers_of[n['id']]):
                n['state'] = 'failed' if collect.committed_failed(ctx.task_dir, tiers_of[n['id']]) else 'uncommitted'
        for n in out_nodes:  # D44: every testset case of the tier has a committed PASS later than the newest failed act -> done (`fails` and the counters keep the failure)
            if n['state'] == 'failed' and n['id'] in tiers_of:
                ends = [x['t_end'] for x in acts[n['id']] if x.get('failed') and x.get('t_end') is not None]
                if collect.tier_pass_after(ctx.task_dir, tiers_of[n['id']], max(ends) if ends else None):
                    n['state'] = 'done'
    groups = []
    for n in out_nodes:
        if n['state'] == 'running' and n['group'] not in groups:
            groups.append(n['group'])
    cnt = flow.get('counters', {})

    def not_pass(spec):
        c = 0
        for nid in spec.get('nodes', []):
            for x in acts.get(nid, []):
                if x['finished'] and x['failed']:
                    c += 1
        return c

    prn = plan_review_fails(ctx, agents, cnt.get('plan_review_fail'))
    counters = dict(plan_review_fail=prn,
                    code_review_fail=not_pass(cnt.get('code_review_fail', {})),
                    result_review_fail=not_pass(cnt.get('result_review_fail', {})))
    ext = {n['external']: n['id'] for n in nodes if n.get('external')}
    main_id = ext.get('main')
    # the talk edge needs both external nodes (an old flow file without them has no talk / entry edges)
    flow_edges = [e for e in flow.get('edges', []) if e.get('kind') != 'talk' or ('user' in ext and main_id)]
    stat = [dict(count=0, last=None) for _ in flow_edges]

    n_flow = len(flow_edges)

    def ins_of(nid):  # flow.json edges only, never a synthetic bypass edge
        return [(k, e['from']) for k, e in enumerate(flow_edges[:n_flow]) if e['to'] == nid and e['from'] != nid]

    final = act_report

    def carries(k, p, x, used, direct=True):
        """[(rank key, source act)] of activities of `p` that can carry act x over flow edge k (plan D30): a `next` edge
        without evidence keeps the "started before x" fallback; every other edge needs a finished source that ended
        before x, an evidence-key match (`from_re` in the closing report, `from_verdict` = recorded check verdict) and,
        for a `fail` edge without evidence keys, a failed source. An evidence-key source act carries one target act."""
        e = flow_edges[k]
        if e.get('phase_open'):  # the `prep -> implement` next-phase edge: only the act impl_phase says opened a phase
            y = opens.get(id(x))
            return [((3, y['t_end']), y)] if y is not None and any(z is y for z in acts.get(p, [])) else []
        evk = e.get('from_re') or e.get('from_verdict')
        out = []
        for y in acts.get(p, []):
            if direct and e.get('same_re') and not set(re.findall(e['same_re'], final(y))) & set(re.findall(e['same_re'], x['prompt'] or '')):
                continue  # the report names another brief than the one x was dispatched with
            if direct and e.get('immediate') and any(z is not y and z is not x and y['t'] <= z['t'] <= x['t'] and nid2 != p
                                          for nid2, al in acts.items() for z in al):
                continue  # only the act right before x (no other step started in between)
            if evk:
                if y['running'] or (k, id(y)) in used:
                    continue
                ok = _search(e.get('from_re'), final(y), re.M)
                if not ok and e.get('from_verdict') and y['agent'] is not None and not collect.is_main(y['agent']):
                    ok = _recorded_verdict(y['agent']) in e['from_verdict']
                if not ok:
                    continue
            elif e['kind'] == 'fail' and (not y['failed'] or fail_owner.get((k, id(y)), x['aid']) != x['aid']):
                continue  # a failure opens one agent's loop: a later unrelated spawn is not carried by it
            if evk or e['kind'] != 'next':
                if y['running'] or y['t_end'] > x['t']:
                    continue
                out.append(((1, y['t_end']), y))
            else:
                out += [(key, y) for key in _keys([y], x)]
                if y['agent'] is x['agent'] and y['t'] <= x['t'] and y['agent'] is not None and not collect.is_main(y['agent']):
                    out.append(((2, y['t']), y))  # a chained stage of the same agent (e.g. Implement Fix's own fix-verify run)
                if e.get('parallel_s') and x['t'] < y['t'] <= x['t'] + e['parallel_s']:
                    out.append(((0, x['t']), y))  # dispatched together in one MAIN turn (e.g. check review in parallel with smoke)
        return out

    def bypass(nid, x, seen, used, top=True):
        """[(rank key, visited origin, [skipped ids], origin hop edge idx, source act)] reaching `nid` over `next` edges only, through stages that never ran
        (a stage's FAIL / return route is never invented through a stage that did not run), and never through an in-edge
        marked `no_bypass` (an edge the re-plan review must carry by evidence, D47a')."""
        out = []
        for k, p in ins_of(nid):
            if p in seen or flow_edges[k]['kind'] != 'next' or flow_edges[k].get('no_bypass'):
                continue
            if acts.get(p):
                out += [(key, p, [], k, y) for key, y in carries(k, p, x, used, top)]
            else:
                out += [(key, o, sk + [p], hk, y) for key, o, sk, hk, y in bypass(p, x, seen | {p}, used, False)]
        return out

    first_act = min((x for al in acts.values() for x in al), key=lambda a: a['t'], default=None)
    virt = {}  # (origin, target, kind) -> index into flow_edges of a synthetic `bypass` / `entry` edge
    credited = {}  # id(act) -> edge idxs that carried it
    origin_src = {}  # id(act) -> the earlier act that carried it (None: bypass / entry)
    walk_src = {}  # id(act) -> the act a synthetic bypass edge came from (only for _credit_return_origin's walk)
    used = set()  # (edge idx, id(source act)) of evidence-key edges that already carried a target act
    fail_owner = {}  # (fail edge idx without evidence keys, id(failed source act)) -> aid of the agent it carried

    def user_in_window(x):  # D38a: a user event (any kind) in (p, x.t], p = latest end of an earlier act that had ended by x.t,
        # or the latest earlier start when that is older (a message sent while that act ran, which Main stopped for x)
        others = [y for al in acts.values() for y in al if y is not x]
        p = max((y['t_end'] for y in others if y['t_end'] <= x['t']), default=None)
        ps = max((y['t'] for y in others if y['t'] < x['t']), default=None)
        if p is not None and ps is not None:
            p = min(p, ps)
        return any((p is None or t > p) and t <= x['t'] for t in ev_t)

    def synth(o, nid, kind, **extra):
        if (o, nid, kind) not in virt:
            virt[(o, nid, kind)] = len(flow_edges)
            flow_edges.append({'from': o, 'to': nid, 'kind': kind, 'label': '', **extra})
            stat.append(dict(count=0, last=None))
        return virt[(o, nid, kind)]

    for n in nodes:
        ins = ins_of(n['id'])
        if not ins:
            continue
        for x in sorted(acts[n['id']], key=lambda a: a['t']):
            best = None  # (rank key, edge idxs, source act or None); first edge wins ties
            for k, p in ins:
                for key, y in carries(k, p, x, used):
                    if best is None or key > best[0]:
                        best = (key, [k], y)
            if best is None:  # a skipped stage (e.g. plan_review on an EXEMPT task): a direct bypass edge around it
                for key, o, sk, hk, y in bypass(n['id'], x, {n['id']}, used):
                    if best is None or key > best[0]:
                        best = (key, (o, sk, hk), y)
                if best is not None:
                    o, sk, hk = best[1]
                    src = best[2] if (flow_edges[hk].get('from_re') or flow_edges[hk].get('from_verdict')) else None
                    walk_src[id(x)] = best[2]
                    best = (best[0], [synth(o, n['id'], 'bypass', skipped=sk)], None)
                    if src is not None:
                        used.add((hk, id(src)))
                elif main_id and x is not first_act:  # no in-flow cause: work Main (or the user through Main) started
                    best = ((0, 0), [synth(main_id, n['id'], 'entry', by_user=0)], None)
            if best is not None:
                credited[id(x)] = best[1]
                origin_src[id(x)] = best[2]
                if best[2] is not None and (flow_edges[best[1][0]].get('from_re') or flow_edges[best[1][0]].get('from_verdict')):
                    used.add((best[1][0], id(best[2])))
                elif best[2] is not None and flow_edges[best[1][0]]['kind'] == 'fail':
                    fail_owner.setdefault((best[1][0], id(best[2])), x['aid'])
                for k in best[1]:
                    stat[k]['count'] += 1
                    stat[k]['last'] = x
                    if flow_edges[k]['kind'] == 'entry' and user_in_window(x):
                        flow_edges[k]['by_user'] += 1
    _credit_return_origin(flow_edges, stat, credited, origin_src, walk_src, acts,
                          {n['id']: n.get('group') for n in nodes})
    # C-PASS: a main step the debug loop's return edge carried also passed its main-line `next` in-edge P->X when P ran
    # since X's own previous act (the flow moved forward too). Counts / last only; `credited` and position are unchanged.
    grp = {n['id']: n.get('group') for n in nodes}
    for n in nodes:
        own = sorted(acts[n['id']], key=lambda a: a['t']) if n.get('group') == 'main' else []
        for j, x in enumerate(own):
            ks = credited.get(id(x))
            if not ks or flow_edges[ks[0]]['kind'] != 'return' or flow_edges[ks[0]]['from'] != 'dbg_promote_commit':
                continue
            prev = own[j - 1]['t'] if j else None
            # a P act that already carried an earlier act of X (e.g. check review in parallel with the first smoke act) is no source
            carried = {id(origin_src.get(id(z))) for z in own[:j] if origin_src.get(id(z)) is not None}
            for k, p in ins_of(n['id']):
                if flow_edges[k]['kind'] == 'next' and grp.get(p) == 'main' and \
                        any((prev is None or y['t'] > prev) and id(y) not in carried for _key, y in carries(k, p, x, used)):
                    stat[k]['count'] += 1
                    if stat[k]['last'] is None or stat[k]['last']['t'] <= x['t']:
                        stat[k]['last'] = x
                    break
    # WP45 flow continuity: where each non-runner agent activation came from (the edge that carried it, plus the trigger);
    # an entry act that no request names is off-route. Runner and Main acts keep the Runner box's requester attribution.
    act_node = {id(x): nid for nid, al in acts.items() for x in al}
    lab = {n['id']: n['label'] for n in nodes}
    origin = {}
    for nid, al in acts.items():
        for x in sorted(al, key=lambda a: a['t']):
            a = x['agent']
            if id(x) not in credited or a is None or collect.is_main(a) or a.type == 'runner':
                continue
            k = credited[id(x)][0]
            frm = flow_edges[k]['from']
            src = origin_src.get(id(x))
            trig = _trigger(final(src) if src is not None else '', x['prompt'], flow_edges[k], a.type)
            o = dict(frm=frm, trigger=trig, off=False, why='')
            if flow_edges[k]['kind'] == 'entry':
                km = _KEYWORD.match(trig)
                if km:  # a keyword read from Main's own prompt counts only when an earlier finished agent report names it
                    toks = trig.split()
                    def names(y):  # an earlier agent report: its closing text / recorded verdict, or what it said before x started
                        if y is x or y['agent'] is None or collect.is_main(y['agent']) or y['agent'].type == 'runner' or y['t'] >= x['t']:
                            return False
                        txt = collect.text_before(y['path'], x['t']) if y.get('path') else ''
                        if not y['running'] and y['t_end'] <= x['t']:
                            txt += ' ' + final(y) + ' ' + (_recorded_verdict(y['agent']) or '')
                        return all(_names_tok(txt, t, i == 0) for i, t in enumerate(toks))
                    reported = any(names(y) for al2 in acts.values() for y in al2)
                    if not reported:
                        trig = '%s (no open request names it)' % ('main: ' + trig)
                        o.update(trigger=trig, off=True, why='%s was started by main; no agent report names "%s"' % (lab[nid], ' '.join(toks)))
                if o['off']:
                    pass
                elif user_in_window(x) and not trig:
                    o.update(frm=ext.get('user', frm), trigger='user message')
                elif not trig:
                    o.update(trigger=NO_REQUEST, off=True, why='%s was started by main with no request naming it' % lab[nid])
            origin[id(x)] = o
            x['trigger'] = o['trigger']

    def chain(x):
        out, cur, seen = [], x, set()
        while id(cur) in origin and id(cur) not in seen and len(out) < 5:
            seen.add(id(cur))
            o = origin[id(cur)]
            out.append('%s <- %s%s' % (lab[act_node[id(cur)]], lab.get(o['frm'], o['frm']), ' (%s)' % o['trigger'] if o['trigger'] else ''))
            cur = origin_src.get(id(cur))
            if cur is None:
                break
        return out

    for nd in out_nodes:
        mine = [x for x in acts.get(nd['id'], []) if id(x) in origin]
        if not mine:
            continue
        x = max(mine, key=lambda a: a['t'])
        o = origin[id(x)]
        nd['origin'] = dict(frm=o['frm'], frm_label=lab.get(o['frm'], o['frm']), trigger=o['trigger'], off_route=o['off'],
                            why=o['why'], chain=chain(x))
        nd['off_routes'] = sum(1 for y in mine if origin[id(y)]['off'])
    for nd in out_nodes:  # D13: a debug loop that returned here after the node's own last activity names that return
        rets = [st['last'] for e, st in zip(flow_edges, stat) if e['kind'] == 'return' and e['from'] == 'dbg_promote_commit'
                and e['to'] == nd['id'] and st['count'] and st['last'] is not None]
        own = [x['t'] for x in acts.get(nd['id'], [])]
        if nd.get('origin') and rets and max(r['t'] for r in rets) > max(own, default=-1):
            nd['origin'] = dict(nd['origin'], frm='dbg_promote_commit', frm_label=lab['dbg_promote_commit'],
                                trigger='back from the debug loop', off_route=False, why='')
    # Current position: every running step (parallel work items are separate positions; none caused another), else the
    # latest-started step (shown even when idle). Each position highlights only the edge that carried its own activity.
    allacts = [(x['t'], nid, x) for nid, al in acts.items() for x in al]
    runs = {}
    for a in allacts:
        if a[2]['running'] and (a[1] not in runs or a[0] > runs[a[1]][0]):
            runs[a[1]] = a
    curs = sorted(runs.values(), key=lambda a: -a[0]) or ([max(allacts, key=lambda a: a[0])] if allacts else [])
    cur_edges = {k for c in curs for k in credited.get(id(c[2]), ())}
    cur_ids = [c[1] for c in curs]
    into = {synth(main_id, c[1], 'entry', by_user=0) for c in curs  # D46a: Main -> each credited position node
            if main_id and c[1] not in ext.values() and id(c[2]) in credited}
    for n in out_nodes:
        n['current'] = n['id'] in cur_ids
    edges = []
    unobs = {n['id'] for n in out_nodes if n['state'] == 'unobserved'}
    for k, (e, st) in enumerate(zip(flow_edges, stat)):
        latest = max(acts[e['to']], key=lambda a: a['t']) if acts.get(e['to']) else None
        if e['kind'] == 'talk':  # End user -> Main: counts user messages; active while the newest input is the latest news
            allx = [x for al in acts.values() for x in al]
            live = (ev_t and ev_t[-1] > max((x['t'] for x in allx), default=-1)) or any(x['running'] and user_in_window(x) for x in allx)
            st['count'] = usum['messages']
            state = 'active' if live else 'traversed' if st['count'] > 0 else 'idle'
        elif st['last'] is not None and st['last'] is latest and latest['running']:
            state = 'active'
        else:
            state = 'traversed' if st['count'] > 0 else 'idle'
        edges.append(dict(**{'from': e['from'], 'to': e['to']}, kind=e['kind'], label=e.get('label', ''),
                          state=state, count=st['count'], current=k in cur_edges,
                          **({'skipped': e['skipped']} if 'skipped' in e else {}),
                          **({'by_user': e['by_user']} if 'by_user' in e else {}),
                          **({'note': e['note']} if e.get('note') else {}),
                          **({'into_current': k in into} if e['kind'] == 'entry' else {}),
                          **({'unobserved': True} if e.get('skipped') and all(i in unobs for i in e['skipped']) else {})))
    ctx.cache['flow_acts'] = all_acts  # per-node activities, read by collect.stages_data
    return dict(flow=dict(version=flow.get('version', 1), stale=False, drift=[], drift_kind=None, drift_severity=None,
                          drift_nodes=[], nodes=out_nodes, edges=edges,
                          active_groups=groups, position=cur_ids, main_work=main_work.block(mw),
                          runner_work=runner_work.block(ctx, agents, acts, [n['id'] for n in nodes])), counters=counters)
