# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The run's `runner` spawns: on whose behalf, what they ran, status, credited stage (plan R5e D49a-D49e).

`derive` is pure (dict inputs); `block` builds its inputs from collect / flow_state helpers.
"""
import json
import re
import sys
from pathlib import Path

_HERE = str(Path(__file__).resolve().parent)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import collect  # noqa: E402
import main_work  # noqa: E402

_NEXT = re.compile(r'^\W*NEXT:(.*)$')
_WAIT_LINE = re.compile(r'^\s*WAITING ON EXPERIMENT\s+(\S+)(?:\s+[-\u2014]|\s*$)')
_NON_REQ = frozenset(('plan', 'implement', 'resume-debug', 'kernel-design-impl', 'ask-user', 'test-environment', 'check',
                      'debug', 'research', 'red-team'))
_NAMES_RUNNER = re.compile(r'\brunner\b|validation_status\.py|run\s+<task>|run\s+\S*\.laiath/tasks/')
_RUNNER_HEAD = re.compile(r'^runner\s+(\S+)')
_TEAMMATE = re.compile(r'<teammate-message\b[^>]*\bteammate_id="([^"]*)"')
_EXP_PROMPT = re.compile(r'Debug-graph experiment (\S+)')
_CASE = re.compile(r'\b[A-Z]{1,2}\d{2,3}[a-z]?\b')
# labels echo the flag / testset text verbatim: legacy smoke/full and tier0/tier1/tier2 (and `--tier all`)
_TIER_WORDS = ('smoke', 'full', 'tier0', 'tier1', 'tier2', 'prep', 'all')
_FLAGS = {
    '--tier smoke': re.compile(r'--tier\s+smoke\b'),  # legacy
    '--tier full': re.compile(r'--tier\s+full\b'),  # legacy
    '--tier tier0': re.compile(r'--tier\s+tier0\b'),
    '--tier tier1': re.compile(r'--tier\s+tier1\b'),
    '--tier tier2': re.compile(r'--tier\s+tier2\b'),
    '--tier prep': re.compile(r'--tier\s+prep\b'),
    '--tier all': re.compile(r'--tier\s+all\b'),
    '--remaining': re.compile(r'--remaining\b'),
    '--stale': re.compile(r'--stale\b'),
    '--at-base': re.compile(r'--at-base\b'),
}
_FLAG_NEG = re.compile(r"(?<![\w:/-])(?:no|not|never|without|don't|do not|nor)(?![\w-])", re.I)  # not `infra:no-gpu`


def _flag_in(rx, text):
    """`rx` matches `text` outside a negated clause ("No --at-base runs", "do not run --stale")."""
    text = text or ''
    for m in rx.finditer(text):
        head = text[:m.start()]
        cut = max(head.rfind(c) for c in '\n.;!?')
        if not _FLAG_NEG.search(head[cut + 1:]):
            return True
    return False


_NOHUP = re.compile(r'\bnohup\b')
_AMP_END = re.compile(r'(?<![&>])&\s*$')
_VS = re.compile(r'validation_status\.py\s+(\S+)(.*)')
_SPLIT = re.compile(r'&&|\|\||\||;|\n|(?<!>)&(?!>)')
_POLL = frozenset(('sleep', 'tail', 'cat', 'grep', 'head', 'wc', 'ls', 'date', 'echo', 'test', '['))
_BOOK = frozenset(('stamp', 'impact', 'lint', 'summary', 'status', 'integrity', 'redteam'))
_MAIN = frozenset(('run', 'probe', 'promote'))
_REDIR = re.compile(r'>>?\s*([^\s&>][^\s]*)')
_WAIT = re.compile(r'\bwait\b')
_TASK = re.compile(r'\S*\.laiath/tasks/[^\s\'"/]+/?')


_PUNCT = '.,;:)]}>\'"'


def _clean_head(rest):
    return rest.replace('`', '').replace('*', '').strip()


def _request_text(text):
    """The request lines of a report (D49b' rule 1): a line-start WAITING with an id, or a runner-asking NEXT line."""
    out = []
    for ln in (text or '').split('\n'):
        if _WAIT_LINE.match(ln):
            out.append(ln)
            continue
        m = _NEXT.match(ln)
        if not m:
            continue
        rest = _clean_head(m.group(1))
        head = rest.split(None, 1)[0].lower().rstrip(_PUNCT) if rest else ''
        if head not in _NON_REQ and _NAMES_RUNNER.search(m.group(1)):
            out.append(ln)
    return '\n'.join(out)


def _tokens(req, case_ids=None):
    """Tokens of a request text as a set of (kind, value); case ids only from `case_ids` when given (D49b' rule 2)."""
    out = set()
    for c in _CASE.findall(req):
        if case_ids is None or c in case_ids:
            out.add(('case', c))
    for ln in req.split('\n'):
        m = _WAIT_LINE.match(ln)
        if m:
            out.add(('exp', m.group(1).rstrip(_PUNCT)))
            continue
        m = _NEXT.match(ln)
        h = _RUNNER_HEAD.match(_clean_head(m.group(1))) if m else None
        if h:
            v = h.group(1).rstrip(_PUNCT)
            if v and not v.startswith('-') and not _CASE.fullmatch(v) and re.search(r'[\d-]', v):  # an id (exp-1), not a word ('to')
                out.add(('exp', v))
    out |= {('flag', f) for f, rx in _FLAGS.items() if _flag_in(rx, req)}
    return {t for t in out if t[1]}


def _present(tok, prompt):
    kind, v = tok
    if kind == 'case':
        return v in _CASE.findall(prompt)
    if kind == 'flag':
        return _flag_in(_FLAGS[v], prompt)
    return re.search(r'(?<![\w-])' + re.escape(v) + r'(?![\w-])', prompt) is not None


def _segments(text):
    return [x.strip() for x in _SPLIT.split(text or '') if x.strip()]


def _is_poll(text):
    segs = _segments(text)
    return bool(segs) and all(sg.lstrip('\'"').split(None, 1)[0] in _POLL for sg in segs)


def _target(text):
    """stdout log target: skip `2>` style redirects (a digit other than 1 before the operator) and /dev/null."""
    for m in _REDIR.finditer(text):
        if m.start() and text[m.start() - 1].isdigit() and text[m.start() - 1] != '1':
            continue
        t = m.group(1).strip('\'"')
        if t != '/dev/null':
            return t
    return None


def _launches(cmds):
    """(call index, redirect target or None, text after the launch) per launch (D49c')."""
    out = []
    for i, (text, _e, bg) in enumerate(cmds):
        lines = (text or '').split('\n')
        hit = False
        for k, ln in enumerate(lines):
            if _NOHUP.search(ln) or _AMP_END.search(ln):
                hit = True
                out.append((i, _target(ln), '\n'.join(lines[k + 1:])))
        if bg and not hit:
            out.append((i, _target(text or ''), ''))
    return out


def _status(r):
    if r.get('running'):
        return 'running'
    cmds = r.get('cmds') or []
    if cmds:
        pick = [c for c in cmds if not _is_poll(c[0])]
        if (pick or cmds)[-1][1]:
            return 'failed'
    for i, tgt, rest in _launches(cmds):
        later = rest + '\n' + '\n'.join(c[0] or '' for c in cmds[i + 1:])
        if _WAIT.search(later) or (tgt and tgt in later):
            continue
        if tgt is None and i != len(cmds) - 1:
            continue
        return 'background'
    return 'done'


def _calls(cmds):
    """[(sub, args)] per validation_status.py segment, in order."""
    out = []
    for text, _e, _b in cmds:
        for sg in _segments(text):
            m = _VS.search(sg)
            if not m:
                continue
            args = m.group(2)
            i = args.find('>')
            if i >= 0:
                args = re.sub(r'\s\d\s*$', '', args[:i])
            out.append((m.group(1).strip('\'"'), args.replace('"', '').replace("'", '')))
    return out


def _is_book(sub, args):
    return sub in _BOOK or '--help' in args


def _cmd(calls):
    subs = []
    for sub, args in calls:
        s = ' '.join((sub + ' ' + _TASK.sub('<task>', args)).split())
        if not subs or subs[-1] != s:
            subs.append(s)
    return _join(subs)


def _join(subs):
    return ' then '.join(subs[:3]) + (' (+%d)' % (len(subs) - 3) if len(subs) > 3 else '')


def _label(sub, args, tiers):
    toks = args.split()
    pos, tier_v, target, k = [], None, None, 0
    while k < len(toks):
        t = toks[k]
        if t in ('--tier', '--target') and k + 1 < len(toks):
            if t == '--tier':
                tier_v = toks[k + 1]
            else:
                target = toks[k + 1]
            k += 2
            continue
        if t.startswith('--target='):
            target = t[9:]
        elif t.startswith('--tier='):
            tier_v = t[7:]
        elif not t.startswith('-'):
            pos.append(t)
        k += 1
    cid = pos[1] if len(pos) > 1 else None
    if sub != 'run':
        lab = sub
    elif '--at-base' in toks:
        lab = 'at-base baseline' + (' ' + cid if cid else '')
    elif tier_v in _TIER_WORDS:
        lab = tier_v + ' sweep'
    elif '--remaining' in toks:
        lab = 'remaining sweep'
    elif '--stale' in toks:
        lab = 'rerun stale'
    elif cid:
        tr = (tiers or {}).get(cid)
        lab = 'run %s case %s' % (tr, cid) if tr in _TIER_WORDS[:-1] else 'run case ' + cid
    else:
        lab = 'run'
    if target:
        lab += ' for ' + target[:30]
    if '--force' in toks:
        lab += ' (forced)'
    return lab


def _what(r, tiers=None):
    if re.search(r'(?m)^\s*HOST-READY:', r.get('prompt') or ''):  # S0b raw host facts, not the WP-V validation probe
        return 'host readiness'
    calls = _calls(r.get('cmds') or [])
    if calls:
        if any(sub in _MAIN and not _is_book(sub, a) for sub, a in calls):
            calls = [c for c in calls if not _is_book(*c)]
        subs = []
        for sub, args in calls:
            s = _label(sub, args, tiers)
            if not subs or subs[-1] != s:
                subs.append(s)
        return _join(subs)
    allc = '\n'.join(c[0] or '' for c in r.get('cmds') or [])
    prompt = r.get('prompt') or ''
    if re.search(r'cargo\s+build|build[-_]laiath', allc):
        return 'build engine'
    if re.search(r'cargo\s+test', allc):
        return 'cargo test'
    if re.search(r'pytest', allc):
        return 'pytest'
    m = re.search(r'Debug-graph experiment (\S+)', prompt) or re.search(r'\bexp-\d+', prompt)
    if m:
        return 'experiment ' + (m.group(1) if m.re.groups else m.group(0)).rstrip('.,;:)]}>\'"')
    for ln in prompt.split('\n'):
        if ln.strip() and not ln.lstrip().startswith(('SUBTASK:', 'WP-BRIEF:')):
            return ln.strip()[:60]
    return ''


def derive(runners, reports, tiers=None, case_ids=None, report_nodes=None, exp_status=None, node_ids=None):
    """Items (chronological) for `runners`; `for` is decided from the finished `reports` (D49b').

    `report_nodes` {aid: node_id} gives the requester's node; `node_ids` (when given) limits `main_agent`."""
    reqs = []
    for rp in sorted(reports, key=lambda x: x['t_end']):
        req = _request_text(rp.get('text'))
        if req:
            reqs.append((rp, _tokens(req, case_ids)))
    claimed = {}
    out = []
    for r in sorted(runners, key=lambda x: x['t']):
        prompt = r.get('prompt') or ''
        cand = [x for x in reqs if x[0]['t_end'] <= r['t']]
        fr, fa, why, exp = 'unknown', None, '', None
        if cand:
            rp, toks = cand[-1]
            done = claimed.setdefault(rp['aid'], set())
            fresh = [t for t in toks if t not in done and _present(t, prompt)]
            if fresh:
                done |= set(fresh)
                fr, fa, why = rp['type'], rp['aid'], '%s %s NEXT: %s' % (rp['type'], rp['aid'], ' '.join(sorted(t[1] for t in fresh)))
                exp = next((t[1] for t in sorted(fresh) if t[0] == 'exp'), None)
        if fr == 'unknown':
            tm = r.get('teammate_from')
            if not prompt.strip():
                why = 'no first prompt'
            elif tm and tm != 'team-lead':
                why = 'teammate message from %s, not Main' % tm
            else:
                fr = 'main'
                flags = [f for f, rx in _FLAGS.items() if _flag_in(rx, prompt)]
                why = ('main: %s (no open request names it)' % ' '.join(flags)) if flags else \
                    'main: dispatched by Main, no request names it'
        if exp is None:
            m = _EXP_PROMPT.search(prompt)
            exp = m.group(1).rstrip(_PUNCT) if m else None
        if fr == 'main':
            fnode = 'main_agent' if node_ids is None or 'main_agent' in node_ids else None
        else:
            fnode = (report_nodes or {}).get(fa) if fa else None
        out.append(dict(t=r['t'], aid=r['aid'], **{'for': fr}, for_aid=fa, for_why=why, for_node=fnode, what=_what(r, tiers),
                        cmd=_cmd(_calls(r.get('cmds') or [])), status=_status(r), nodes=list(r.get('nodes') or []),
                        exp=exp, exp_running=bool(exp and (exp_status or {}).get(exp) == 'running'), prompt=prompt[:400]))
    return out


def _exp_status(task_dir):
    """{experiment id: status} over every <task_dir>/debug-graph*.json `experiments[]` (bad JSON skipped)."""
    out = {}
    if not task_dir:
        return out
    for p in sorted(Path(task_dir).glob('debug-graph*.json')):
        try:
            for e in json.loads(p.read_text(encoding='utf-8')).get('experiments') or []:
                if isinstance(e, dict) and e.get('id') is not None:
                    out[str(e['id'])] = e.get('status')
        except Exception:
            continue
    return out


def block(ctx, agents, acts, node_ids):
    """flow.runner_work (D49a): counts over all runners, items newest first, at most main_work.MAX_ITEMS."""
    import flow_state  # lazy: flow_state imports this module
    ended = collect.resolve_ended(ctx)
    runners, reports = [], []
    for aid, a in agents.items():
        if collect.is_main(a):
            continue
        path = collect.agent_path(ctx, aid)
        running = collect.agent_running(a, path, ctx.now, ended=ended)
        if a.type == 'runner':
            if a.t0 is None:
                continue
            bash = _bash_inputs(a)
            calls = flow_state._bash_calls(a)
            cmds = [(flow_state._cmd_text(c[1]), bool(c[2]), bool(len(bash) == len(calls) and (bash[k] or {}).get('run_in_background')))
                    for k, c in enumerate(calls)]
            nodes = [nid for nid in node_ids if any(x['aid'] == aid for x in acts.get(nid, ()))]
            prompt = collect.first_prompt(path)
            tm = _TEAMMATE.search(prompt or '')
            runners.append(dict(aid=aid, t=a.t0, prompt=prompt, cmds=cmds, running=running, nodes=nodes,
                                teammate_from=tm.group(1) if tm else None))
        elif a.t1 is not None and not running:
            text = collect.handback(a)
            if text is None:
                text = collect.last_text(path) if path else ''
            reports.append(dict(aid=aid, type=a.type, t_end=a.t1, text=text))
    td = getattr(ctx, 'task_dir', None)
    tiers = {k: v.get('tier') for k, v in collect._testset(td).items()} if td else {}
    report_nodes = {}
    for rp in reports:
        best = None
        for nid in node_ids:
            for x in acts.get(nid, ()):
                if x['aid'] == rp['aid'] and (best is None or x['t'] >= best[0]):
                    best = (x['t'], nid)  # a tie on t keeps the node latest in node_ids
        if best:
            report_nodes[rp['aid']] = best[1]
    items = derive(runners, reports, tiers=tiers, case_ids=set(collect._testset(td)) if td else None,
                   report_nodes=report_nodes, exp_status=_exp_status(td), node_ids=set(node_ids))
    by_for, by_status, by_stage, by_for_node = {}, {}, {}, {}
    for it in items:
        fn = it.get('for_node')
        if fn:
            e = by_for_node.setdefault(fn, {'count': 0, 'running': 0})
            e['count'] += 1
            e['running'] += 1 if it['status'] == 'running' or it.get('exp_running') else 0
        by_for[it['for']] = by_for.get(it['for'], 0) + 1
        by_status[it['status']] = by_status.get(it['status'], 0) + 1
        for nid in it['nodes'] or ['']:
            by_stage[nid] = by_stage.get(nid, 0) + 1
    items.sort(key=lambda i: -i['t'])
    reason = _infra_reason(td, ctx.now)
    if reason and items:
        targets = [i for i in items if i['status'] == 'running'] or [items[0]]
        for it in targets:
            it['infra'] = reason
            if it.get('for_node') in by_for_node:
                by_for_node[it['for_node']]['infra'] = True
    out = dict(count=len(items), truncated=max(0, len(items) - main_work.MAX_ITEMS), by_for=by_for, by_status=by_status,
                by_stage=by_stage, by_for_node=by_for_node,
                exp_running=sum(1 for i in items if i.get('exp_running')), items=items[:main_work.MAX_ITEMS])
    if reason:
        out['infra'] = reason
    return out


def _rebooted_reason(inf):
    """Red runner reason for a remote GPU host rebooted by someone else (C-INFRA reboot_by / boot ids)."""
    old, new = str(inf.get('boot_id_baseline') or '?')[:8], str(inf.get('boot_id') or '?')[:8]
    rb = inf.get('reboot_by') if isinstance(inf.get('reboot_by'), dict) else {}
    if rb.get('unreadable') is not None or not rb:
        who = f"reboot origin unreadable: {rb.get('unreadable') or 'no evidence'}"
    else:
        who = f"reboot by {rb.get('user') or '?'} from {rb.get('from') or '?'} at {rb.get('at') or '?'}"
    return f"GPU host rebooted by someone else: boot {old} -> {new}; {who}; run aborted, no recover"


def _infra_reason(td, ctx_now):
    inf = collect.infra_state(td)
    if not inf:
        return None
    st = inf['state']
    n = collect._int(inf.get('consecutive_failures')) or 0
    if st == 'sync-failed' and n < 3:
        return None
    if st == 'recovering':
        upd = collect._its(inf.get('updated'))
        if upd is None or ctx_now - upd <= collect.RECOVER_STALE_S:
            return None  # a fresh recovery is in progress (A13): not red
    if st not in ('sync-failed', 'target-down', 'recovering', 'abort'):
        return None
    kind = inf.get('kind') or st
    if kind == 'host-rebooted':
        return _rebooted_reason(inf)
    r = f"stalled / infrastructure failure: {kind} since {collect._hhmm(inf.get('since'))}, {n} consecutive probe/sync failures"
    if st == 'abort' and inf.get('abort_reason'):
        r += f"; aborted: {inf['abort_reason']}"
    return r


def _bash_inputs(agent):
    return [inp or {} for _t, name, inp, _m in agent.seq if name == 'Bash']
