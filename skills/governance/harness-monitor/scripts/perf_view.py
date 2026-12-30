# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Perf profiling / tuning view for the harness monitor (snapshot key `perf`).

Pure and read-only (stdlib only; never imports epic.py: a monitor sparse checkout carries this directory only).
Source: the epic parent's `handoff.json` perf entry (`perf.metrics[]`: id, ctx, unit, bound, min, measured, pct, met;
`perf.followup.rounds[]`: metric, optimize, profiled, table, met, run{state, before[], after[], commit}) and the perf
child task's `platform-derived.json` (roofline bounds, prefill clock / chunk). No value is invented: a field the files
do not carry stays None and the page shows `-`.

Per metric the section reports: roofline bound, target (min, % of the bound), measured, % of roofline now, gap to the
roofline (100 - pct), gap to the target, and the first measured % (round 1 `before`) so the page can show how far
the tuning moved the point.
"""
import importlib
import json
import os
import re
import shlex
import sys
from pathlib import Path

SCHEMA = 'laiath.monitor-perf/v1'
STEPS = (('basis', 'Speed limit'), ('baseline', 'Baseline speed'), ('profile', 'Find hotspots'),
         ('optimize', 'Tune kernels'), ('verify', 'Re-measure'), ('exit', 'Goal reached?'))
TIPS = dict(
    basis='Roofline speed limit for this box and model (platform-derived.json).',
    baseline='Speed measured before any tuning round.',
    profile="Profile the slowest kernels of the current round's phase.",
    optimize='Run the kernel tuning workflow on the top hotspot.',
    verify="Measure speed again after the round; 'plateau n/3' counts rounds in a row without a gain, 3 stops the loop.",
    exit='Loop exit: open = still going, exhausted = every target met, plateau = stopped after 3 rounds without a gain, '
         'capped = both phases used 5 rounds, stopped = user stopped, undetermined = state could not be read.')
_MAX_HOT = 8
_MAX_HOT_RANKED = 16
_MAX_TABLE_BYTES = 65536


def empty():
    return dict(present=False, schema=SCHEMA, task=None, lost_pp=LOST_PP, source=None, steps=[], basis=None, metrics=[], rounds=[],
                hotspots=dict(path=None, rows=[]), phases=None, loop=None, verdict=None, warnings=[], ledger=[],
                inprogress=None, progress=None,
                accept=dict(present=False, speculative=False, reason=None, width=None, basis_accept_len=None, by_point={}),
                reuse=dict(present=False, reason=None, path=None, ops=[], current=None, current_reason=None, decisions=[]),
                workflow=dict(present=False, reason='no perf entry'),
                kernels=dict(present=False, reason='no perf entry', runs=[]))


def _read(p):
    try:
        p = Path(p)
        if not p.is_file():
            return None
        with open(p, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None


def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _f(v):
    """float() like stage_io (accepts YAML-quoted numbers and bool); None when not convertible."""
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _pct(v, bound):
    v, bound = _num(v), _num(bound)
    return round(v / bound * 100, 1) if v is not None and bound else None


def _child_stage(td):
    """`meta.stage_id` of a perf stage child (task.json `parent` + `meta.session == 'perf'`), else None."""
    tj = _read(Path(td) / 'task.json') if td else None
    tj = tj if isinstance(tj, dict) else {}
    meta = tj.get('meta') if isinstance(tj.get('meta'), dict) else {}
    sid = meta.get('stage_id')
    return sid if tj.get('parent') and meta.get('session') == 'perf' and isinstance(sid, str) else None


def _find_perf_entry(parent, task, epic=True, stage=None):
    """C1: the perf entry naming `task` (its `perf` key absent or a dict). C1b: a bound perf child whose task.json
    names `stage` (`meta.stage_id`) gets the `stage`/perf entry with no task or its own task, whatever its status or
    skip key: `epic.py perf-followup` binds the child the same way (`_session_ctx`: stage + session) and writes its
    rounds there, also into a task-less `skipped` entry left by a stage reorder. C2: a bound child (`epic=False`) no
    entry names gets None. C3: epic bound: the first non-skip stage entry still `pending` is the live one; it is
    returned only when it is a perf entry, else None. A perf entry carries no `perf` dict until the first
    `epic.py perf-followup` record, and `epic create` writes every stage `pending`, so the first pending is live."""
    h = _read(Path(parent) / 'handoff.json')
    stages = [e for e in (h.get('stages') if isinstance(h, dict) else None) or [] if isinstance(e, dict)]

    def _ok(e):
        return e.get('session') == 'perf' and (e.get('perf') is None or isinstance(e.get('perf'), dict))
    for e in stages:
        if task and e.get('task') == task and _ok(e):
            return e
    if stage:
        for e in stages:
            if e.get('stage') == stage and e.get('task') in (None, task) and _ok(e):
                return e
    if not epic:
        return None
    for e in stages:
        if 'skip' not in e and e.get('status') == 'pending':
            return e if _ok(e) else None
    return None


def _hotspots(path, roots, section='first'):
    """First data rows of the round's profiling table (a markdown table); [] when unreadable.
    A file that carries several `Ranked Hotspot Table` sections reads the first (default) or the last one."""
    if not isinstance(path, str) or not path:
        return []
    cand = [Path(path)] if Path(path).is_absolute() else [Path(r) / path for r in roots]
    for c in cand:
        try:
            if c.is_file() and c.stat().st_size <= _MAX_TABLE_BYTES:
                lines = c.read_text(encoding='utf-8', errors='replace').splitlines()
                break
        except OSError:
            continue
    else:
        return []
    heads = [i + 1 for i, ln in enumerate(lines)
             if ln.lstrip().startswith('#') and 'ranked hotspot table' in ln.lower()]
    start = (heads[-1] if section == 'last' else heads[0]) if heads else None
    if start is not None:  # only the ranked table under that heading, in file order
        sect = []
        for ln in lines[start:]:
            if ln.strip().startswith('|'):
                sect.append(ln)
            elif sect or ln.lstrip().startswith('#'):
                break
        lines = sect
    rows = [[x.strip() for x in ln.strip().strip('|').split('|')] for ln in lines if ln.strip().startswith('|')]
    rows = [r for r in rows if not all(set(x) <= set('-: ') for x in r)]
    return rows[:(_MAX_HOT_RANKED if start is not None else _MAX_HOT) + 1]  # header + rows


def _candidates(rows):
    """One entry per data row: rank cell and kind (candidate / skip / artifact)."""
    out = []
    for r in rows[1:]:
        rk = (r[0] if r else '').strip().lower()
        out.append(dict(rank=r[0] if r else '', kind=rk if rk in ('skip', 'artifact') else 'candidate'))
    return out


_TRUST_MIN_RUNS = 3     # epic.PERF_TRUST_MIN_RUNS (env LAIATH_PERF_TRUST_MIN_RUNS overrides, as in epic)
_TRUST_FLAGS = ('heatsoak', 'invalid', 'low-n')   # epic._TRUST_REASONS minus single-run / overlap


def _side_trust(x):
    """Reason a recorded round side (a run.before / run.after point) is not a trusted median, else None.
    Same rule as epic._side_untrusted: a run flag (`flagged`) or fewer than the minimum runs (`n`, default 1)."""
    if not isinstance(x, dict):
        return None
    if x.get('flagged') in _TRUST_FLAGS:
        return x['flagged']
    try:
        need = max(1, int(os.environ.get('LAIATH_PERF_TRUST_MIN_RUNS') or _TRUST_MIN_RUNS))
    except ValueError:
        need = _TRUST_MIN_RUNS
    try:
        n = int(x.get('n') if x.get('n') is not None else 1)
    except (TypeError, ValueError):
        n = 1
    return 'single-run' if n < need else None


def _side_logs(side):
    """{point id: run_log basename} of the entries of a recorded round side that name one."""
    return {x['id']: re.split(r'[\\/]', x['run_log'])[-1] for x in side or []
            if isinstance(x, dict) and isinstance(x.get('run_log'), str) and x['run_log']}


def _wall_sum(side, mid, key):
    """Count `key` (wall_filtered / wall_unknown, written by epic._trust_fields) of the round metric's side entry."""
    x = next((y for y in side or [] if isinstance(y, dict) and y.get('id') == mid), None)
    try:
        return int(x.get(key) or 0) if x else 0
    except (TypeError, ValueError):
        return 0


def _rows(rounds, metrics):
    out = []
    by_id = {m['id']: m for m in metrics}
    for i, r in enumerate(rounds, 1):
        run = r.get('run') if isinstance(r.get('run'), dict) else {}
        mid = r.get('metric')
        bound = (by_id.get(mid) or {}).get('bound')

        def at(key):
            x = next((y for y in run.get(key) or [] if isinstance(y, dict) and y.get('id') == mid), None)
            return (_num(x.get('measured')), _num(x.get('pct')) if x.get('pct') is not None else _pct(x.get('measured'), bound)) if x else (None, None)
        bm, bp = at('before')
        am, ap = at('after')
        ax = next((y for y in run.get('after') or [] if isinstance(y, dict) and y.get('id') == mid), None)
        a_un = str(ax['unmeasured']) if isinstance(ax, dict) and ax.get('unmeasured') else None
        now_m = now_p = None  # current measurement, only for an integrated round with no recorded after
        if ap is None and a_un is None and run.get('state') == 'integrated' and by_id.get(mid):
            now_m, now_p = _num(by_id[mid].get('measured')), _num(by_id[mid].get('pct'))
        out.append(dict(n=i, metric=mid, optimize=r.get('optimize'), profiled=r.get('profiled') is True,
                        now=now_m, now_pct=now_p,
                        table=r.get('table') if isinstance(r.get('table'), str) else None,
                        state=run.get('state') if run else None, commit=run.get('commit') if run else None,
                        before=bm, before_pct=bp, after=am, after_pct=ap, after_unmeasured=a_un,
                        run_before={x['id']: _num(x.get('pct')) for x in run.get('before') or [] if isinstance(x, dict)},
                        run_after={x['id']: _num(x.get('pct')) for x in run.get('after') or [] if isinstance(x, dict)},
                        run_before_log=_side_logs(run.get('before')), run_after_log=_side_logs(run.get('after')),
                        wall_filtered=_wall_sum(run.get('after'), mid, 'wall_filtered'),
                        wall_unknown=_wall_sum(run.get('after'), mid, 'wall_unknown'),
                        trust_before={x['id']: _side_trust(x) for x in run.get('before') or [] if isinstance(x, dict)},
                        trust_after={x['id']: _side_trust(x) for x in run.get('after') or [] if isinstance(x, dict)},
                        gain_pct=round(ap - bp, 1) if ap is not None and bp is not None else None,
                        met=r.get('met') if isinstance(r.get('met'), bool) else None, at=r.get('at')))
    return out


def _blocked_why(raw, row, metrics, loop):
    """Why `epic.py perf-followup` refuses an integrated round with no recorded after, or None.

    Loop state blocked wins; else the epic regression refusal replicated from the current measurements."""
    if isinstance(loop, dict) and loop.get('state') == 'blocked':
        return f"loop blocked: {loop.get('reason') or 'no reason recorded'}"
    run = raw.get('run') if isinstance(raw.get('run'), dict) else {}
    if run.get('regression_accepted') is not None:
        return None
    by_id = {m['id']: m for m in metrics or []}
    for b in run.get('before') or []:
        c = by_id.get(b.get('id')) if isinstance(b, dict) else None
        bp, cp = _num(b.get('pct')) if isinstance(b, dict) else None, _num(c.get('pct')) if c else None
        if bp is not None and cp is not None and cp < bp:
            return (f"loop blocked: optimization regressed {b['id']} {bp:g}% -> {cp:g}%: ask the user to "
                    "revert (--run-result reverted) or keep it (--accept-regression --quote)")
    return None


_DEC_TAIL_READ = 1 << 20
_dec_cache = {}   # one ledger tail per (path, mtime_ns, size); `hits` caches lookups by decision id
_git_cache = {}


def _epoch(ts):
    """Epoch seconds of an ISO-8601 stamp (`...Z` ok); None when not parseable."""
    if not isinstance(ts, str) or not ts:
        return None
    try:
        from datetime import datetime, timezone
        d = datetime.fromisoformat(ts.replace('Z', '+00:00'))
        return (d if d.tzinfo else d.replace(tzinfo=timezone.utc)).timestamp()
    except ValueError:
        return None


def _git_subject(root, sha):
    """(subject, reason): first line of the commit message via `git log -1 --format=%s`, cached per sha."""
    if not sha:
        return None, 'no commit recorded'
    if not root:
        return None, 'no repo root'
    key = (str(root), sha)
    if key not in _git_cache:
        try:
            import subprocess
            r = subprocess.run(['git', '-C', str(root), 'log', '-1', '--format=%s', sha], capture_output=True,
                               text=True, timeout=10)
            out = r.stdout.strip()
            _git_cache[key] = (out, None) if r.returncode == 0 and out else (None, 'commit not found in the repo')
        except Exception:
            _git_cache[key] = (None, 'git unavailable')
    return _git_cache[key]


def _decision(root, did):
    """Latest ledger row of decision `did` from `<root>/.laiath/.option-pipeline/ledger.jsonl`: (record, reason)."""
    if not did:
        return None, 'no decision id'
    if not root:
        return None, 'no repo root'
    p = Path(root) / '.laiath' / '.option-pipeline' / 'ledger.jsonl'
    try:
        st = p.stat()
        key = (str(p), st.st_mtime_ns, st.st_size)
        if _dec_cache.get('key') != key:
            with open(p, 'rb') as f:
                f.seek(max(0, st.st_size - _DEC_TAIL_READ))
                lines = f.read().decode('utf-8', 'replace').splitlines()
            _dec_cache.clear()
            _dec_cache.update(key=key, lines=lines, hits={})
    except OSError:
        return None, 'decision ledger not readable'
    hits = _dec_cache['hits']
    if did in hits:
        return hits[did]
    hits[did] = _decision_scan(_dec_cache['lines'], did)
    return hits[did]


def _decision_scan(lines, did):
    """Latest record of `did` among ledger lines: (record, reason)."""
    found = None
    for ln in lines:
        if did not in ln:
            continue
        try:
            d = json.loads(ln).get('decision')
        except (ValueError, AttributeError):
            continue
        if isinstance(d, dict) and d.get('id') == did:
            found = d
    return (found, None) if found else (None, f'{did} not in the decision ledger')


_WHY_CLASS = {'noise': 'noise', 'off-path': 'not on changed path', 'trade-off': 'real, outweighed'}
LOST_PP = 0.5   # epic.WHY_LOST_PP: a point below this many pp is lost beyond the cut-off; between 0 and it, "within"


def _ab_mark(item, ab, rel, measured):
    """A/B coverage of one lost-beyond point of a noise why (display only; rel = round change in percent of before)."""
    lo, hi = (_num(ab.get('lo_pct')), _num(ab.get('hi_pct'))) if isinstance(ab, dict) else (None, None)
    if lo is None or hi is None or rel is None:
        item['ab_missing'] = True
        return
    item.update(ab_lo=lo, ab_hi=hi, rel=round(rel, 1))
    arm = _num(ab.get('a_run_median'))
    if arm is not None:
        item.update(ab_run_median=arm, before_measured=measured, ab_unit=str(ab.get('unit') or 'tok/s'))
    if hi < 0:
        item['ab_loss'] = True      # legacy row: the interval itself is below 0
        return
    item['ab_covers'] = lo <= rel
    item['ab_edge'] = abs(rel - lo) < 1.0


def _accepted_reason(root, did):
    """Why a regression was accepted, from decision `did`: tier.reason, else reason, else subject.

    A missing record or one with no reason gives an explicit `no reason recorded in <did>` so a bare acceptance shows as a gap."""
    rec, why = _decision(root, did)
    if not rec:
        return f'no reason recorded in {did} ({why})'
    tier = rec.get('tier') if isinstance(rec.get('tier'), dict) else {}
    for v in (tier.get('reason'), rec.get('reason'), rec.get('subject')):
        if isinstance(v, str) and v.strip():
            return v.strip()
    return f'no reason recorded in {did}'


def _link_kernel(kruns, used, raw, run):
    """KO run of a round: the unused run whose end time falls in [round.at, run.result_at] (open end while pending)."""
    lo, hi = _epoch(raw.get('at')), _epoch(run.get('result_at'))
    if lo is None:
        return None
    for r in kruns:
        mt = _num(r.get('mtime'))
        if r.get('run_id') in used or mt is None or mt < lo or (hi is not None and mt > hi):
            continue
        used.add(r.get('run_id'))
        return r
    return None


def _pp(a, b):
    return round(a - b, 1) if a is not None and b is not None else None


def _ledger(rounds_raw, rows, kernels, metrics=None, loop=None, root=None):
    """One row per loop round (newest last): target, kernel gain, end-to-end gain, verdict and reason, read-only.

    A value not recorded yet is None with a one-word reason in `<key>_reason`, never a guess.
    `now_pct`/`now` carry the current measurement of an integrated round's metric when no after is recorded."""
    kall = [r for r in ((kernels or {}).get('runs') or []) if isinstance(r, dict)]
    kruns = {r.get('round'): r for r in kall if r.get('round')}
    used = {r.get('run_id') for r in kruns.values()}
    cnt = {'prefill': 0, 'decode': 0}
    out = []
    for raw, row in zip(rounds_raw, rows):
        ph = _phase(row['metric'])
        run = raw.get('run') if isinstance(raw.get('run'), dict) else {}
        opt, st = row['optimize'], row['state']
        label = None
        if opt == 'run':
            cnt[ph] += 1
            label = ('P' if ph == 'prefill' else 'D') + str(cnt[ph])
        kr = kruns.get(label)
        if kr is None and opt == 'run':
            kr = _link_kernel(kall, used, raw, run)
        reason = None
        if opt == 'run':
            if st == 'integrated':
                if row['after_pct'] is None and not row.get('after_unmeasured'):
                    verdict = 'open'
                    reason = ((_blocked_why(raw, row, metrics, loop) or 'awaiting run-result record')
                              if row.get('now_pct') is not None else 'awaiting re-measure')
                elif run.get('regression_accepted'):
                    verdict = 'accepted-regression'
                elif row['gain_pct'] is not None and row['gain_pct'] < 0:
                    verdict, reason = 'open', 'regression awaiting the user answer'
                else:
                    verdict = 'accepted'
            elif st in ('not-integrated', 'reverted'):
                verdict, reason = 'dropped', run.get('reason') or f'{st} (no reason recorded)'
            else:
                verdict, reason = 'open', 'awaiting run-result'
        elif opt in ('declined', 'waived'):
            verdict, reason = opt, raw.get('reason') or 'user answer, no reason recorded'
        elif opt == 'next':
            verdict, reason = 'skipped', raw.get('reason') or 'moved on without optimizing this point'
        else:
            verdict, reason = 'none', raw.get('reason') or 'no optimization offered'
        speed = kr.get('speedup') if kr else None
        why_speed = None if speed is not None else (
            'not tuned' if opt != 'run' else (kr.get('speed_reason') if kr else 'no run'))
        commit = run.get('commit') if isinstance(run.get('commit'), str) and run.get('commit') else None
        # optimization list fields (display only)
        ra = run.get('regression_accepted') if isinstance(run.get('regression_accepted'), dict) else None
        accepted_by = None
        accepted_reason = None
        if ra:
            accepted_by = ra.get('decision') or (f'user: "{ra["user_quote"]}"' if ra.get('user_quote') else None)
            if isinstance(ra.get('decision'), str) and ra['decision']:
                accepted_reason = _accepted_reason(root, ra['decision'])
        why = None
        # why is rendered only for an accepted-regression round (open / reverted / accepted rounds show none)
        if ra and isinstance(ra.get('why'), dict) and verdict == 'accepted-regression':
            w = ra['why']
            ev = [dict(text=str(x.get('text')), src=str(x.get('src') or '')) for x in (w.get('evidence') or [])
                  if isinstance(x, dict) and x.get('text')]
            if w.get('class') in _WHY_CLASS and ev:
                why = dict(cls=w['class'], label=_WHY_CLASS[w['class']], evidence=ev,
                           backfilled=str(w.get('provenance') or '').startswith('backfilled'),
                           provenance=w.get('provenance'), lost=[], gained=[])
        side, regressed = [], []
        bmap = {x.get('id'): x for x in run.get('before') or [] if isinstance(x, dict)}
        amap = {x.get('id'): x for x in run.get('after') or [] if isinstance(x, dict)}
        for pid, b in bmap.items():
            a = amap.get(pid)
            d = _pp(_num(a.get('pct')), _num(b.get('pct'))) if a else None
            if d is not None and d < 0:
                regressed.append(pid)
            if pid != row['metric']:
                ent = dict(id=pid, before_pct=_num(b.get('pct')), after_pct=_num(a.get('pct')) if a else None,
                           delta_pp=d)
                un = a.get('unmeasured') if a else b.get('unmeasured')
                if un:
                    ent['unmeasured'] = str(un)
                elif a and _num(a.get('pct')) is not None and b.get('unmeasured'):
                    ent['before_unmeasured'] = str(b['unmeasured'])
                side.append(ent)
        if why:
            hist = ra['why_history'] if isinstance(ra.get('why_history'), list) else []
            why['history_n'] = len(hist)
            why['superseded_by'] = next((h.get('superseded_by') for h in reversed(hist) if isinstance(h, dict)
                                         and h.get('superseded_by')), None) if hist else None
            why['no_pct'] = []
            abm = {x.get('id'): x for x in (ra['why'].get('ab') or []) if isinstance(x, dict)}
            for pid, b in bmap.items():
                a = amap.get(pid)
                bp, ap = _num(b.get('pct')), _num(a.get('pct')) if a else None
                d = _pp(ap, bp)
                if d is None:
                    why['no_pct'].append(pid)
                elif d < 0:
                    item = dict(id=pid, delta_pp=d, within=d > -LOST_PP)
                    if why['cls'] == 'noise' and not item['within']:
                        _ab_mark(item, abm.get(pid), (ap - bp) / bp * 100 if bp else None, _num(b.get('measured')))
                    why['lost'].append(item)
                elif d >= LOST_PP:
                    why['gained'].append(dict(id=pid, delta_pp=d))
        if verdict == 'accepted-regression':
            reason = f"regression on {', '.join(regressed) or 'no point'} accepted ({accepted_by or 'no record'})"
        did = raw.get('decision') if isinstance(raw.get('decision'), str) and raw.get('decision') else None
        quote = raw.get('user_quote') if isinstance(raw.get('user_quote'), str) and raw.get('user_quote') else None
        rec, why_alt = _decision(root, did)
        alts = [dict(id=a.get('id'), summary=a.get('summary'), chosen=a.get('id') == rec.get('chosen'))
                for a in (rec.get('alternatives') or []) if isinstance(a, dict)] if rec else []
        if not did and quote:
            why_alt = 'user answer, no decision record'
        subj, why_how = _git_subject(root, commit) if opt == 'run' else (None, 'no optimization run')
        out.append(dict(
            category=('kernel tune' if kr else 'code change') if opt == 'run' else None,
            how=subj, how_reason=None if subj else why_how,
            side=side, delta_pp=_pp(row['after_pct'], row['before_pct']),
            tok_s=dict(before=_num((bmap.get(row['metric']) or {}).get('measured')),
                       after=_num((amap.get(row['metric']) or {}).get('measured'))),
            accepted_by=accepted_by, accepted_reason=accepted_reason if verdict == 'accepted-regression' else None,
            accepted_why=why,
            decision=did or (f'user: "{quote}"' if quote else None),
            alternatives=alts, alternatives_reason=None if alts else (why_alt or 'record has no alternatives'),
            table=row.get('table'), run_reason=run.get('reason') if isinstance(run.get('reason'), str) else None,
            kernel_run=kr.get('run_id') if kr else None,
            n=row['n'], metric=row['metric'], phase=ph, kind=label,
            target=kr.get('kernel') if kr else None,
            target_reason=None if kr and kr.get('kernel') else ('not tuned' if opt != 'run' else (kr.get('kernel_reason') if kr else 'no run')),
            kernel_speedup=speed, kernel_speedup_reason=why_speed,
            before_pct=row['before_pct'], after_pct=row['after_pct'],
            before=row['before'], after=row['after'],
            now_pct=row.get('now_pct'), now=row.get('now'),
            after_reason=None if row['after_pct'] is not None else (f"unmeasured: {row['after_unmeasured']}" if row.get('after_unmeasured') else 'not tuned' if opt != 'run' else (
                ('not recorded (current measurement shown)' if row.get('now_pct') is not None else 'awaiting re-measure')
                if st in ('integrated', 'reverted') else
                'kept before' if st == 'not-integrated' else 'awaiting run-result')),
            verdict=verdict, reason=reason,
            commit=commit[:9] if commit and verdict in ('accepted', 'accepted-regression', 'open') else None))
    return out


_REUSE_FILE = 'perf-reuse-ledger.md'
_REUSE_NO_KO = {0: 'route', 1: 'small update', 2: 'port a KO asset', 3: 'write with KO skills'}
_REUSE_KO = {4: 'lite', 5: '6', 6: '10', 7: '>10'}   # KO budget per level (laiath-kernel-reuse-levels.md section 2)


def _reuse_level(cell):
    """(level 'G<n>', n, reason): the first G0-G7 token of `cell`."""
    m = re.search(r'\bG([0-7])\b', cell if isinstance(cell, str) else '', re.I)
    return (f'G{m.group(1)}', int(m.group(1)), None) if m else (None, None, 'no G0-G7 in level cell')


def _reuse_route(n, cell=''):
    """(ko, budget, route text) of level `n`; G7 with a number in the cell (`G7 (14)`) gives that budget."""
    if n is None:
        return None, None, None
    if n < 4:
        return False, None, f'no KO · kernel-design-impl (G{n} {_REUSE_NO_KO[n]})'
    budget = _REUSE_KO[n]
    if n == 7:
        m = re.search(r'G7\s*\(?\s*(\d+)', cell or '', re.I)
        budget = m.group(1) if m else budget
    return True, budget, f'KO {"lite" if budget == "lite" else "budget " + budget}'


def _reuse_val(cell):
    """(number, reason) of a cell like `82`, `75 %`, `1.2 ms`; None + reason when empty or not a number."""
    s = re.sub(r'(?i)\s*(%|ms)\s*$', '', (cell or '').strip())
    if not s or s in ('-', '—'):
        return None, 'empty'
    v = _fnum(s)
    return (v, None) if v is not None else (None, f'not a number: {cell.strip()[:20]}')


def _reuse_ledger(td):
    """(rows, reason) of `<td>/perf-reuse-ledger.md`: the first markdown table with `op` and `level` columns, by name.

    One row per op (the last row of an op wins, `rows_seen` counts them). A cell that does not parse gives None and
    `<field>_reason`; round cells are resolved by `_reuse` (`round_cell`)."""
    if not td:
        return [], f'no {_REUSE_FILE} in task dir'
    p = Path(td) / _REUSE_FILE
    try:
        lines = p.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError:
        return [], f'no {_REUSE_FILE} in task dir'
    cells = [[c.strip() for c in ln.strip().strip('|').split('|')] if ln.strip().startswith('|') else None for ln in lines]
    head = next((i for i, c in enumerate(cells) if c and 'op' in [x.lower() for x in c]
                 and 'level' in [x.lower() for x in c]), None)
    if head is None:
        return [], f'{_REUSE_FILE} has no op/level table'
    hdr = [x.lower() for x in cells[head]]

    def col(pred):
        return next((i for i, h in enumerate(hdr) if pred(h)), None)
    idx = dict(op=col(lambda h: h == 'op'), level=col(lambda h: h == 'level'),
               kernel=col(lambda h: h.startswith('kernel')), pct=col(lambda h: h.startswith('measured')),
               target=col(lambda h: h.startswith('target')), e2e=col(lambda h: h.startswith('e2e')),
               round=col(lambda h: h == 'round'), reason=col(lambda h: h == 'reason'))

    def get(c, k):
        i = idx[k]
        return c[i] if i is not None and i < len(c) else ''
    by_op, seen = {}, {}
    for c in cells[head + 1:]:
        if c is None:
            break
        if all(set(x) <= set('-: ') for x in c):
            continue
        op = get(c, 'op')
        if not op:
            continue
        lvl, ln, lwhy = _reuse_level(get(c, 'level'))
        ko, budget, route = _reuse_route(ln, get(c, 'level'))
        kc = get(c, 'kernel')
        kern, _, commit = kc.rpartition(' / ') if ' / ' in kc else (kc, '', '')
        pct, pwhy = _reuse_val(get(c, 'pct'))
        tgt, twhy = _reuse_val(get(c, 'target'))
        e2e, ewhy = _reuse_val(get(c, 'e2e'))
        seen[op] = seen.get(op, 0) + 1
        by_op[op] = dict(op=op, level=lvl, level_n=ln, level_reason=lwhy, ko=ko, budget=budget, route=route,
                         kernel=kern.strip() or None, commit=commit.strip() or None,
                         pct=pct, pct_reason=pwhy, target_pct=tgt, target_pct_reason=twhy, e2e_ms=e2e, e2e_ms_reason=ewhy,
                         round_cell=get(c, 'round'), round=None, round_n=None, round_reason=None,
                         reason=get(c, 'reason') or None)
    out = list(by_op.values())
    for r in out:
        r['rows_seen'] = seen[r['op']]
    return out, None


def _reuse_round_n(cell, rows):
    """(round n, reason) of a ledger round cell: `3` / `R3`, or `P<k>` / `D<k>` = the k-th `run` round of that phase."""
    s = cell or ''
    m = re.match(r'^\s*R?(\d+)\s*$', s, re.I)
    if m:
        return int(m.group(1)), None
    m = re.match(r'^\s*([PD])(\d+)\s*$', s, re.I)
    if m:
        ph, k, cnt = ('prefill' if m.group(1).upper() == 'P' else 'decode'), int(m.group(2)), 0
        for r in rows:
            if r.get('optimize') == 'run' and _phase(r['metric']) == ph:
                cnt += 1
                if cnt == k:
                    return r['n'], None
        return None, f'no {m.group(1).upper()}{k} run round'
    m = re.search(r'(?:^|[\s_])r(\d+)\s*$', s, re.I)      # `decode_4k r6`: the trailing round number
    if m:
        return int(m.group(1)), None
    return None, 'empty' if not s.strip() else f'unknown round cell: {s.strip()[:20]}'


def _dec_lines(root):
    """Lines of the decision-ledger tail (same cache as `_decision`), or None when unreadable."""
    if not root:
        return None
    p = Path(root) / '.laiath' / '.option-pipeline' / 'ledger.jsonl'
    try:
        st = p.stat()
        key = (str(p), st.st_mtime_ns, st.st_size)
        if _dec_cache.get('key') != key:
            with open(p, 'rb') as f:
                f.seek(max(0, st.st_size - _DEC_TAIL_READ))
                lines = f.read().decode('utf-8', 'replace').splitlines()
            _dec_cache.clear()
            _dec_cache.update(key=key, lines=lines, hits={})
    except OSError:
        return None
    return _dec_cache['lines']


def _round_reuse(ops, n):
    """Aggregate of ALL ledger ops of round `n`: ko = any op ko, level = highest G level, reason of the highest op."""
    rows = [o for o in ops if o['round_n'] == n and o['level_n'] is not None]
    if not rows:
        return None
    top = max(rows, key=lambda o: o['level_n'])          # first of the highest level
    ko = next((o for o in rows if o['ko']), None)
    ids = next((re.findall(r'(?<![\w-])d-[a-z0-9-]+', o['reason'] or '') for o in rows if re.search(r'(?<![\w-])d-[a-z0-9-]+', o['reason'] or '')), [])
    reason = top['reason']
    if len(rows) > 1:
        reason = f"{len(rows)} ops: {reason or ''}".rstrip()
    return dict(round_n=n, level=top['level'], level_n=top['level_n'], ko=any(o['ko'] for o in rows),
                budget=(ko or top)['budget'] if ko else None,
                op=' + '.join(o['op'][:40] for o in rows), reason=reason, decision_id=ids[0] if ids else None,
                ops=[dict(op=o['op'], level=o['level'], ko=o['ko'], reason=o['reason']) for o in rows])


def _reuse_records(root, t0, t1, ops=()):
    """Reuse-level decision records (id `d-reuse-*` or subject `reuse level`) stamped in [t0, t1), latest rev per id."""
    found = {}
    for ln in _dec_lines(root) or []:
        if 'reuse' not in ln.lower():
            continue
        try:
            row = json.loads(ln)
            d = row.get('decision')
        except (ValueError, AttributeError):
            continue
        if not isinstance(d, dict) or not isinstance(d.get('id'), str):
            continue
        subj = d.get('subject') if isinstance(d.get('subject'), str) else ''
        if not (d['id'].startswith('d-reuse-') or re.search(r'(?i)reuse level', subj)):
            continue
        ts = _epoch(row.get('ts'))
        if ts is None or ts < t0 or ts >= t1:
            continue
        m = re.search(r'\bop\s+([A-Za-z0-9_.-]+)', subj)
        op = m.group(1) if m else next((o for o in ops if o and re.search(r'(?<![\w-])' + re.escape(o) + r'(?![\w-])', subj)), None)
        chosen = d.get('chosen') if isinstance(d.get('chosen'), str) else ''
        lvl, ln_, _w = _reuse_level(chosen)
        if lvl is None:
            lvl, ln_, _w = _reuse_level(subj)
        tier = d.get('tier') if isinstance(d.get('tier'), dict) else {}
        found[d['id']] = dict(id=d['id'], ts=ts, op=op, level=lvl, level_n=ln_,
                              alternatives=[dict(id=a.get('id'), summary=a.get('summary'))
                                            for a in d.get('alternatives') or [] if isinstance(a, dict)],
                              reason=d.get('reason') if isinstance(d.get('reason'), str) and d.get('reason')
                              else tier.get('reason'))
    return sorted(found.values(), key=lambda r: r['ts'])


def _reuse_current(rounds_raw, rows, ops, root, workflow):
    """(current, reason): the open round's reuse decision; source order record > ledger > launch-args."""
    if not (rounds_raw and _open_raw(rounds_raw[-1])):
        return None, 'no open round'
    n = rows[-1]['n']
    base = dict(round_n=n, op=None, level=None, level_n=None, ko=None, budget=None, route=None, reason=None,
                source=None, decision_id=None, candidates=[], reopened=[])
    recs = _reuse_records(root, _epoch(rounds_raw[-1].get('at')) or 0.0, float('inf'), [o['op'] for o in ops])
    if recs:
        r = recs[-1]
        ko, budget, route = _reuse_route(r['level_n'])
        return dict(base, op=r['op'], level=r['level'], level_n=r['level_n'], ko=ko, budget=budget, route=route,
                    reason=r['reason'], source='record', decision_id=r['id'], candidates=r['alternatives']), None
    row = next((o for o in reversed(ops) if o['round_n'] == n and o['level_n'] is not None), None)
    if row:
        return dict(base, op=row['op'], level=row['level'], level_n=row['level_n'], ko=row['ko'], budget=row['budget'],
                    route=row['route'], reason=row['reason'], source='ledger',
                    decision_id=(row.get('decision') or {}).get('id')), None
    w = workflow if isinstance(workflow, dict) else {}
    if w.get('present') and w.get('for_round') is True:
        mx = w.get('budget_max')
        ln_ = 4 if w.get('mode') == 'lite' else {6: 5, 10: 6}.get(mx, 7 if isinstance(mx, (int, float)) and mx > 10 else None)
        if ln_ is not None:
            ko, budget, route = _reuse_route(ln_)
            return dict(base, level=f'G{ln_}', level_n=ln_, ko=ko, budget=budget, route=route,
                        reason='inferred from the KO contract (no reuse record)', source='launch-args'), None
    return None, f'no reuse decision recorded yet for R{n}'


def _reuse(td, root, rounds_raw, rows, workflow):
    """sec['reuse']: ledger ops (with decision lookup and re-open marker), the open round's decision, per-round decisions."""
    out = dict(present=False, reason=None, path=None, ops=[], current=None, current_reason=None, decisions=[])
    ops, why = _reuse_ledger(td)
    if why:
        out['reason'] = why
    else:
        out.update(present=bool(ops), path=_REUSE_FILE, reason=None if ops else f'{_REUSE_FILE} has no rows')
    for o in ops:
        o['round_n'], o['round_reason'] = _reuse_round_n(o.pop('round_cell'), rows)
        o['round'] = f"R{o['round_n']}" if o['round_n'] is not None else None
        ids = re.findall(r'(?<![\w-])d-[a-z0-9-]+', o['reason'] or '')
        if ids:
            rec, dwhy = _decision(root, ids[0])
            o['decision'] = dict(id=ids[0], chosen=rec.get('chosen'), reason=_accepted_reason(root, ids[0]),
                                 alternatives=[dict(id=a.get('id'), summary=a.get('summary'))
                                               for a in rec.get('alternatives') or [] if isinstance(a, dict)]) if rec else None
            o['decision_reason'] = None if rec else dwhy
        else:
            o['decision'], o['decision_reason'] = None, 'no decision id in the row'
    cur, cwhy = _reuse_current(rounds_raw, rows, ops, root, workflow)
    n = cur['round_n'] if cur else None
    for o in ops:
        miss, tgt = o['pct'], o['target_pct']
        if re.search(r'(?i)re-?open', o['reason'] or ''):
            o['reopen'], o['reopen_why'] = 'yes', 'ledger reason names a re-open'
        elif (cur and cur['source'] == 'record' and cur['op'] == o['op'] and cur['level_n'] is not None
              and o['level_n'] is not None and cur['level_n'] > o['level_n']
              and (o['round_n'] is None or o['round_n'] < n)):
            o['reopen'], o['reopen_why'] = 'yes', f"R{n} decision picks {cur['level']}"
        elif (miss is not None and tgt is not None and miss < tgt and (o['level_n'] or 0) < 7
              and not re.search(r'(?i)out of reach', o['reason'] or '')):
            o['reopen'], o['reopen_why'] = 'candidate', 'below target; the round threshold is the agent\'s call'
        else:
            o['reopen'], o['reopen_why'] = None, None
    if cur:
        cur['reopened'] = [o['op'] for o in ops if o['reopen'] == 'yes' and o['round_n'] != n]
    out.update(ops=ops, current=cur, current_reason=cwhy)
    dec = [dict(round_n=o['round_n'], op=o['op'], level=o['level'], ko=o['ko'], budget=o['budget'], reason=o['reason'],
                decision_id=(o['decision'] or {}).get('id')) for o in ops if o['round_n'] is not None]
    if cur and cur['source'] == 'record' and not any(d['round_n'] == n and d['op'] == cur['op'] for d in dec):
        dec.append(dict(round_n=n, op=cur['op'], level=cur['level'], ko=cur['ko'], budget=cur['budget'],
                        reason=cur['reason'], decision_id=cur['decision_id']))
    out['decisions'] = dec
    return out


_PHASE_ROUNDS = 5       # epic.PERF_PHASE_ROUNDS (per phase)
_PLATEAU_ROUNDS = 3     # epic.PERF_PLATEAU_ROUNDS
_MIN_GAIN = 0.005       # epic.PERF_MIN_GAIN
_ENDED = ('capped', 'plateau', 'exhausted', 'stopped')
_DONE = ('completed', 'done')


def _phase(mid):
    return 'prefill' if str(mid).startswith('prefill') else 'decode'


def _ext_of(fu):
    """Replica of epic._ext_of: {n, start} of the user extensions of a finished loop."""
    ex = [x for x in (fu.get('extensions') or []) if isinstance(x, dict)] if isinstance(fu, dict) else []
    try:
        start = int(ex[-1].get('from_round') or 0) if ex else 0
    except (TypeError, ValueError):
        start = 0
    return {'n': len(ex), 'start': start}


def _phase_cap(ph, ext=None):
    return _PHASE_ROUNDS + (ext or {}).get('n', 0)


def _phase_full(rounds, ph, ext=None):
    return sum(1 for r in rounds if _phase(r.get('metric')) == ph) >= _phase_cap(ph, ext)


def _next_metric(perf, rounds, ext=None):
    """Replica of epic._next_metric: index into perf['metrics'] of the next point to profile, or None."""
    visited = {r.get('metric') for r in rounds[(ext or {}).get('start', 0):]
               if not (r.get('optimize') == 'none' and perf['met'] is False)}
    left = [i for i, x in enumerate(perf['metrics']) if x['id'] not in visited]
    left = [i for i in left if not _phase_full(rounds, _phase(perf['metrics'][i]['id']), ext)]

    def key(i):
        x = perf['metrics'][i]
        pr = x.get('priority')
        return (pr if pr is not None else float('inf'), x['pct'], i)
    if not left and perf['met'] is False:
        left = [i for i, x in enumerate(perf['metrics']) if x.get('met') is False
                and not _phase_full(rounds, _phase(x['id']), ext)]
    return min(left, key=key) if left else None


def _round_gain(r, cur):
    """Replica of epic._round_gain: True / False / None (pending or not a run round)."""
    if r.get('optimize') != 'run':
        return False if r.get('optimize') == 'next' else None
    run = r.get('run') if isinstance(r.get('run'), dict) else {}
    if run.get('state') in (None, 'pending'):
        return None
    mid = r.get('metric')
    b = next((x for x in run.get('before') or [] if isinstance(x, dict) and x.get('id') == mid), None)
    a = next((x for x in run.get('after') or [] if isinstance(x, dict) and x.get('id') == mid), None)
    if a is None and cur is not None:
        a = cur.get(mid)
    if b is None or a is None:
        return False
    # STAB-2 replica of epic._gain_verdict: untrusted side or overlapping ranges -> None (inconclusive)
    sb, sa = _side_range(b), _side_range(a)
    if sb is None or sa is None:
        return False
    if _side_trust(b) or _side_trust(a):
        return None
    if sa[1] > sb[2] * (1.0 + _MIN_GAIN):
        return True
    if sa[2] < sb[1] * (1.0 + _MIN_GAIN):
        return False
    return None


def _side_range(x):
    """Replica of epic._side_range: (median, vmin, vmax) of a round side (median / measured fallback), else None."""
    try:
        med = float(x.get('median') if x.get('median') is not None else x['measured'])
        lo = float(x['vmin']) if x.get('vmin') is not None else med
        hi = float(x['vmax']) if x.get('vmax') is not None else med
    except (KeyError, TypeError, ValueError):
        return None
    return med, lo, hi


def _gain_tail(rounds, perf, ext):
    cur = {x['id']: x for x in perf['metrics']} if perf else None
    tail = []
    for r in rounds[(ext or {}).get('start', 0):]:
        g = _round_gain(r, cur)
        if g is not None:
            tail.append(g)
    return tail


def _loop_state(rounds, nxt, perf, ext):
    """Replica of epic._loop_state (same order)."""
    last = rounds[-1] if rounds else None
    if isinstance(last, dict):
        run = last.get('run')
        if last.get('optimize') == 'run' and isinstance(run, dict) and run.get('state') == 'pending':
            return 'awaiting-run-result'
        if last.get('optimize') in ('declined', 'waived') and ext.get('start', 0) < len(rounds):
            return 'stopped'
    if all(_phase_full(rounds, ph, ext) for ph in ('prefill', 'decode')):
        return 'capped'
    tail = _gain_tail(rounds, perf, ext)
    if len(tail) >= _PLATEAU_ROUNDS and not any(tail[-_PLATEAU_ROUNDS:]):
        return 'plateau'
    return 'exhausted' if nxt is None else 'open'


def _load_yaml(p):
    try:
        text = Path(p).read_text(encoding='utf-8')
    except OSError:
        return None
    try:
        import yaml
        return yaml.safe_load(text)
    except ImportError:
        try:
            return json.loads(text)
        except ValueError:
            return None
    except Exception:
        return None


def _targets_ok(td, targets):
    """Subset replica of stage_io._perf_targets_ok (the checks that need only the child's own files)."""
    if not isinstance(targets, dict):
        return 'perf-targets.yaml unreadable or not a mapping'
    ms = [m for m in targets.get('metrics') or [] if isinstance(m, dict)]
    pct = _f(targets.get('pct'))
    if not ms or pct is None or not pct > 0:
        return 'perf-targets.yaml has no metrics or no usable pct'
    pd = _read(td / 'platform-derived.json')
    if not isinstance(pd, dict):
        return 'platform-derived.json missing or unreadable'
    if targets.get('profile_sha') != pd.get('profile_sha'):
        return 'profile_sha differs from platform-derived.json'
    for m in ms:
        bound, mn = _f(m.get('bound')), _f(m.get('min'))
        if bound is None or mn is None or not bound > 0 or not m.get('cap'):
            return f"metric {m.get('id')}: bound/min/cap unusable"
        mp = _f(m.get('pct')) if 'pct' in m else pct
        if mp is None or not mp > 0:
            return f"metric {m.get('id')}: pct unusable"
        if 'priority' in m and (isinstance(m['priority'], bool) or not isinstance(m['priority'], int)):
            return f"metric {m.get('id')}: priority must be an int"
        want = bound * mp / 100 if m.get('higher_is_better', True) else bound * 100 / mp
        if abs(mn - want) > abs(want) * 0.001:
            return f"metric {m.get('id')}: min differs from bound*pct"
    quote =targets.get('pct_user_quote')
    by = pd.get('pct_by_metric') if isinstance(pd.get('pct_by_metric'), dict) else {}
    bad = []
    for m in ms:
        mp = _f(m.get('pct')) if 'pct' in m else pct
        mid = str(m.get('id'))  # ids carry the ctx point (prefill_4k); pct_by_metric keys by family
        fam = 'prefill' if mid.startswith('prefill') else 'decode' if mid.startswith('decode') else mid
        wp = _f(by.get(fam, pd.get('pct')) or 0) or 0.0
        if mp != wp:
            bad.append(f"{m.get('id')} {mp:g} vs {wp:g}")
    if bad and not (isinstance(quote, str) and quote.strip()):
        return f"pct differs from platform-derived ({'; '.join(bad)}) and there is no pct_user_quote"
    for m in ms:
        mid0 = str(m.get('id'))
        if not (mid0.startswith('prefill') or mid0.startswith('decode')):
            continue
        key = 'prefill_bound_tok_s' if mid0.startswith('prefill') else 'decode_bound_tok_s'
        if m.get('ctx') not in (4096, 8192):
            return f"metric {mid0}: ctx {m.get('ctx')} is not a 4k / 8k sweep point (4096, 8192)"
        pt = next((x for x in pd.get('points') or [] if isinstance(x, dict) and x.get('ctx') == m.get('ctx')), None)
        if pt is None:
            return f"metric {mid0}: ctx {m.get('ctx')} has no points[] entry in platform-derived.json"
        ref = _f(pt.get(key) or 0) or 0.0
        if abs(float(m['bound']) - ref) > abs(ref) * 0.001:
            return f"metric {mid0}: bound {m['bound']} differs from platform-derived {key} {ref:g}"
    return None


def _recorded_rows(td):
    """(entry, perf row) pairs of the child's validation-status.json (replica of epic._recorded_rows)."""
    st = _read(Path(td) / 'validation-status.json')
    out = []
    try:
        for slugs in (st.get('taxonomy') or {}).values():
            for entries in slugs.values():
                for e in entries:
                    for r in e.get('perf') or []:
                        out.append((e, r))
    except (AttributeError, TypeError):
        return []
    return out


def _readable(p):
    try:
        Path(p).read_text(encoding='utf-8')
        return True
    except (OSError, ValueError):
        return False


def _scripts_mod(name, td=None):
    """Module `name` from the repo's `.laiath/scripts` (this file's repo, else the monitored tree); None when
    unimportable. Only that one module is imported, never epic.py."""
    here = Path(__file__).resolve()
    cands = [here.parents[4] / '.laiath' / 'scripts']
    if td is not None and len(Path(td).resolve().parents) > 2:
        cands.append(Path(td).resolve().parents[2] / '.laiath' / 'scripts')
    for d in cands:
        if (d / f'{name}.py').is_file():
            if str(d) not in sys.path:
                sys.path.append(str(d))
            try:
                return importlib.import_module(name)
            except Exception:
                return None
    return None


def _stage_io(td):
    return _scripts_mod('stage_io', td)


def _newest_hit(mid, rows):
    """Newest recorded (entry, row) of `roofline.<mid>` off the local machine, or None (epic._perf_verdict selection)."""
    hits = [(e, r) for e, r in rows if isinstance(r, dict) and r.get('metric') == f'roofline.{mid}'
            and e.get('machine') != 'local']
    return max(hits, key=lambda h: str(h[0].get('last_run_at') or '')) if hits else None


def _last_metrics(td):
    """Display only: the newest recorded row per perf-targets metric whatever its state; `stale` is True when the
    record is not fresh + PASS. [] when nothing is readable. Never feeds the loop verdict."""
    if not td:
        return []
    targets = _load_yaml(Path(td) / 'perf-targets.yaml')
    rows = _recorded_rows(td)
    out = []
    for m in [m for m in (targets.get('metrics') if isinstance(targets, dict) else None) or [] if isinstance(m, dict)]:
        hit = _newest_hit(m.get('id'), rows)
        if not hit:
            continue
        e, r = hit
        try:
            bound, mn = float(m['bound']), float(m['min'])
            val = float(r['value'])
        except (KeyError, TypeError, ValueError):
            continue
        up = m.get('higher_is_better', True)
        out.append(dict(id=m.get('id'), cap=m.get('cap'), ctx=m.get('ctx'), unit=m.get('unit'), bound=bound, min=mn,
                        measured=val,
                        pct=round((val / bound if up else bound / val) * 100, 1) if val else 0.0,
                        met=val >= mn if up else val <= mn, priority=m.get('priority'),
                        stale=e.get('state') != 'fresh' or e.get('last_outcome') != 'PASS', case=e.get('id')))
    return out


def _verdict_metrics(td):
    """Replica of epic._perf_verdict -> (metrics list, None, readable, note) or (None, reason, readable, note).
    readable = the child dir exists with a readable perf-targets.yaml or validation-status.json (handoff metrics
    are a fallback only when it is False)."""
    if not td:
        return None, 'no perf task dir', False, None
    td = Path(td)
    readable = _readable(td / 'perf-targets.yaml') or _readable(td / 'validation-status.json')
    targets = _load_yaml(td / 'perf-targets.yaml')
    so = _stage_io(td)
    why, note = None, None
    if so is not None:
        try:
            ok, msg = so._perf_targets_ok(so.Ctx(td), None)
            why = None if ok else msg
        except Exception as e:
            return None, f'stage_io check raised: {type(e).__name__}: {e}', readable, None
    if so is None:
        why = _targets_ok(td, targets)
        note = 'capabilities not checked'
    if why:
        return None, why, readable, note
    rows = _recorded_rows(td)
    out = []
    for m in [m for m in targets.get('metrics') or [] if isinstance(m, dict)]:
        mid = m.get('id')
        hit = _newest_hit(mid, rows)
        if not hit:
            return None, f'no recorded measurement for {mid}', readable, note
        e, r = hit
        bound, mn = float(m['bound']), float(m['min'])
        if e.get('state') != 'fresh' or e.get('last_outcome') != 'PASS':
            return None, f"invalid measurement for {mid}: case {e.get('id')}", readable, note
        try:
            val, base = float(r['value']), float(r['base'])
        except (KeyError, TypeError, ValueError):
            return None, f'invalid measurement for {mid}: row lacks value/base', readable, note
        if abs(base - bound) > abs(bound) * 0.001:
            return None, f'bound differs for {mid}', readable, note
        up = m.get('higher_is_better', True)
        out.append(dict(id=mid, cap=m.get('cap'), ctx=m.get('ctx'), unit=m.get('unit'), bound=bound, min=mn,
                        measured=val,
                        pct=round((val / bound if up else bound / val) * 100, 1) if val else 0.0,
                        met=val >= mn if up else val <= mn, priority=m.get('priority')))
    return out, None, readable, note


def _loop(rounds, fu, metrics, met, source, reason, exited):
    """sec['loop']: the epic loop state replica. `metrics` None = epic would refuse -> state undetermined."""
    ext = _ext_of(fu)
    cnt = {ph: sum(1 for r in rounds if _phase(r.get('metric')) == ph) for ph in ('prefill', 'decode')}
    out = dict(state='undetermined', reason=reason, rounds=len(rounds), extensions=ext['n'], current=None,
               may_block=False, metrics_source=source, exited=exited,
               phases={ph: dict(k=cnt[ph], cap=_phase_cap(ph, ext)) for ph in cnt},
               plateau=dict(count=0, of=_PLATEAU_ROUNDS, judged=0))
    if exited:
        out['reason'] = 'perf entry already exited (epic perf-followup refuses a finished entry)'
        return out
    if metrics is None:
        return out
    perf = dict(metrics=[dict(m, pct=m['pct'] if m.get('pct') is not None else 0.0) for m in metrics], met=met)
    nxt = _next_metric(perf, rounds, ext)
    state = _loop_state(rounds, nxt, perf, ext)
    tail = _gain_tail(rounds, perf, ext)
    n = 0
    for g in reversed(tail):
        if g:
            break
        n += 1
    last = rounds[-1] if rounds else None
    out.update(state=state, reason=reason, current=perf['metrics'][nxt]['id'] if nxt is not None else None,
               plateau=dict(count=n, of=_PLATEAU_ROUNDS, judged=len(tail)),
               may_block=state in ('open', 'exhausted', 'capped', 'plateau') and isinstance(last, dict)
               and last.get('optimize') == 'run' and isinstance(last.get('run'), dict)
               and last['run'].get('after') is None)
    return out


def _steps(basis, metrics, rounds, loop, exited=False):
    last = rounds[-1] if rounds else None
    st = {k: 'pending' for k, _ in STEPS}
    if basis:
        st['basis'] = 'done'
    if metrics or rounds:
        st['baseline'] = 'done'
    if rounds:
        busy = last.get('state') == 'pending'
        st['profile'] = 'done' if last.get('profiled') else 'active'
        if last.get('optimize') == 'run':
            st['optimize'] = 'active' if busy else 'done'
            if busy:
                st['verify'] = 'pending'
            elif last.get('state') and not last.get('run_after'):
                st['verify'] = 'active'
            else:
                st['verify'] = 'done' if last.get('state') else 'pending'
        elif last.get('optimize') in ('declined', 'waived', 'none'):
            st['optimize'] = 'skipped'
            st['verify'] = 'skipped'
    elif metrics:
        st['profile'] = 'active'
    if loop in _ENDED or exited:
        st['exit'] = 'done'
        for k in ('profile', 'optimize', 'verify'):
            if st[k] == 'active':
                st[k] = 'done'
    return [dict(id=k, label=lbl, state=st[k], title=TIPS[k]) for k, lbl in STEPS]


_KO_ROOT = 'skills/optimization/kernel_optimizer'
_WF_STAGES = ('accept', 'reference', 'propose', 'write', 'test', 'keep', 'engine', 'summary')
_MAX_KO_RUNS = 8
_INTEG = ('integrated', 'rejected', 'flagged')


def _ko_path(p, root):
    s = str(p)
    if s.startswith('<KO_ROOT>'):
        s = _KO_ROOT + s[len('<KO_ROOT>'):]
    q = Path(s)
    return q if q.is_absolute() else Path(root) / q


def _rel(p, root):
    try:
        return Path(p).relative_to(root).as_posix()
    except ValueError:
        return str(p)


def _ko_eff(d):
    """A run dir pulled back from a remote box nests as <run>/remote/<run>/ (ko_exec.sh get); read that one."""
    n = Path(d) / 'remote' / Path(d).name
    return n if n.is_dir() else Path(d)


def _ko_launch_files(td, root):
    """Every launch file of the task: `.laiath/tmp/<task>/` (and one subdir level) plus `<task>/scratch/ko-r*/`."""
    tmp = Path(root) / '.laiath' / 'tmp'
    found = (sorted((tmp / td.name).glob('kernel_optimizer_launch_args*.json'))
             + sorted((tmp / td.name).glob('*/kernel_optimizer_launch_args*.json'))
             + sorted((Path(td) / 'scratch').glob('ko-r*/kernel_optimizer_launch_args*.json')))
    return [f for f in found if f.is_file()]


def _ko_local_copy(launch, run_id):
    """A run dir copied next to its launch file (`<launch dir>/run/<run_id>/`) that holds memory nodes, else None."""
    if not isinstance(run_id, str) or not re.match(r'^[A-Za-z0-9._-]+$', run_id) or run_id in ('.', '..'):
        return None
    d = Path(launch).parent / 'run' / run_id
    if d.is_dir() and _ko_nodes(_ko_eff(d)):
        return d
    return None


def _ko_locate(td, root):
    """-> (loc, reason). loc = dict(args, run_dir, run_id, launch, launched_at, runs_root, tmp, absent) or None with
    the absent reason. The newest launch file (by mtime, ties the lexically last path) of `.laiath/tmp/<task>/` and its
    subdirs is read; `run_dir` is None and `absent` the reason when the run directory is not on this box or holds no
    trace while the run is on a remote box."""
    tmp = Path(root) / '.laiath' / 'tmp'
    cands = []
    found = _ko_launch_files(td, root)
    for f in found:
        try:
            if f.is_file():
                cands.append((f.stat().st_mtime, str(f), f))
        except OSError:
            continue
    if not cands:
        return None, (f'no kernel_optimizer_launch_args.json in .laiath/tmp/{td.name}/ or '
                      f'.laiath/tasks/{td.name}/scratch/ko-r*/ (no tuning run launched)')
    launched_at, _, launch = max(cands, key=lambda x: (x[0], x[1]))
    try:
        with open(launch, 'r', encoding='utf-8') as f:
            doc = json.load(f)
        if not isinstance(doc, dict):
            raise ValueError('not an object')
    except Exception as ex:
        return None, f'kernel_optimizer_launch_args.json unreadable ({type(ex).__name__})'
    args = doc.get('args') if isinstance(doc.get('args'), dict) else {}
    run_id = args.get('run_id') if isinstance(args.get('run_id'), str) else None
    if isinstance(args.get('run_dir'), str) and args['run_dir']:
        rd = _ko_path(args['run_dir'], root)
    elif isinstance(args.get('workflow_dir'), str) and run_id:
        rd = _ko_path(args['workflow_dir'], root) / '.runs' / run_id
    else:
        rd = None
    et = args.get('exec_target') if isinstance(args.get('exec_target'), dict) else None
    if isinstance(args.get('workflow_dir'), str) and args['workflow_dir']:
        runs_root = _ko_path(args['workflow_dir'], root) / '.runs'
    else:
        runs_root = rd.parent if rd is not None else None
    absent = None
    if rd is None or not rd.is_dir():
        if et:
            absent = f"tuning run {run_id} runs on {et.get('ssh_host')}; run directory not copied back (ko_exec.sh get)"
        else:
            absent = f"tuning run {run_id}: run directory {rd if rd is not None else '(unset)'} not found"
    elif et and not any((_ko_eff(rd) / 'trace').glob('*.json')) and not _ko_nodes(_ko_eff(rd)) \
            and not (_ko_eff(rd) / 'report.html').is_file():
        absent = f"tuning run {run_id} runs on {et.get('ssh_host')}; run directory not copied back (ko_exec.sh get)"
    local_absent = absent
    run_dir = _ko_eff(rd) if absent is None else None
    local_copy = None
    if absent is not None:
        local_copy = _ko_local_copy(launch, run_id)
        if local_copy is not None:
            run_dir, absent = _ko_eff(local_copy), None
    mirror_at = mirror_error = None
    mirror_root = tmp / td.name / 'ko-mirror'
    if absent is not None and et and isinstance(run_id, str) and re.match(r'^[A-Za-z0-9._-]+$', run_id) \
            and run_id not in ('.', '..'):
        mdir = mirror_root / run_id
        stamp = _read(mdir / '.mirror.json')
        if isinstance(stamp, dict) and mdir.is_dir():
            files = stamp.get('files')
            err = stamp.get('error') if isinstance(stamp.get('error'), str) and stamp.get('error') else None
            if isinstance(files, int) and not isinstance(files, bool) and files > 0:
                run_dir, absent = _ko_eff(mdir), None
                mirror_at = stamp.get('fetched_at') if isinstance(stamp.get('fetched_at'), str) else None
                mirror_error = err
            elif err:
                absent = f'{absent} · box copy failed: {err}'
    return dict(args=args, run_dir=run_dir, runs_root=runs_root, run_id=run_id,
                launch=launch, launched_at=launched_at, tmp=tmp, absent=absent, local_absent=local_absent,
                mirror_root=mirror_root, mirror_at=mirror_at, mirror_error=mirror_error,
                local_copy=local_copy, launches=_ko_launch_files(td, root)), None


def _ko_nodes(run):
    """Memory nodes of a run dir (`memory/node_<id>.json`, also `memory/nodes/*.json`): [dict] by node_id."""
    out = {}
    files = sorted((Path(run) / 'memory').glob('node_*.json')) + sorted((Path(run) / 'memory' / 'nodes').glob('*.json'))
    for f in files:
        d = _read(f)
        if not isinstance(d, dict):
            continue
        nid = d.get('node_id')
        if isinstance(nid, bool) or not isinstance(nid, int):
            digits = ''.join(c for c in f.stem if c.isdigit())
            nid = int(digits) if digits else None
        if nid is None:
            continue
        out.setdefault(nid, dict(d, node_id=nid))
    return [out[k] for k in sorted(out)]


_KO_ROLE_STAGE = {'director_agent': 'accept', 'benchmark_agent': 'reference', 'design_agent': 'propose',
                  'impl_agent': 'write', 'verify_agent': 'test', 'integration_agent': 'engine',
                  'report_agent': 'summary'}
# Driver default target speedup: skills/optimization/kernel_optimizer/workflow/kernel_optimizer.workflow.js:139
_KO_DEFAULT_TARGET = 1.1


def _ko_step_key(f):
    """(leading integer step, name) of a trace file; a file with no leading integer sorts last."""
    m = re.match(r'(\d+)', Path(f).name)
    return (int(m.group(1)) if m else 1 << 30, Path(f).name)


def _iso_mtime(p):
    from datetime import datetime, timezone
    try:
        return datetime.fromtimestamp(Path(p).stat().st_mtime, timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    except OSError:
        return None


def _ko_trace_active(run):
    """The running agent: the `trace/<n>_<role>_input.json` with the largest n that has no `_output.json`, and
    only when n is above every output step of the trace (a lower orphan input is a died call, not running).
    -> dict(role, step, since) or None; `since` = ISO UTC of the input file mtime."""
    best = None
    tdir = Path(run) / 'trace'
    last_out = None
    for f in tdir.glob('*_output.json'):
        mo = re.match(r'(\d+)_(.+)_output$', f.stem)
        if mo and (last_out is None or int(mo.group(1)) > last_out):
            last_out = int(mo.group(1))
    for f in tdir.glob('*_input.json'):
        m = re.match(r'(\d+)_(.+)_input$', f.stem)
        if not m or (tdir / f'{m.group(1)}_{m.group(2)}_output.json').is_file():
            continue
        n = int(m.group(1))
        if best is None or n > best[0]:
            best = (n, m.group(2), f)
    if best is None or (last_out is not None and best[0] <= last_out):
        return None
    return dict(role=best[1], step=best[0], since=_iso_mtime(best[2]))


def _ko_trace(run):
    """role -> meta of the run's `trace/<step>_<role>_output.json` files (numeric step order, a later step wins)."""
    out = {}
    for f in sorted((Path(run) / 'trace').glob('*_output.json'), key=_ko_step_key):
        d = _read(f)
        if not isinstance(d, dict):
            continue
        role = d.get('role') if isinstance(d.get('role'), str) else f.stem[:-len('_output')].split('_', 1)[-1]
        out[role] = d.get('meta') if isinstance(d.get('meta'), dict) else {}
    return out


def _sec(d, k):
    v = d.get(k) if isinstance(d, dict) else None
    return v if isinstance(v, dict) else {}


def _ko_roofline(run, nodes, best_node, baseline_ms=None):
    """Kernel roofline of a run: roofline.json floor plus the nodes' own roofline_pct (never recomputed)."""
    def pct(nid):
        n = next((x for x in nodes if x['node_id'] == nid), None)
        return _num(_sec(_sec(n, 'verify'), 'perf').get('roofline_pct')) if n else None
    out = dict(present=False, reason=None, roofline_ms=None, bound=None, baseline_pct=pct(0), baseline_reason=None,
               best_pct=None, best_reason=None, source=None, floor_label=None, best_note=None,
               floor_above_baseline=None, floor_note=None)
    rf = _read(Path(run) / 'trace' / 'roofline.json')
    ms = _num(rf.get('roofline_ms')) if isinstance(rf, dict) else None
    if not isinstance(rf, dict):
        out['reason'] = 'no trace/roofline.json in the run dir'
    elif ms is None or ms <= 0:
        out['reason'] = 'trace/roofline.json has no positive roofline_ms'
    else:
        out.update(present=True, roofline_ms=ms, bound=rf.get('bound') if isinstance(rf.get('bound'), str) else None,
                   source='trace/roofline.json', floor_label='trace/roofline.json floor')
        if baseline_ms is not None:
            out['floor_above_baseline'] = ms > baseline_ms
            if out['floor_above_baseline']:
                out['floor_note'] = ('floor %.3f ms is above the measured baseline %.3f ms: the node roofline_pct '
                                     'uses its own basis (see note)' % (ms, baseline_ms))
    if out['baseline_pct'] is None:
        out['baseline_reason'] = 'no roofline_pct on node 0'
    if best_node is None:
        out['best_reason'] = 'no kept attempt'
    else:
        out['best_pct'] = pct(best_node)
        bn = next((x for x in nodes if x['node_id'] == best_node), None)
        note = _sec(_sec(bn, 'verify'), 'perf').get('note')
        out['best_note'] = note if isinstance(note, str) and note.strip() else None
        if out['best_pct'] is None:
            out['best_reason'] = 'no roofline_pct on node %s' % best_node
    return out


def _ko_budget_lite(meta, args=None):
    """True when the driver applies lite mode: no explicit budget.attempts and no resume_epoch launch arg."""
    explicit = bool(_sec(meta, 'budget').get('attempts'))
    resume = bool(args.get('resume_epoch')) if isinstance(args, dict) else False
    return isinstance(meta, dict) and meta.get('lite_mode') is True and not explicit and not resume


def _ko_budget_cost(n, lite):
    """Driver budget cost of one node: 0 for the baseline, an unbuilt, unverified or unchecked node; 1 passed, 0.5
    failed; doubled for a macro direction outside lite mode."""
    if n['node_id'] <= 0 or not _sec(n, 'impl') or not _sec(n, 'verify'):
        return 0.0
    cor = _sec(_sec(n, 'verify'), 'correctness')
    if cor.get('checked') is False:
        return 0.0
    c = 1.0 if cor.get('passed') else 0.5
    if _sec(n, 'design').get('direction_class') == 'macro' and not lite:
        c *= 2
    return c


def _ko_budget(nodes, meta, args=None):
    """(used, max) by the driver rules (kernel_optimizer.workflow.js:110-120, 151, 1217): lite applies only when no
    explicit budget.attempts and no top-level resume_epoch launch arg (the on-disk resume signal is not observable)."""
    bud = _sec(meta, 'budget')
    lite = _ko_budget_lite(meta, args)
    if bud.get('attempts'):
        mx = bud['attempts']
    elif lite:
        mx = 2
    else:
        mx = 10
    return sum(_ko_budget_cost(n, lite) for n in nodes), mx


def _ko_speedup(n):
    perf = _sec(_sec(n, 'verify'), 'perf')
    return _num(perf.get('speedup_over_baseline')) if perf.get('speedup_over_baseline') is not None \
        else _num(perf.get('speedup_over_original_baseline'))


def _ko_verdict_phrase(a, best_id):
    """(phrase, reason) of an attempt in the prototype wording; the reason is set only when the phrase is None."""
    v, base = a.get('verdict'), ('-' if a.get('base') is None else a['base'])
    if v == 'new_best':
        return 'new best', None
    if v == 'kept_not_best':
        ob = a.get('over_base')
        if ob is not None and ob > 1.0:
            return 'beats base #%s, below best #%s \u2192 kept as a branch' % (base, best_id), None
        return 'kept, below best #%s' % best_id, None
    if v == 'rejected':
        rc = a.get('reject_class')
        if rc == 'slower':
            return 'slower than base #%s \u2192 rejected, kept as a leaf' % base, None
        if rc == 'noise_bound':
            g, nz = a.get('noise_gain_pct'), a.get('noise_pct')
            if g is None or nz is None:
                return 'within noise \u2192 noise-bound, rejected', None
            return 'gain %.3g%% vs noise %.3g%% \u2192 noise-bound, rejected' % (g, nz), None
        if rc == 'correctness':
            return 'wrong result \u2192 rejected, kept as a leaf', None
        if rc == 'support':
            return 'support cases failed \u2192 rejected, kept as a leaf', None
        return ('rejected: ' + rc) if rc else 'rejected', None
    return None, 'no verdict for the node'


def _ko_tree(attempts, best_node):
    """Add best_then / revisit / verdict / on_best_path to the attempt dicts (in place); return the best path, root first."""
    best_id, best_sp = 0, None
    for a in sorted(attempts, key=lambda x: x['node']):
        a['best_then'] = best_id
        a['revisit'] = (a['base'] != best_id) if a['base'] is not None else None
        a['verdict'] = a['verdict_text'] = a['verdict_reason'] = None
        new_best = a['kept'] is True and a['speedup'] is not None and (best_sp is None or a['speedup'] > best_sp)
        if a['kept'] is False:
            a['verdict'] = 'rejected'
            a['verdict_text'] = ('rejected: ' + a['reject_class']) if a['reject_class'] else 'rejected'
        elif a['kept'] is True and a['speedup'] is None:
            a['verdict_reason'] = 'no speedup in the verify section'
        elif new_best:
            a['verdict'], a['verdict_text'] = 'new_best', 'new best'
        elif a['kept'] is True:
            a['verdict'] = 'kept_not_best'
            ob = a.get('over_base')
            if ob is not None and ob > 1.0:
                a['verdict_text'] = 'faster than base #%s, best is still #%s' % (
                    '-' if a['base'] is None else a['base'], best_id)
            else:
                a['verdict_text'] = 'kept, best is still #%s' % best_id
        else:
            a['verdict_reason'] = 'not tested (no verify section)'
        a['verdict_phrase'], a['verdict_phrase_reason'] = _ko_verdict_phrase(a, best_id)
        if new_best:
            best_id, best_sp = a['node'], a['speedup']
    path = []
    if best_node is not None:
        by = {a['node']: a for a in attempts}
        cur, seen = best_node, set()
        while cur is not None and cur not in seen and cur in by:
            seen.add(cur)
            path.append(cur)
            cur = by[cur]['base']
            if cur == 0:
                path.append(0)
                break
        path.reverse()
    for a in attempts:
        a['on_best_path'] = a['node'] in path
    return path


_KO_STALLS = ('instruction_fetch_pct', 'barrier_pct', 'sbid_pct', 'dist_or_acc_pct', 'send_pct', 'pipe_pct',
              'control_pct')
_KO_FUSED_SCOPES = ('mega', 'one_kernel', 'keep_stages')


_KO_FIXED_ROLES = ('director', 'benchmark', 'design', 'impl', 'verify', 'integration')


def _ko_role(f):
    """Role of a trace file name (`10_impl_agent_output` -> `impl`), None when the name has no `_agent_`."""
    m = re.match(r'\d+_(.+?)_agent_', Path(f).name)
    return m.group(1) if m else None


def _ko_output_node(f):
    """The `node_id` an agent output file names (top level, else `output.node_id`), None when it names none."""
    d = _read(f)
    if not isinstance(d, dict):
        return None
    v = d.get('node_id')
    if v is None and isinstance(d.get('output'), dict):
        v = d['output'].get('node_id')
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _ko_budget_written(design_outs, node):
    """(value, source file name, reason) of the `budget_used` the run wrote after `node`: the design agent input that
    produced node `node + 1` carries it (the run writes the number only there). `design_outs` is [(node id, file)] of
    the design agent outputs. Nothing is computed from the cost formula."""
    f = next((x for nd, x in design_outs if nd == node + 1), None)
    if f is None:
        return None, None, ("the run writes budget_used only in the next node's design input; none after node %s"
                            % node)
    inp = f.with_name(f.name[:-len('_output.json')] + '_input.json')
    if not inp.is_file():
        return None, None, 'no design input next to ' + f.name
    d = _read(inp)
    v = d.get('budget_used') if isinstance(d, dict) else None
    if v is None and isinstance(d, dict) and isinstance(d.get('inputs'), dict):
        v = d['inputs'].get('budget_used')
    if isinstance(v, str):
        m = re.match(r'\s*(-?\d+(?:\.\d+)?)\s*/', v)
        v = float(m.group(1)) if m else None
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None, None, 'design input %s has no budget_used' % inp.name
    return v, inp.name, None


def _ko_design_outputs(run):
    """[(node id, file)] of `trace/*_design_agent_output.json` that name a node, in step order."""
    tdir = Path(run) / 'trace'
    out = []
    if tdir.is_dir():
        for f in sorted(tdir.glob('*_design_agent_output.json'), key=_ko_step_key):
            nd = _ko_output_node(f)
            if nd is not None:
                out.append((nd, f))
    return out


def _ko_agents(run, active):
    """One row per agent role of the run trace; `active` is the `_ko_trace_active` dict. Absent roles carry a reason."""
    tdir = Path(run) / 'trace'
    outs, steps, files = {}, {}, {}
    if tdir.is_dir():
        for f in tdir.glob('*_agent_*.json'):
            role = _ko_role(f)
            if role is None:
                continue
            outs.setdefault(role, 0)
            steps.setdefault(role, None)
            if f.name.endswith('_agent_output.json'):
                outs[role] += 1
                files.setdefault(role, []).append(f)
            st = _ko_step_key(f)[0]
            if st < (1 << 30) and (steps[role] is None or st > steps[role]):
                steps[role] = st
    roles = list(_KO_FIXED_ROLES) + sorted(r for r in outs if r not in _KO_FIXED_ROLES)
    act = active.get('role') if isinstance(active, dict) else None
    act = act[:-len('_agent')] if isinstance(act, str) and act.endswith('_agent') else act
    rows = []
    for r in roles:
        n = outs.get(r, 0)
        state = 'active' if act == r else ('done' if n >= 1 else 'not_run')
        reason = None
        if r in _KO_FIXED_ROLES and r not in outs:
            reason = 'no trace file for this role' if tdir.is_dir() else 'no trace/ directory in the run'
        fl = sorted(files.get(r, []), key=_ko_step_key)
        at_steps = [_ko_step_key(f)[0] if _ko_step_key(f)[0] < (1 << 30) else None for f in fl]
        at_nodes = [_ko_output_node(f) for f in fl]
        rows.append(dict(role=r, label=r.capitalize(), outputs=n, last_step=steps.get(r), state=state, reason=reason,
                         at_nodes=at_nodes, at_steps=at_steps))
    return rows


def _ko_impl_outputs(run):
    """Parsed `trace/*_impl_agent_output.json` files, [(file stem, dict)] in step order."""
    out = []
    for f in sorted((Path(run) / 'trace').glob('*_impl_agent_output.json'), key=_ko_step_key):
        d = _read(f)
        if isinstance(d, dict):
            out.append((f.stem, d))
    return out


def _ko_int(x):
    return x if isinstance(x, int) and not isinstance(x, bool) and x >= 0 else None


def _ko_impl_tries(node, impl_outputs, contract):
    """Inner build tries of the impl agent for one node: first int in the node impl keys, then the trace impl
    output of that node. `contract` is the contract-card dict (lite_mode)."""
    imp = _sec(node, 'impl')
    nid = node.get('node_id')
    cands = [('node impl.' + k, imp.get(k)) for k in ('build_attempts', 'internal_attempts_used', 'attempts')]
    for stem, d in impl_outputs or []:
        out_ = _sec(d, 'output')
        if d.get('node_id', out_.get('node_id')) != nid:
            continue
        cands += [('trace %s build.attempts' % stem, _sec(d, 'build').get('attempts')),
                  ('trace %s build.internal_attempts_used' % stem, _sec(d, 'build').get('internal_attempts_used')),
                  ('trace %s output.internal_attempts_used' % stem, out_.get('internal_attempts_used'))]
    tries = src = None
    for key, v in cands:
        if _ko_int(v) is not None:
            tries, src = v, key
            break
    lm = contract.get('lite_mode') if isinstance(contract, dict) else None
    cap = 10 if lm is True else (40 if lm is False else None)
    return dict(impl_tries=tries, impl_tries_source=src,
                impl_tries_reason=None if tries is not None else 'no impl tries in the node or its impl trace output',
                impl_tries_cap=cap,
                impl_tries_cap_reason=None if cap is not None else 'input contract carries no lite_mode')


def _ko_best_curve(attempts):
    """Best-so-far speedup over node order (node 0 counts as kept; strict `>` like the tree)."""
    out, best = [], None
    for a in sorted(attempts, key=lambda x: x['node']):
        sp = a.get('speedup')
        if a.get('kept') is True and sp is not None and (best is None or sp > best):
            best = sp
        out.append(dict(node=a['node'], speedup=sp, kept=a.get('kept'), best=best))
    return out


def _ko_trust(run, nodes, best_node, bench):
    """Measurement trust facts; each item is {value, reason, source}, exactly one of value / reason set."""
    tr = Path(run) / 'trace'

    def item(value, reason, source):
        return dict(value=value, reason=None if value is not None else reason,
                    source=source if value is not None else None)
    hwn = _read(tr / 'hw_numbers.json')
    nom, mea = (_num(hwn.get('nominal_clock_mhz')), _num(hwn.get('measured_clock_mhz'))) if isinstance(hwn, dict) \
        else (None, None)
    cv = None
    if nom is not None or mea is not None:
        cv = dict(nominal_mhz=nom, measured_mhz=mea)
        if nom is not None and mea is not None:
            cv['equal'] = nom == mea
    clock = item(cv, 'no clock in trace/hw_numbers.json', 'trace/hw_numbers.json')
    tc = _read(Path(run) / 'memory' / 'timing_convention.json')
    w, it = (tc.get('warmup'), tc.get('iterations')) if isinstance(tc, dict) else (None, None)
    timing = item(dict(warmup=w, iterations=it) if (w is not None or it is not None) else None,
                  'no memory/timing_convention.json', 'memory/timing_convention.json')
    bn = next((x for x in nodes if x['node_id'] == best_node), None) if best_node is not None else None
    bv = _sec(bn, 'verify')
    pf = _sec(bv, 'perf')
    bw, bi = pf.get('warmup'), pf.get('iters')
    best_perf = item(dict(warmup=bw, iters=bi) if (bw is not None or bi is not None) else None,
                     'best node verify.perf has no warmup/iters', 'node #%s verify.perf' % best_node)
    cs = _sec(bench, 'cache_state')
    si = cs.get('shared_inputs')
    cval = None
    if cs:
        lst = [x.get('status') for x in si if isinstance(x, dict)] if isinstance(si, list) else None
        cval = dict(l3_flush=cs.get('l3_flush'),
                    shared_inputs=dict(count=len(lst), status=lst) if lst is not None else None,
                    counter_check=cs.get('counter_check'), cache_lint_ok=cs.get('cache_lint_ok'))
    cache = item(cval, 'benchmark output has no perf.cache_state', 'benchmark agent output perf.cache_state')
    nc = _sec(bv, 'noise_check')
    nv = dict(pairs=nc.get('pairs'), gain_pct=_num(nc.get('gain_pct')), noise_pct=_num(nc.get('noise_pct'))) \
        if nc else None
    noise = item(nv, 'best node has no verify.noise_check', 'node #%s verify.noise_check' % best_node)
    return dict(clock=clock, timing=timing, best_perf=best_perf, cache=cache, noise=noise)


def _ko_contract_card(run, launch_contract):
    """Input contract card: trace/meta.json, then trace/contract_meta.json, then the launch input_contract meta."""
    tr = Path(run) / 'trace'
    src = meta = None
    for name in ('meta.json', 'contract_meta.json'):
        d = _read(tr / name)
        if isinstance(d, dict) and d:
            src, meta = name, d
            break
    if meta is None and isinstance(launch_contract, dict) and launch_contract:
        src, meta = 'launch input_contract', launch_contract
    if meta is None:
        return dict(present=False, reason='no input contract meta in the run')
    out = dict(present=True, reason=None, source=src)
    tol = meta.get('tolerance') if isinstance(meta.get('tolerance'), dict) else None
    bud = meta.get('budget') if isinstance(meta.get('budget'), dict) else None
    fs = _sec(meta, 'kernel').get('fusion_scope')
    sc = meta.get('support_cases')
    names = [c.get('name') if isinstance(c, dict) else c for c in sc] if isinstance(sc, list) else None
    lm = meta.get('lite_mode') if isinstance(meta.get('lite_mode'), bool) else None
    for key, val in (('tolerance', tol), ('budget', bud), ('fusion_scope', fs if isinstance(fs, str) else None),
                     ('support', names), ('lite_mode', lm)):
        out[key] = val
        out[key + '_reason'] = None if val is not None else 'not in ' + src
    return out


def _ko_output_card(trace_dir):
    """Integration agent output of the run (newest `trace/*_integration_agent_output.json`)."""
    fs = sorted(Path(trace_dir).glob('*_integration_agent_output.json'), key=_ko_step_key)
    d = _read(fs[-1]) if fs else None
    if not isinstance(d, dict):
        return dict(present=False, reason='no integration_agent output in trace/')
    m = _sec(d, 'meta')

    def pick(k):
        return m[k] if k in m else d.get(k)
    pipe = _sec(m, 'pipeline') or _sec(d, 'pipeline')
    com = _sec(pipe, 'commit')
    st = pick('status')
    st = st if st in ('integrated', 'rejected', 'flagged') else None
    fc = com.get('files_changed')
    desc = pick('description')
    return dict(present=True, reason=None, source=fs[-1].name, status=st,
                status_reason=None if st else 'integration output has no status',
                applied=pipe.get('applied') if isinstance(pipe.get('applied'), bool) else None,
                commit=dict(sha=com.get('sha'), branch=com.get('branch'),
                            files_changed=len(fc) if isinstance(fc, list) else None) if com else None,
                ran=pick('ran'), bench_available=pick('bench_available'),
                description=desc if isinstance(desc, str) else None)


def _ko_hw(node, nid):
    """Profiler counters of one node (`verify.hw_profile`) with the reason when absent; nothing is derived."""
    ver = _sec(node, 'verify')
    prof = _sec(ver, 'hw_profile')
    xve = _sec(prof, 'xve')
    nref = 'node #%s' % nid
    status, sreason = ver.get('hw_profile_status'), ver.get('hw_profile_reason')
    stalls = {k: _num(_sec(prof, 'stalls').get(k)) for k in _KO_STALLS} if _sec(prof, 'stalls') else None
    hx = dict(active_pct=_num(xve.get('active_pct')), stalled_pct=_num(xve.get('stalled_pct')),
              occupancy_pct=_num(xve.get('occupancy_pct')), xmx_active_pct=_num(xve.get('xmx_active_pct'))) if xve else None
    absent = None
    if isinstance(status, str) and status and status != 'collected':
        absent = 'hw_profile_status %s: %s' % (status, sreason)
    elif not prof and not status:
        absent = 'no hw_profile and no hw_profile_status on ' + nref
    elif not (stalls or hx):
        absent = 'no stalls or xve counters in the hw_profile of ' + nref
    asm, asm_reason = None, None
    pa = prof.get('asm')
    if isinstance(pa, dict):
        krows = []
        for k in (pa.get('kernels') if isinstance(pa.get('kernels'), list) else [])[:8]:
            if isinstance(k, dict):
                krows.append(dict(name=k.get('name'), asm_lines=_num(k.get('asm_lines')),
                                  dpas_count=_num(k.get('dpas_count')), send_count=_num(k.get('send_count')),
                                  mov_count=_num(k.get('mov_count'))))
        sf = pa.get('spill_fill_detected')
        asm = dict(dpas_count=_num(pa.get('dpas_count')), send_count=_num(pa.get('send_count')),
                   mov_count=_num(pa.get('mov_count')), spill_fill=sf if isinstance(sf, bool) else None,
                   kernels=krows, notes=pa.get('notes') if isinstance(pa.get('notes'), str) else None)
    else:
        asm_reason = 'no hw_profile.asm on ' + nref
    sn = prof.get('stalls_note')
    return dict(node=nid, status=status if isinstance(status, str) else None,
                reason=sreason if isinstance(sreason, str) else None, stalls=stalls, xve=hx,
                absent_reason=absent, asm=asm, asm_reason=asm_reason,
                stalls_note=sn if isinstance(sn, str) else None)


def _ko_kernel_view(run, nodes, best_node, contract_meta):
    """Kernel-class panel data from run files only; every absent part carries its reason, nothing is derived."""
    tr = Path(run) / 'trace'
    rf, hwn, tmeta = _read(tr / 'roofline.json'), _read(tr / 'hw_numbers.json'), _read(tr / 'meta.json')
    rf, hwn = rf if isinstance(rf, dict) else None, hwn if isinstance(hwn, dict) else None
    ksec, ksrc = _sec(tmeta, 'kernel'), 'trace/meta.json'
    if not ksec:
        ksec, ksrc = _sec(_read(tr / 'contract_meta.json'), 'kernel'), 'trace/contract_meta.json'
    if not ksec:
        ksec, ksrc = _sec(contract_meta, 'kernel'), 'input contract meta'
    bf = sorted(tr.glob('*_benchmark_agent_output.json'), key=_ko_step_key)
    bd = _read(bf[-1]) if bf else None
    bench = _sec(bd, 'perf') or _sec(_sec(bd, 'meta'), 'perf')
    nid = best_node if best_node is not None else 0
    node = next((x for x in nodes if x['node_id'] == nid), None)
    ver = _sec(node, 'verify')
    if not (rf or hwn or ksec or bench or ver):
        return dict(present=False, reason='no trace/roofline.json, hw_numbers.json, meta.json, benchmark perf or '
                                          'node verify in the run dir')
    classes, csrc, creason = [], {}, None
    bound = rf.get('bound') if rf else None
    if bound in ('compute', 'memory'):
        classes.append(bound)
        csrc[bound] = 'trace/roofline.json bound'
    else:
        creason = 'no bound in trace/roofline.json'
    stages, fscope = ksec.get('stages'), ksec.get('fusion_scope')
    if isinstance(stages, list) and len(stages) >= 2:
        classes.append('fused')
        csrc['fused'] = 'kernel.stages'
    elif fscope in _KO_FUSED_SCOPES:
        classes.append('fused')
        csrc['fused'] = 'kernel.fusion_scope'
    elif ksec.get('mega') is True or ksec.get('mono') is True:
        classes.append('fused')
        csrc['fused'] = 'kernel.mega' if ksec.get('mega') is True else 'kernel.mono'
    kname, opk = ksec.get('name'), ksec.get('op_kind')
    kname = kname if isinstance(kname, str) and kname else None
    opk = opk if isinstance(opk, str) and opk else None
    if opk is not None and opk.lower() == 'moe':
        classes.append('moe')
        csrc['moe'] = 'kernel.op_kind'
    elif opk is None and kname is not None and 'moe' in kname.lower().split('_'):
        classes.append('moe')
        csrc['moe'] = 'kernel.name'
    out = dict(present=True, reason=None, classes=classes, class_source=csrc, class_reason=creason)
    out['kernel'] = dict(name=kname, op_kind=opk, source=ksrc) if ksec else dict(
        reason='no kernel section in trace/meta.json, trace/contract_meta.json or the input contract')
    if rf:
        iu = _sec(rf, 'inputs_used')
        out['roof'] = dict(ai=_num(rf.get('ai')), ridge_point=_num(rf.get('ridge_point')),
                           compute_ms=_num(rf.get('compute_ms')), compute_ms_xmx=_num(rf.get('compute_ms_xmx')),
                           compute_ms_xve=_num(rf.get('compute_ms_xve')), memory_ms=_num(rf.get('memory_ms')),
                           bound=bound if isinstance(bound, str) else None,
                           flops_total=_num(iu.get('flops_total')), bytes_total=_num(iu.get('bytes_total')),
                           source='trace/roofline.json')
    else:
        out['roof'] = dict(reason='no trace/roofline.json in the run dir')
    if hwn:
        clk = _num(hwn.get('measured_clock_mhz'))
        out['peaks'] = dict(xmx_tflops=_num(hwn.get('xmx_tflops')), xve_tflops=_num(hwn.get('xve_tflops')),
                            bw_gbps=_num(hwn.get('bw_gbps')),
                            clock_mhz=clk if clk is not None else _num(hwn.get('nominal_clock_mhz')),
                            source='trace/hw_numbers.json')
    else:
        out['peaks'] = dict(reason='no trace/hw_numbers.json in the run dir')
    prof = _sec(ver, 'hw_profile')
    xve, hmem = _sec(prof, 'xve'), _sec(prof, 'memory')
    vperf = _sec(ver, 'perf')
    nref = 'node #%s' % nid
    if 'compute' in classes:
        xmx, dpas = _num(xve.get('xmx_active_pct')), _num(_sec(prof, 'asm').get('dpas_count'))
        c = dict(xmx_active_pct=xmx, dpas_count=dpas, node=nid,
                 achieved_reason='the run writes no achieved TFLOP/s; the monitor does not derive it')
        if xmx is None:
            c['xmx_reason'] = 'no hw_profile.xve.xmx_active_pct on ' + nref
        if dpas is None:
            c['dpas_reason'] = 'no hw_profile.asm.dpas_count on ' + nref
        out['compute'] = c
    if 'memory' in classes:
        dp, gbs, l3 = (_num(vperf.get('dram_bw_pct_of_peak')), _num(hmem.get('dram_bandwidth_gbs')),
                       _num(hmem.get('l3_hit_rate_pct')))
        m = dict(dram_bw_pct_of_peak=dp, dram_bandwidth_gbs=gbs, l3_hit_rate_pct=l3, node=nid,
                 achieved_reason='the run writes no achieved GB/s; the monitor does not derive it')
        if dp is None:
            m['dram_pct_reason'] = 'no verify.perf.dram_bw_pct_of_peak on ' + nref
        if gbs is None:
            m['dram_gbs_reason'] = 'no hw_profile.memory.dram_bandwidth_gbs on ' + nref
        if l3 is None:
            m['l3_reason'] = 'no hw_profile.memory.l3_hit_rate_pct on ' + nref
        out['memory'] = m
    if 'fused' in classes:
        st = []
        for s_ in bench.get('stages') if isinstance(bench.get('stages'), list) else []:
            if isinstance(s_, dict):
                st.append(dict(name=s_.get('name'), device_ms=_num(s_.get('device_ms')),
                               kernels=_num(s_.get('kernels')), share=_num(s_.get('share'))))
        fc = _sec(ver, 'fusion_check')
        f = dict(fusion_scope=fscope if isinstance(fscope, str) else None, stages=st, gap_ms=_num(bench.get('gap_ms')),
                 base_kernels_per_call=_num(bench.get('kernels_per_call')),
                 best_kernels_per_call=_num(fc.get('kernels_per_call')),
                 max_kernels_per_call=_num(fc.get('max_kernels_per_call')),
                 compliant=fc.get('compliant') if isinstance(fc.get('compliant'), bool) else None,
                 source='trace/*_benchmark_agent_output.json perf' if bench else None,
                 launch_gaps_reason='the run writes only the total gap_ms, no per-launch gaps')
        if not st:
            f['stages_reason'] = 'no perf.stages in the benchmark agent output'
        if not fc:
            f['fusion_reason'] = 'no fusion_check in the verify section of ' + nref
        out['fused'] = f
    if 'moe' in classes:
        out['moe'] = dict(expert_reason='the run writes no per-expert load (no KO contract field)')
    out['hw'] = _ko_hw(node, nid)
    return out


_KO_CASE_NAME = re.compile(r'^[A-Za-z0-9_.-]+$')


def _ko_case_floor(tdir, name, bcase, listname):
    """Floor of one shape case: (floor_ms, bound, src, reason); the case's own roofline file, else the benchmark's value."""
    if not (isinstance(name, str) and _KO_CASE_NAME.match(name)):
        return None, None, None, 'case name not usable as a file name'
    rf = _read(tdir / ('roofline_case_%s.json' % name))
    ms = _num(rf.get('roofline_ms')) if isinstance(rf, dict) else None
    if ms is not None:
        return ms, rf.get('bound') if isinstance(rf.get('bound'), str) else None, 'trace/roofline_case_%s.json' % name, None
    ms = _num(bcase.get('roofline_ms')) if isinstance(bcase, dict) else None
    if ms is not None:
        return ms, None, 'benchmark %s[].roofline_ms' % listname, None
    return None, None, None, 'no trace/roofline_case_%s.json and roofline_ms is null in the benchmark case' % name


def _ko_case_base(tdir):
    """(case_base, reason): support and boundary cases of the last benchmark output that lists any."""
    for f in sorted(tdir.glob('*_benchmark_agent_output.json'), key=_ko_step_key, reverse=True):
        bd = _read(f)
        perf = _sec(bd, 'perf')
        mperf = _sec(_sec(bd, 'meta'), 'perf')
        for src in (perf, mperf):
            if any(isinstance(src.get(k), list) and src.get(k) for k in ('support_cases', 'boundary_cases')):
                out = []
                for lst, role in (('support_cases', 'support'), ('boundary_cases', 'boundary')):
                    for c in src.get(lst) or []:
                        if not isinstance(c, dict):
                            continue
                        fl, bound, fsrc, why = _ko_case_floor(tdir, c.get('name'), c, lst)
                        out.append(dict(name=c.get('name'), role=role, base_ms=_num(c.get('latency_ms')),
                                        floor_ms=fl, floor_bound=bound, floor_src=fsrc, floor_reason=why))
                return out, None
    return [], 'the benchmark output lists no support_cases or boundary_cases'


def _ko_run_view(run, nodes, contract_meta, args=None):
    """Per-run pass shared by the workflow and every kernels run: attempts (K1/K4), best node and path,
    kernel roofline, kernel view."""
    names = _ko_support_names(contract_meta)
    tries = [n for n in nodes if n['node_id'] > 0]
    tdir = Path(run) / 'trace'
    card = _ko_contract_card(run, contract_meta)
    by_id = {n['node_id']: n for n in nodes}
    outs = _ko_impl_outputs(run)
    atts = [_ko_attempt(n, names, by_id, outs, card) for n in tries]
    case_base, case_base_reason = _ko_case_base(tdir)
    floors = {c['name']: c for c in case_base}
    for a in atts:
        for c in (a['support'] or {}).get('cases') or []:
            f = floors.get(c['name'])
            c['floor_ms'] = f['floor_ms'] if f else None
            c['floor_src'] = f['floor_src'] if f else None
            c['floor_reason'] = f['floor_reason'] if f else 'case not in the benchmark support or boundary cases'
            c['floor_above'] = (c['floor_ms'] > c['latency_ms']
                                if c['floor_ms'] is not None and c['latency_ms'] is not None else None)
    accepted = [(sp, n['node_id']) for n in tries if _sec(n, 'verify').get('accepted') is True
                for sp in [_ko_speedup(n)] if sp is not None]
    best_node = max(accepted, key=lambda x: x[0])[1] if accepted else None
    path = _ko_tree(atts, best_node)
    lite = _ko_budget_lite(contract_meta, args)
    cum = 0.0
    for a, n in zip(atts, tries):
        cum += _ko_budget_cost(n, lite)
        a['budget_used'] = round(cum, 2)
    douts = _ko_design_outputs(run)
    for a in atts:
        a['budget_written'], a['budget_written_src'], a['budget_written_reason'] = _ko_budget_written(douts, a['node'])
    bw = _ko_budget_written(douts, 0)
    base_step = dict(budget_written=bw[0], budget_written_src=bw[1], budget_written_reason=bw[2])
    used, mx = _ko_budget(nodes, contract_meta, args)
    bsrc = 'budget.attempts' if _sec(contract_meta, 'budget').get('attempts') else ('lite_mode' if lite else 'driver default')
    base = next((n for n in nodes if n['node_id'] == 0), None)
    base_ms = _num(_sec(_sec(base, 'verify'), 'perf').get('optimized_ms')) if base else None
    bf = sorted(tdir.glob('*_benchmark_agent_output.json'), key=_ko_step_key)
    bd = _read(bf[-1]) if bf else None
    bench = _sec(bd, 'perf') or _sec(_sec(bd, 'meta'), 'perf')
    return dict(attempts=atts, best_node=best_node, best_path=path, base_step=base_step,
                budget_used=round(used, 2), budget_max=mx, budget_max_source=bsrc,
                kernel_roofline=_ko_roofline(run, nodes, best_node, base_ms),
                case_base=case_base, case_base_reason=case_base_reason,
                kernel_view=_ko_kernel_view(run, nodes, best_node, contract_meta),
                agents=_ko_agents(run, None if (Path(run) / 'report.html').is_file() else _ko_trace_active(run)),
                best_curve=_ko_best_curve(atts), trust=_ko_trust(run, nodes, best_node, bench),
                contract_card=card, output_card=_ko_output_card(tdir))


def _ko_workflow(loc, rounds, root):
    """sec['workflow'] for a located run, or the declined shape."""
    stages = {k: 'pending' for k in _WF_STAGES}
    notes = {}
    out = dict(present=True, reason=None, run_id=None, run_dir=None, remote_host=None, stages=stages, notes=notes,
               current=None, tries=0, budget_used=0, budget_max=10, kept=0, dropped=0, baseline_ms=None,
               integration=None, report=False, sources=[], agent=None, best_speedup=None, best_node=None,
               target_speedup=None, mode=None, target_met=None, finished=False, finished_at=None, loop_back=None,
               attempts=[], mirror_at=None, mirror_error=None, best_path=[],
               kernel_roofline=dict(present=False, reason='no run located'),
               case_base=[], case_base_reason='no run located',
               kernel_view=dict(present=False, reason='no run located'),
               agents=[], best_curve=[], trust=None, contract_card=dict(present=False, reason='no run located'),
               output_card=dict(present=False, reason='no run located'),
               base_step=dict(budget_written=None, budget_written_src=None, budget_written_reason='no run located'))
    last = rounds[-1] if rounds else None
    if isinstance(last, dict) and last.get('optimize') in ('declined', 'waived', 'none'):
        out['stages'] = {k: 'skipped' for k in _WF_STAGES}
        notes['accept'] = 'not run this round'
        return out
    run = loc['run_dir']
    args = loc['args']
    meta = _sec(_sec(args, 'input_contract'), 'meta')
    nodes = _ko_nodes(run)
    trace = _ko_trace(run)
    report = (run / 'report.html').is_file()
    out.update(run_id=loc['run_id'], run_dir=_rel(run, root), report=report,
               sources=[_rel(loc['launch'], root), _rel(run, root)])
    out.update(mirror_at=loc.get('mirror_at'), mirror_error=loc.get('mirror_error'))
    tries = [n for n in nodes if n['node_id'] > 0]
    kept = sum(1 for n in tries if _sec(n, 'verify').get('accepted') is True)
    dropped = sum(1 for n in tries if _sec(n, 'verify') and _sec(n, 'verify').get('accepted') is not True)
    used, mx = _ko_budget(nodes, meta, args)
    base = next((n for n in nodes if n['node_id'] == 0), None)
    base_ms = _num(_sec(_sec(base, 'verify'), 'perf').get('optimized_ms')) if base else None
    out.update(tries=len(tries), budget_used=round(used, 2), budget_max=mx, kept=kept, dropped=dropped,
               baseline_ms=base_ms)
    strat = _sec(meta, 'optimization_strategy')
    tgt = _num(strat.get('target_speedup'))
    mode = strat.get('mode')
    accepted = [(sp, n['node_id']) for n in tries if _sec(n, 'verify').get('accepted') is True
                for sp in [_ko_speedup(n)] if sp is not None]
    best = max(accepted, key=lambda x: x[0]) if accepted else None
    out.update(best_speedup=best[0] if best else None, best_node=best[1] if best else None,
               target_speedup=tgt if tgt is not None else _KO_DEFAULT_TARGET,
               mode=mode if isinstance(mode, str) and mode else None,
               )
    view = _ko_run_view(run, nodes, meta, args)
    out.update(attempts=view['attempts'], best_path=view['best_path'], kernel_roofline=view['kernel_roofline'],
               case_base=view['case_base'], case_base_reason=view['case_base_reason'],
               kernel_view=view['kernel_view'], agents=view['agents'], best_curve=view['best_curve'],
               trust=view['trust'], contract_card=view['contract_card'], output_card=view['output_card'],
               budget_max_source=view['budget_max_source'], base_step=view['base_step'])
    if best:
        out['target_met'] = best[0] >= out['target_speedup']
    lb = _sec(trace.get('verify_agent'), 'loop_back').get('reason')
    out['loop_back'] = lb if isinstance(lb, str) and lb else None
    agent = None if report else _ko_trace_active(run)
    out['agent'] = agent
    newest = tries[-1] if tries else None
    director = trace.get('director_agent')
    refused = director is not None and director.get('verdict') == 'refuse'
    ev = dict(accept=director is not None, reference='benchmark_agent' in trace or base is not None,
              propose=bool(newest and _sec(newest, 'design')), write=bool(newest and _sec(newest, 'impl')),
              test=bool(newest and _sec(newest, 'verify')), keep=bool(newest and _sec(newest, 'verify')),
              engine='integration_agent' in trace, summary='report_agent' in trace or report)
    if refused:
        out['stages'] = {k: ('done' if k == 'accept' else 'skipped') for k in _WF_STAGES}
        notes['accept'] = 'refused'
        out['current'] = 'accept'
        return out
    idx = [i for i, k in enumerate(_WF_STAGES) if ev[k]]
    lastd = idx[-1] if idx else -1
    for i, k in enumerate(_WF_STAGES):
        stages[k] = 'done' if ev[k] else ('skipped' if i < lastd else 'pending')
    if 0 <= lastd < _WF_STAGES.index('keep') or lastd == _WF_STAGES.index('engine'):
        stages[_WF_STAGES[lastd + 1]] = 'active'
    active = next((k for k in _WF_STAGES if stages[k] == 'active'), None)
    done = [k for k in _WF_STAGES if stages[k] == 'done']
    out['current'] = active or (done[-1] if done else None)
    if not (nodes or trace or report):
        notes['accept'] = 'no trace yet'
    if base_ms is not None:
        notes['reference'] = '%.4g ms' % base_ms
    if tries:
        notes['propose'] = 'try %d' % len(tries)
        notes['write'] = '%g/%d used' % (round(used, 2), mx)
    if newest is not None and _sec(newest, 'verify'):
        sp = _ko_speedup(newest)
        if sp is not None:
            notes['test'] = '%.2fx vs ref' % sp
        notes['keep'] = 'last: kept' if _sec(newest, 'verify').get('accepted') is True else 'last: dropped'
    if ev['engine']:
        st = trace['integration_agent'].get('status')
        out['integration'] = st if st in _INTEG else None
        if isinstance(st, str) and st:
            notes['engine'] = st[:18]
    if report:
        notes['summary'] = 'report.html'
    out['finished'] = bool(report or out['integration'] in _INTEG)
    if out['finished']:
        if report:
            out['finished_at'] = _iso_mtime(run / 'report.html')
        else:
            fs = sorted((run / 'trace').glob('*_integration_agent_output.json'), key=_ko_step_key)
            out['finished_at'] = _iso_mtime(fs[-1]) if fs else None
    st = _KO_ROLE_STAGE.get(agent['role']) if agent else None
    if st:
        for k in _WF_STAGES:
            if stages[k] == 'active':
                stages[k] = 'pending'
        stages[st] = 'active'
        for k in _WF_STAGES[:_WF_STAGES.index(st)]:
            if stages[k] == 'pending':
                stages[k] = 'skipped'
        since = agent['since'][11:16] + 'Z' if agent.get('since') else None
        notes[st] = agent['role'].replace('_agent', '') + (f' since {since[:-1]}Z' if since else '')
        out['current'] = st
    return out


def _ko_support_names(meta):
    sc = meta.get('support_cases') if isinstance(meta, dict) else None
    return [c['name'] for c in sc if isinstance(c, dict) and isinstance(c.get('name'), str)] if isinstance(sc, list) else []


def _share_map(tables):
    """kernel -> share % from the first table row naming it (tables newest round first).

    Columns: `kernel` (else the first header starting `kernel`, e.g. `Kernel / span`) and `share*` (else `% of ...`,
    e.g. `% of token`, whose cells carry a trailing `%`)."""
    out = {}
    for rows in tables:
        if not rows:
            continue
        hdr = [str(c).strip().lower() for c in rows[0]]
        ki = next((i for i, c in enumerate(hdr) if c == 'kernel'), None)
        if ki is None:
            ki = next((i for i, c in enumerate(hdr) if c.startswith('kernel')), None)
        si = next((i for i, c in enumerate(hdr) if c.startswith('share')), None)
        if si is None:
            si = next((i for i, c in enumerate(hdr) if c.startswith('% of')), None)
        if ki is None or si is None:
            continue
        for r in rows[1:]:
            if len(r) > max(ki, si):
                v = _f(str(r[si]).strip().rstrip('%').strip())
                if v is not None:
                    out.setdefault(r[ki], v)
    return out


def _ko_support(v, names):
    """Support-case guard of a verify section: dict(ok, cases, missing) or None (no check, no contract names)."""
    names = list(names)
    sc = v.get('support_check') if isinstance(v, dict) else None
    if not isinstance(sc, dict):
        return dict(ok=None, cases=[], missing=names) if v and names else None
    cases, seen = [], set()
    for c in sc.get('cases') or []:
        if not isinstance(c, dict):
            continue
        seen.add(c.get('name'))
        cases.append(dict(name=c.get('name'), ok=c.get('correctness_passed') is True and c.get('build_ok') is not False,
                          latency_ms=_num(c.get('latency_ms')), baseline_ms=_num(c.get('baseline_ms')),
                          status=c.get('perf_status')))
    ok = sc.get('ok')
    return dict(ok=ok if isinstance(ok, bool) else None, cases=cases, missing=[x for x in names if x not in seen])


def _ko_fact_value(x):
    if isinstance(x, list) and x and all(isinstance(i, dict) for i in x):
        return ', '.join(str(i.get('name')) for i in x if i.get('name') is not None)
    if isinstance(x, dict):
        return json.dumps(x, separators=(',', ':'))
    return x


def _ko_facts(n, d, v, perf):
    """Design facts of one node copied from its file as {label, value, source}; the labels it lacks with the reason."""
    nref = 'node #%s' % n.get('node_id')
    bc = v.get('best_config') if isinstance(v.get('best_config'), dict) else None
    cfg = ' '.join('%s=%s' % (k, x) for k, x in bc.items() if k != 'config_id') if bc is not None else None
    tun = d.get('tunable_params')
    tun = (', '.join(str(i.get('name')) for i in tun if isinstance(i, dict) and i.get('name') is not None)
           if isinstance(tun, list) and tun else None)
    both = perf.get('warmup') is not None and perf.get('iters') is not None
    rows = (('GRF', 'verify.perf.grf_mode', perf.get('grf_mode'), True),
            ('tunables', 'design.tunable_params[].name', tun, False),
            ('grid', 'design.grid_geometry_change', d.get('grid_geometry_change'), False),
            ('phase', 'design.search_phase', d.get('search_phase'), False),
            ('clock MHz', 'verify.perf.act_freq_mhz', perf.get('act_freq_mhz'), True),
            ('power', 'verify.perf.power_state', perf.get('power_state'), True),
            ('GRF spill', 'impl.grf_spill', _sec(n, 'impl').get('grf_spill'), False),
            ('warmup / iters', 'verify.perf.warmup and verify.perf.iters',
             '%s / %s' % (perf.get('warmup'), perf.get('iters')) if both else None, True),
            ('config', 'verify.best_config', cfg if cfg else None, True))
    facts, absent = [], []
    for label, src, val, is_verify in rows:
        if val is None or val == '' or val == []:
            absent.append(dict(label=label, reason='node #%s has no verify section' % n.get('node_id') if (is_verify and not v)
                               else 'no %s on %s' % (src, nref)))
        else:
            facts.append(dict(label=label, value=_ko_fact_value(val), source=src))
    return facts, absent


def _ko_attempt(n, support_names=(), by_id=None, impl_outputs=(), contract=None):
    d, v = _sec(n, 'design'), _sec(n, 'verify')
    pat = _sec(d, 'pattern')
    change = pat.get('name') if isinstance(pat.get('name'), str) and pat.get('name') else None
    if change is None and isinstance(pat.get('rationale'), str) and pat.get('rationale'):
        change = pat['rationale'][:60]
    skills = []
    cand = [pat.get('skill_path')] if pat.get('source') == 'skill' else []
    for r in d.get('impl_skill_recommendations') or []:
        cand.append(r.get('skill_path') if isinstance(r, dict) else r)
    for s in cand:
        if isinstance(s, str) and s and s not in skills:
            skills.append(s)
    why = []
    if change is None:
        why.append('no design section')
    kept = v.get('accepted') if v else None
    if d and not d.get('direction_class'):
        why.append('no direction_class in the design section')
    if not v:
        why.append('no verify section (attempt not tested)')
    elif _ko_speedup(n) is None:
        why.append('no speedup in the verify section')
    kept = kept if isinstance(kept, bool) else None
    perf, cor = _sec(v, 'perf'), _sec(v, 'correctness')

    def isint(x):
        return isinstance(x, int) and not isinstance(x, bool)
    if isint(d.get('base_node_id')) and d['base_node_id'] >= 0:
        base, base_source, base_reason = d['base_node_id'], 'design', None
    elif isint(n.get('parent_id')) and n['parent_id'] >= 0:
        base, base_source, base_reason = n['parent_id'], 'parent_id', None
    else:
        base, base_source = None, None
        base_reason = 'no base_node_id in the design section and no parent_id in the node'
    rpct = _num(perf.get('roofline_pct'))
    rreason = None
    if rpct is None:
        rreason = ('not tested (no verify section)' if not v
                   else 'no roofline_pct in the verify section (run older than the per-node roofline)')
    ps = d.get('profiling_summary')
    if isinstance(ps, dict) and isinstance(ps.get('bottleneck_summary'), str) and ps['bottleneck_summary'].strip():
        guided_by, unmeasured, guided_reason = (ps['bottleneck_summary'].strip(),
                                                ps.get('designed_without_measurement') is True, None)
    else:
        guided_by, unmeasured = None, None
        guided_reason = 'no design section' if not d else 'no profiling_summary in the design section'
    la = d.get('ledger_action')
    graft = la.get('ledger_node_id') if (isinstance(la, dict) and la.get('action') == 'graft_comeback'
                                         and isint(la.get('ledger_node_id'))) else None
    rc = rd = rr = None
    if cor.get('checked') is not False and isinstance(cor.get('passed'), bool):
        correct, correct_reason = cor['passed'], None
    else:
        correct = None
        correct_reason = ('correctness not checked' if cor.get('checked') is False
                          else 'no verify.correctness.passed in the node')
    ncheck = _sec(v, 'noise_check')
    sob = _num(_sec(v, 'perf').get('speedup_over_base'))
    rnote, rbasis = perf.get('note'), perf.get('roofline_basis')
    rnote = rnote if isinstance(rnote, str) and rnote.strip() else None
    rbasis = rbasis if isinstance(rbasis, str) and rbasis.strip() else None
    if kept is False:
        sup = v.get('support_check')
        bf = v.get('boundary_failures')
        if cor.get('checked') is False:
            rc, rd = 'correctness', 'no runnable build (correctness not checked)'
        elif cor.get('passed') is False:
            rc, rd = 'correctness', 'correctness failed'
            if cor.get('metric') is not None and cor.get('measured') is not None:
                rd += ' (%s %s)' % (cor['metric'], cor['measured'])
        elif isinstance(sup, dict) and sup.get('ok') is False:
            rc, rd = 'support', 'support cases failed'
        elif isinstance(bf, list) and bf:
            rc, rd = 'support', 'boundary cases failed: ' + ', '.join(str(x) for x in bf)
        elif v.get('noise_bound') is True:
            rc, rd = 'noise_bound', 'gain within measurement noise'
            nc = _sec(v, 'noise_check')
            g, nz = _num(nc.get('gain_pct')), _num(nc.get('noise_pct'))
            if g is not None and nz is not None:
                rd += ' (gain %.3g %% <= 2 x noise %.3g %%)' % (g, nz)
        elif sob is not None and sob < 1.0:
            rc, rd = 'slower', '%.2fx vs base' % sob
        else:
            rr = ('dropped; verify names no class (no correctness or support failure, no noise_bound, '
                  'no speedup_over_base below 1)')
    ntype = d.get('node_type') if isinstance(d.get('node_type'), str) and d.get('node_type') else n.get('node_type')
    ntype = ntype if isinstance(ntype, str) and ntype else None
    sweep, sweep_reason = None, None
    sr = v.get('sweep_results')
    if ntype != 'sweep':
        sweep_reason = 'not a sweep node'
    elif not (isinstance(sr, list) and sr):
        sweep_reason = 'sweep node has no verify.sweep_results'
    else:
        bc = v.get('best_config') if isinstance(v.get('best_config'), dict) else {}
        cells = []
        bid = bc.get('config_id')
        bcfg = {k: x for k, x in bc.items() if k != 'config_id'}
        for c in sr:
            if not isinstance(c, dict):
                continue
            cfg = c.get('config')
            if bid is not None and c.get('config_id') is not None:
                hit = c.get('config_id') == bid
            else:
                hit = (bool(bcfg) and isinstance(cfg, dict) and 'config_id' not in cfg and cfg == bcfg
                       and (c.get('grf') == bcfg.get('grf') if 'grf' in bcfg else True))
            cells.append(dict(config=cfg, grf=c.get('grf'), build_ok=c.get('build_ok'),
                              correctness_passed=c.get('correctness_passed'),
                              optimized_ms=_num(c.get('optimized_ms')), best=hit,
                              spill_bytes=_num(c.get('spill_bytes'))))
        sweep = dict(cells=cells, best_config=v.get('best_config') if isinstance(v.get('best_config'), dict) else None)
    hw = _ko_hw(n, n['node_id'])
    stalls = {k: x for k, x in (hw['stalls'] or {}).items() if x is not None}
    hw['hot_stall'] = max(stalls, key=lambda k: stalls[k]) if stalls else None
    bnode = (by_id or {}).get(base) if base is not None else None
    delta = {}
    if bnode is not None:
        bhw = _ko_hw(bnode, base)
        for grp in ('stalls', 'xve'):
            for k, x in (hw[grp] or {}).items():
                y = (bhw[grp] or {}).get(k)
                if x is not None and y is not None:
                    delta[k] = round(x - y, 6)
    hw['delta_to_base'] = delta
    fcheck = _sec(v, 'fusion_check')
    kpc, kmax, kcomp = _num(fcheck.get('kernels_per_call')), _num(fcheck.get('max_kernels_per_call')), fcheck.get('compliant')
    bperf = _sec(_sec(bnode, 'verify'), 'perf') if bnode is not None else {}
    tries = _ko_impl_tries(n, impl_outputs, contract)
    facts, facts_absent = _ko_facts(n, d, v, perf)
    bcf = v.get('best_config')
    config = {k: x for k, x in bcf.items() if k != 'config_id'} if isinstance(bcf, dict) else None
    return dict(node=n['node_id'], facts=facts, facts_absent=facts_absent, config=config, change=change, direction=d.get('direction_class'), phase=d.get('search_phase'),
                kept=kept, speedup=_ko_speedup(n), skills=skills,
                skills_reason=None if skills else ('no skill: pattern source novel' if pat.get('source') == 'novel'
                                                  else 'no skill recorded'),
                reason='; '.join(why) or None, support=_ko_support(v, support_names),
                base=base, base_source=base_source, base_reason=base_reason,
                roofline_pct=rpct, roofline_reason=rreason,
                guided_by=guided_by, unmeasured=unmeasured, guided_reason=guided_reason,
                graft_from=graft, reject_class=rc, reject_detail=rd, reject_reason=rr,
                over_base=sob, roofline_note=rnote, roofline_basis=rbasis,
                correct=correct, correct_reason=correct_reason,
                noise_gain_pct=_num(ncheck.get('gain_pct')), noise_pct=_num(ncheck.get('noise_pct')),
                node_type=ntype, sweep=sweep, sweep_reason=sweep_reason, hw=hw,
                kernels_per_call=kpc, max_kernels_per_call=kmax,
                kpc_compliant=kcomp if isinstance(kcomp, bool) else None,
                kpc_reason=None if fcheck else 'no verify.fusion_check in the node',
                optimized_ms=_num(perf.get('optimized_ms')), base_ms=_num(bperf.get('optimized_ms')), **tries)


def _ko_kname(contract):
    """Kernel name of an input contract: `kernel.name`, or `meta.kernel.name` in the launch-args shape."""
    c = contract if isinstance(contract, dict) else {}
    n = _sec(c, 'kernel').get('name') or _sec(_sec(c, 'meta'), 'kernel').get('name')
    return n if isinstance(n, str) and n else None


def _ko_combination(contract):
    """FFI names of an input contract's `kernel.combination[]` (or the `meta.kernel` launch-args shape)."""
    c = contract if isinstance(contract, dict) else {}
    comb = _sec(c, 'kernel').get('combination')
    if comb is None:
        comb = _sec(_sec(c, 'meta'), 'kernel').get('combination')
    return [x for x in comb if isinstance(x, str) and x] if isinstance(comb, list) else []


def _share_lookup(shares, kernel, combination):
    """Share for a run kernel: exact table cell, else the cell minus a trailing ` (...)` note or its first `code` span,
    else a combination entry; last, a combination FFI name extending a table name by a `_suffix` (longest wins)."""
    if not kernel:
        return None
    if kernel in shares:
        return shares[kernel]
    stripped = {}
    for cell, v in shares.items():
        c = cell.strip()
        i = c.find(' (')
        if c.endswith(')') and i > 0:
            c = c[:i].rstrip()
        stripped.setdefault(c.strip('`'), v)
        m = re.search(r'`([A-Za-z_][A-Za-z0-9_]*)`', cell)
        if m:
            stripped.setdefault(m.group(1), v)
    for name in [kernel] + list(combination):
        if name in stripped:
            return stripped[name]
    pre = [c for c in stripped for name in combination if c and name.startswith(c + '_')]
    return stripped[max(pre, key=len)] if pre else None


def _ko_launch_contracts(tmp):
    """run_id -> input_contract of every `.laiath/tmp/*/` and `.laiath/tmp/*/*/` kernel_optimizer_launch_args.json
    that names a kernel: the task dir and its subdirs (`ko-*/`) each hold the launch args of one or more runs.
    Also scans `.laiath/tasks/*/scratch/ko-r*/` (the current location; `tmp` is `<root>/.laiath/tmp`)."""
    out = {}
    tasks = Path(tmp).parent / 'tasks'
    files = []
    for pat in ('*/kernel_optimizer_launch_args*.json', '*/*/kernel_optimizer_launch_args*.json'):
        files.extend(sorted(Path(tmp).glob(pat)))
    files.extend(sorted(tasks.glob('*/scratch/ko-r*/kernel_optimizer_launch_args*.json')))
    for f in files:
        doc = _read(f)
        args = _sec(doc, 'args')
        rid = args.get('run_id')
        contract = args.get('input_contract')
        if isinstance(rid, str) and rid and _ko_kname(contract):
            out.setdefault(rid, contract)
    return out


def _ko_kernels(loc, rounds, tables):
    run0 = loc['runs_root']
    others = None  # lazily scanned launch args of other runs
    found = {}
    srcs = []
    mroot = loc.get('mirror_root')
    # mirror dirs first, local dirs after: a local dir with memory nodes overwrites the mirror of the same run id;
    # a node-less local dir is never a candidate, so it never displaces the mirror.
    if mroot is not None and Path(mroot).is_dir():
        srcs.extend(m for m in sorted(Path(mroot).iterdir()) if (m / '.mirror.json').is_file())
    if run0 is not None and Path(run0).is_dir():
        srcs.extend(Path(run0).iterdir())
    for d in srcs:
        d = _ko_eff(d) if d.is_dir() else d
        if d.is_dir() and (any(d.glob('memory/node_*.json')) or any(d.glob('memory/nodes/*.json'))):
            try:
                found[d.name] = (d.stat().st_mtime, d)
            except OSError:
                continue
    launch_contracts = {}
    for lf in loc.get('launches') or []:
        largs = _sec(_read(lf), 'args')
        lrid = largs.get('run_id') if isinstance(largs.get('run_id'), str) else None
        if isinstance(largs.get('run_dir'), str) and largs['run_dir']:
            lsrc = [_ko_path(largs['run_dir'], loc['tmp'].parents[1])]
        elif isinstance(largs.get('workflow_dir'), str) and largs['workflow_dir'] and lrid:
            lsrc = [_ko_path(largs['workflow_dir'], loc['tmp'].parents[1]) / '.runs' / lrid]
        else:
            lsrc = []
        lsrc.append(_ko_local_copy(lf, lrid))
        for d in lsrc:
            if d is None:
                continue
            d = _ko_eff(d) if d.is_dir() else d
            if d.is_dir() and _ko_nodes(d):
                try:
                    found[d.name] = (d.stat().st_mtime, d)
                except OSError:
                    continue
                if lrid and _ko_kname(largs.get('input_contract')):
                    launch_contracts[d.name] = largs['input_contract']
    cands = list(found.values())
    if not cands:
        return dict(present=False, reason='no run has memory nodes yet', runs=[])
    cands = sorted(cands, key=lambda x: x[0], reverse=True)[:_MAX_KO_RUNS]
    oldest_first = [d for _, d in reversed(cands)]
    tuned = [r for r in rounds if isinstance(r, dict) and r.get('optimize') == 'run']
    labels = None
    if len(tuned) == len(oldest_first):
        labels, cnt = {}, {'prefill': 0, 'decode': 0}
        for d, r in zip(oldest_first, tuned):
            ph = _phase(r.get('metric'))
            cnt[ph] += 1
            labels[d.name] = ('P' if ph == 'prefill' else 'D') + str(cnt[ph])
    shares = _share_map(tables)
    runs = []
    for mt, d in cands:
        nodes = _ko_nodes(d)
        kernel = None
        contract = None
        if d.name == loc['run_id']:
            contract = loc['args'].get('input_contract')
            kernel = _ko_kname(contract)
        if kernel is None:
            contract = _read(d / 'input_contract.json')
            kernel = _ko_kname(contract)
        if kernel is None and d.name in launch_contracts:
            contract = launch_contracts[d.name]
            kernel = _ko_kname(contract)
        if kernel is None and isinstance(loc.get('launch'), Path):
            if others is None:
                others = _ko_launch_contracts(loc['tmp'])
            if d.name in others:
                contract = others[d.name]
                kernel = _ko_kname(contract)
        kernel = kernel if isinstance(kernel, str) else None
        base = next((n for n in nodes if n['node_id'] == 0), None)
        base_ms = _num(_sec(_sec(base, 'verify'), 'perf').get('optimized_ms')) if base else None
        acc = [_num(_sec(_sec(n, 'verify'), 'perf').get('optimized_ms')) for n in nodes
               if n['node_id'] > 0 and _sec(n, 'verify').get('accepted') is True]
        acc = [x for x in acc if x]
        best = min(acc) if acc else None
        sp = round(base_ms / best, 2) if base_ms and best else None
        sreason = None
        if sp is None:
            sreason = 'no baseline node' if base_ms is None else 'no kept attempt'
        share = _share_lookup(shares, kernel, _ko_combination(contract))
        if share is not None:
            share_reason = None
        elif not shares:
            share_reason = 'no hotspot table'
        else:
            share_reason = f'kernel name not in any table row ({kernel})'
        cmeta = _sec(contract, 'meta')
        rv = _ko_run_view(d, nodes, cmeta)
        atts = rv['attempts']
        strat = _sec(cmeta, 'optimization_strategy')
        tgt = _num(strat.get('target_speedup'))
        kept_sp = [a['speedup'] for a in atts if a['kept'] is True and a['speedup'] is not None]
        runs.append(dict(run_id=d.name, kernel=kernel, mtime=mt,
                         target_speedup=tgt if tgt is not None else _KO_DEFAULT_TARGET,
                         best_speedup=max(kept_sp) if kept_sp else None,
                         mode=strat.get('mode') if isinstance(strat.get('mode'), str) and strat.get('mode') else None,
                         kernel_reason=None if kernel else 'kernel name not in the run dir or any .laiath/tmp launch args',
                         round=labels.get(d.name) if labels else None,
                         round_reason=None if labels else f'run count {len(oldest_first)} differs from tuned rounds {len(tuned)}',
                         share_pct=share,
                         share_reason=share_reason,
                         base_ms=base_ms, best_ms=best, speedup=sp, speed_reason=sreason,
                         attempts=atts, best_node=rv['best_node'], best_path=rv['best_path'],
                         kernel_roofline=rv['kernel_roofline'], kernel_view=rv['kernel_view'],
                         case_base=rv['case_base'], case_base_reason=rv['case_base_reason'],
                         agents=rv['agents'], best_curve=rv['best_curve'], trust=rv['trust'],
                         contract_card=rv['contract_card'], output_card=rv['output_card'],
                         budget_used=rv['budget_used'], budget_max=rv['budget_max'],
                         budget_max_source=rv['budget_max_source'], base_step=rv['base_step']))
    return dict(present=True, reason=None, runs=runs)


def _ko_runs(task_dir, rounds, hotspot_tables):
    """(workflow, kernels) sections from the tuning run's own artifacts; absent shapes carry their reason."""
    td = Path(task_dir)
    root = td.parents[2]
    loc, why = _ko_locate(td, root)
    last = rounds[-1] if rounds else None
    declined = isinstance(last, dict) and last.get('optimize') in ('declined', 'waived', 'none')
    if loc is None:
        wf = _ko_workflow(None, rounds, root) if declined else dict(present=False, reason=why)
        return wf, dict(present=False, reason=why, runs=[])
    from datetime import datetime, timezone
    et = loc['args'].get('exec_target') if isinstance(loc['args'].get('exec_target'), dict) else {}
    host = et.get('ssh_host') if isinstance(et.get('ssh_host'), str) and et.get('ssh_host') else None
    meta = dict(run_id=loc['run_id'], kernel=_ko_kname(loc['args'].get('input_contract')),
                combination=_ko_combination(loc['args'].get('input_contract')), remote_host=host,
                launched_at=datetime.fromtimestamp(loc['launched_at'], timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
    rr = loc['runs_root']
    kernels = _ko_kernels(loc, rounds, hotspot_tables)
    if not kernels['present'] and not ((rr is not None and Path(rr).is_dir())
                                       or (loc.get('mirror_root') is not None and Path(loc['mirror_root']).is_dir())):
        kernels = dict(present=False, reason=loc['absent'] or 'no run directory', runs=[])
    if declined:
        return _ko_workflow(None, rounds, root), kernels
    if isinstance(last, dict) and last.get('optimize') == 'run' and last.get('state') == 'pending':
        at = _epoch(last.get('at'))
        if at is not None and loc['launched_at'] < at:
            return dict(present=False, reason=f"no tuning run launched for R{last.get('n')} yet "
                                              f"(newest launch {loc['run_id']}, {meta['launched_at']}, predates the round)",
                        for_round=False, **meta), kernels
    open_last = isinstance(last, dict) and last.get('optimize') == 'run' and \
        (last.get('state') == 'pending' or not last.get('run_after'))
    if loc['absent']:
        return dict(present=False, reason=loc['absent'], for_round=open_last, **meta), kernels
    wf = _ko_workflow(loc, rounds, root)
    wf.update(meta, for_round=open_last)
    return wf, kernels


_BASIS_KEYS = ('schema', 'platform', 'bandwidth_gbps', 'xmx_tflops', 'weight_bytes', 'flops_per_token', 'pct',
               'pct_by_metric', 'batch', 'spec_width', 'prefill_ref_mhz', 'prefill_chunk', 'prefill_chunk_source',
               'chunk_eta', 'decode_min_tok_s', 'penalty_model', 'accept_len')
_MAX_LOG_BYTES = 1 << 20
_NO_CLOCK = dict(factor=1, median_mhz=None, ref_mhz=None, source=None, note='factor=1 (no clock source)')


def _kv(line):
    out = {}
    for tok in line.split():
        if '=' in tok:
            k, v = tok.split('=', 1)
            out[k] = v
    return out


def _fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _run_logs(td, limit=3):
    """Newest `limit` (None: all) `<task>/runs/**/*.log` files, each <= 1 MiB: [(path, lines)] newest first."""
    if not td:
        return []
    cand = []
    base = td / 'runs'
    for root, dirs, files in os.walk(base, onerror=lambda e: None):
        depth = 0 if Path(root) == base else len(Path(root).relative_to(base).parts)
        if depth >= 4:
            dirs[:] = []
        for name in files:
            if not name.endswith('.log'):
                continue
            f = Path(root) / name
            try:
                st = f.stat()
                if f.is_file() and st.st_size <= _MAX_LOG_BYTES:
                    cand.append((st.st_mtime, f))
            except OSError:
                continue
    out = []
    for _, f in sorted(cand, key=lambda x: x[0], reverse=True)[:limit]:
        try:
            out.append((str(f), f.read_text(encoding='utf-8', errors='replace').splitlines()))
        except OSError:
            continue
    return out


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if not n:
        return None
    return xs[n // 2] if n % 2 else (xs[n // 2 - 1] + xs[n // 2]) / 2


def _runlog_points(logs, td=None):
    """Median prefill / decode tok/s and prefill tokens over `PERF_POINT ... valid=true` lines; groups merged over the newest 3 logs, newest log wins per ctx.

    A wall-excluded point (perf_wall.point_counts, display only: the driver filtered it already) is listed in the
    group's `points` with `excluded: true` and is not used for the value. The group's `wall` is the block's
    PERF_WALL_SUMMARY (perf_wall.parse_summary), None when perf_wall is unimportable."""
    merged, top = {}, None
    pw = _scripts_mod('perf_wall', td)
    for path, lines in logs:  # newest first
        raw = {}
        summ = {}
        cur = None
        for ln in lines:
            if ln.startswith('ME_PERF '):
                kv = _kv(ln)
                if kv.get('ctx') is not None:
                    cur = _ctx_key(kv['ctx'])
            elif ln.startswith('PERF_WALL_SUMMARY'):
                summ.setdefault(cur, []).append(ln)
            elif ln.startswith('PERF_POINT '):
                kv = _kv(ln)
                key = _ctx_key(kv['ctx']) if kv.get('ctx') is not None else cur
                excl = bool(pw) and pw.point_counts(kv)[1]
                if kv.get('valid') == 'true':
                    g = raw.setdefault(key, dict(prefill_tps=[], decode_tps=[], prefill_tokens=[], points=[]))
                    g['points'].append(dict(req=kv.get('req'), excluded=excl))
                    if excl:
                        continue
                    for k, lst in g.items():
                        if k == 'points':
                            continue
                        x = _fnum(kv.get(k))
                        if x is not None:
                            lst.append(x)
        for c, g in raw.items():
            if (g['prefill_tps'] or g['decode_tps']) and c not in merged:
                merged[c] = dict(path=path, n=max(len(g['prefill_tps']), len(g['decode_tps'])),
                                 prefill_tps=_median(g['prefill_tps']), decode_tps=_median(g['decode_tps']),
                                 prefill_tokens=_median(g['prefill_tokens']), points=g['points'],
                                 wall=pw.parse_summary('\n'.join(summ.get(c, []))) if pw else None)
                if top is None:
                    top = path
    return dict(path=top, by_ctx=merged) if merged else None


def _wall_marks(log_path, td=None):
    """Per-request wall marks of one run log: {(ctx, phase): {'state', 'excluded', 'marks', 'dropped'}}, phase
    `prefill` / `decode`; None when perf_wall is unimportable.

    Inside each `ME_PERF ctx=` block every `PERF_WALL ... action=retested` (v2) or `action=excluded` (v1) line is
    joined to the PERF_POINT of the same `req=` (one mark per request and phase; `action=retry` lines are not
    marks). A line with `metric=` marks only that phase; a line without it marks both. A mark carries req, kind, rule, value,
    limit, `tps` (the request's own tps of the phase) and `rel` = tps / median tps of the block's clean valid points.
    No clean valid point or median 0 -> the mark is dropped and counted in `dropped`. `state` is the block's
    PERF_WALL_SUMMARY state ('unknown' without wall keys). Display only: no value, trust or gain changes.
    Lines are parsed through the perf_wall module (parse_summary, parse_kv, point_counts), no regex copy."""
    pw = _scripts_mod('perf_wall', td)
    if pw is None:
        return None
    try:
        lines = Path(log_path).read_text(encoding='utf-8', errors='replace').splitlines()
    except (OSError, ValueError, TypeError):
        return {}
    blocks, order, cur = {}, [], None
    for ln in lines:
        if ln.startswith('ME_PERF '):
            kv = _kv(ln)
            if kv.get('ctx') is not None:
                cur = _ctx_key(kv['ctx'])
                if cur not in blocks:
                    blocks[cur] = dict(points={}, walls=[], summ=[])
                    order.append(cur)
        elif cur is not None and ln.startswith('PERF_WALL_SUMMARY'):
            blocks[cur]['summ'].append(ln)
        elif cur is not None and ln.startswith('PERF_WALL '):
            kv = pw.parse_kv(ln)
            if kv.get('action') in (pw.ACT_RETESTED, 'excluded'):   # v2 retested; v1 excluded
                blocks[cur]['walls'].append(kv)
        elif cur is not None and ln.startswith('PERF_POINT '):
            kv = pw.parse_kv(ln)
            if kv.get('req') is not None:
                blocks[cur]['points'][kv['req']] = kv
    num = lambda v: _fnum(v) if _fnum(v) is not None else v  # noqa: E731
    out = {}
    for ctx in order:
        b = blocks[ctx]
        summ = pw.parse_summary('\n'.join(b['summ']))
        state = summ.get('state') or 'unknown'
        v2 = {k: summ.get(k) for k in ('sensors', 'reason', 'low')} if summ.get('v') == 2 else {}
        for ph in ('prefill', 'decode'):
            key = f'{ph}_tps'
            clean = [_fnum(k.get(key)) for k in b['points'].values()
                     if k.get('valid') == 'true' and pw.point_counts(k)[0]]
            med = _median([x for x in clean if x is not None])
            marks, dropped, seen = [], 0, set()
            for w in b['walls']:
                if w.get('metric') in ('prefill', 'decode') and w.get('metric') != ph:
                    continue   # v2 line of the other metric; a line without metric marks both phases
                if w.get('req') in seen:
                    continue
                seen.add(w.get('req'))
                tps = _fnum((b['points'].get(w.get('req')) or {}).get(key))
                if not med or tps is None:
                    dropped += 1
                    continue
                mk = dict(req=int(w['req']) if str(w.get('req')).isdigit() else w.get('req'),
                          kind=w.get('kind'), rule=w.get('rule'), value=num(w.get('value')),
                          limit=num(w.get('limit')), tps=tps, rel=tps / med)
                if w.get('outcome') is not None:   # v2 retested line (v1 excluded lines carry none of these)
                    mk.update(first=num(w.get('first')), retest=num(w.get('retest')), outcome=w.get('outcome'))
                marks.append(mk)
            out[(ctx, ph)] = dict(state=state, excluded=len(seen), marks=marks, dropped=dropped, **v2)
    return out


class _WallSrc:
    """Resolves the run log behind a curve point and caches `_wall_marks` per log (display only)."""

    def __init__(self, td, metrics):
        self.td = td
        self.by_id = {m.get('id'): m for m in metrics or []}
        self.bounds = {m['id']: (m['bound'], True) for m in metrics or [] if m.get('bound')}
        self._names = None
        self._marks = {}
        self._recs = None

    def names(self):
        if self._names is None:
            self._names = {Path(p).name: p for p, _l in _run_logs(self.td, None)} if self.td else {}
        return self._names

    def marks(self, path):
        if path not in self._marks:
            self._marks[path] = _wall_marks(path, self.td)
        return self._marks[path]

    def key(self, pid):
        m = self.by_id.get(pid) or {}
        return _ctx_key(m.get('ctx')), ('prefill' if str(pid).startswith('prefill') else 'decode')

    def log_for(self, src, pid, pct):
        """-> (path | None, reason | None) of a point source: ('log', basename) | ('base', row) | ('prov',)."""
        if not self.td or not src:
            return None, 'no-log'
        name = None
        if src[0] == 'log':
            name = src[1]
        elif src[0] == 'base':
            row = src[1]
            name = (row.get('run_before_log') or {}).get(pid)
            if name is None:
                if self._recs is None:
                    self._recs = _run_records(self.td, self.bounds)
                hit = [r for r in self._recs if r['points'].get(pid) is not None and pct is not None
                       and abs(r['points'][pid] - pct) <= 0.05 and r['ts'] <= str(row.get('at') or '')]
                if not hit:
                    return None, 'no-log'
                name = max(hit, key=lambda r: r['ts'])['log']
        else:  # provisional: the newest of the current measurement's logs that has a block for the ctx
            ck = self.key(pid)
            for path, _l in _run_logs(self.td):
                got = self.marks(path)
                if got is None:
                    return None, 'loader-failed'
                if ck in got:
                    return path, None
            return None, 'no-log'
        if not name:
            return None, 'no-log'
        path = self.names().get(name)
        return (path, None) if path else (None, 'log-missing')

    def attach(self, pid, pt, src):
        """Set pt['wall'] and pt['wall_marks'] (list, with pct) or pt['wall_marks_reason']."""
        pt['wall'], pt['wall_marks'] = None, []
        path, why = self.log_for(src, pid, pt.get('pct'))
        got = None
        if path is not None:
            got = self.marks(path)
            if got is None:
                why = 'loader-failed'
            else:
                got = got.get(self.key(pid))
                why = 'no-log' if got is None else None
        if why is None:
            pt['wall'] = dict(state=got['state'], excluded=got['excluded'],
                              **{f: got[f] for f in ('sensors', 'reason', 'low') if f in got})
            if got['state'] == 'unknown':
                why = 'unknown'
            else:
                pt['wall_marks'] = [dict(req=k['req'], kind=k['kind'], rule=k['rule'], value=k['value'],
                                         limit=k['limit'], tps=k['tps'], pct=round(pt['pct'] * k['rel'], 1),
                                         **{f: k[f] for f in ('first', 'retest', 'outcome') if f in k})
                                    for k in got['marks']]
                pt['wall_marks_dropped'] = got['dropped']
        if why is not None:
            pt['wall_marks_reason'] = why


def _runlog_clock(logs):
    for path, lines in logs:
        for ln in reversed(lines):
            if ln.startswith('PERF_CLOCK prefill ') and 'unavailable' not in ln:
                kv = _kv(ln)
                f = _fnum(kv.get('factor'))
                if f is not None:
                    return dict(factor=f, median_mhz=_fnum(kv.get('median_mhz')), ref_mhz=_fnum(kv.get('ref_mhz')),
                                source=path)
    return None


def _target_rule(phase, basis, ref_mhz, chunk_eta, basis_key=None, point=None):
    b = basis or {}
    by = b.get('pct_by_metric') if isinstance(b.get('pct_by_metric'), dict) else {}
    is_spec = phase == 'decode' and isinstance(basis_key, str) and basis_key.startswith('spec_decode')
    pct = None
    if is_spec:  # spec metric: the point's spec_decode_pct, else pct_by_metric['spec_decode']
        pct = (point or {}).get('spec_decode_pct')
        if pct is None:
            pct = by.get('spec_decode')
    if pct is None:
        pct = by.get(phase)
    if pct is None and phase == 'decode':
        pct = b.get('pct')
    pct = int(pct) if isinstance(pct, (int, float)) and float(pct).is_integer() else pct
    if phase == 'decode':
        if pct is None:
            return None
        kind = 'spec' if is_spec or (_num(b.get('spec_width')) or 1) > 1 else 'AR'
        return f"decode >= {pct}% of roofline ({kind} {pct}, batch {b.get('batch') if b.get('batch') is not None else 1})"
    parts = [f"prefill >= {pct}%" if pct is not None else 'prefill']
    if ref_mhz is not None:
        r = _num(ref_mhz)
        parts.append(f"at ref clock {int(r) if r is not None and r.is_integer() else ref_mhz} MHz")
    if chunk_eta is not None:
        parts.append(f"chunk eta {chunk_eta}")
    return ' '.join(parts[:2]) + (', ' + parts[2] if len(parts) > 2 else '')


def _wall_brief(w):
    """{state, excluded, sensors, reason, low} of a perf_wall.parse_summary dict (v2 adds sensors / reason / low,
    v1 `excluded`); None when there is none (loader failed)."""
    if not isinstance(w, dict):
        return None
    try:
        n = int(w.get('excluded') or 0)
    except (TypeError, ValueError):
        n = 0
    out = dict(state=w.get('state') or 'unknown', excluded=n)
    if w.get('v') == 2:   # v1 / unknown summaries keep the two-key shape
        out.update(sensors=w.get('sensors'), reason=w.get('reason'), low=w.get('low') or 0)
    return out


def _ctx_key(v):
    f = _fnum(v)
    return None if v is None else (str(int(f)) if f is not None and f.is_integer() else str(v))


def _pick_group(runpts, mctx):
    """The run-log median group for a phase: its metric ctx, else the ctx-less group, else the lone group only when the metric has no ctx."""
    groups = (runpts or {}).get('by_ctx') or {}
    key = _ctx_key(mctx)
    if key is not None and key in groups:
        return groups[key]
    if None in groups:
        return groups[None]
    return next(iter(groups.values())) if (len(groups) == 1 and key is None) else None


def _phases(metrics, rounds_raw, basis, runpts, hsrc, loop=None):
    out = {}
    lph = (loop or {}).get('phases') or {}
    for ph in ('prefill', 'decode'):
        ms = [m for m in metrics if m['phase'] == ph]
        done = sum(1 for r in rounds_raw if (str(r.get('metric')).startswith('prefill') == (ph == 'prefill')))
        mm = next((m for m in ms if m.get('measured') is not None), None)
        meas = mm['measured'] if mm else None
        mkey = _ctx_key(mm.get('ctx')) if mm else None
        src = hsrc if meas is not None else None
        mctx = next((m['ctx'] for m in ms if m.get('measured') is None and m.get('ctx')), None) \
            or next((m['ctx'] for m in ms if m.get('ctx')), None)
        grp = _pick_group(runpts, mctx)
        if meas is None and grp and grp.get(f'{ph}_tps') is not None:
            meas, src = grp[f'{ph}_tps'], grp['path']
            groups = (runpts or {}).get('by_ctx') or {}
            mkey = next((k for k, g in groups.items() if g is grp), None)
        cap = (lph.get(ph) or {}).get('cap')
        cap = cap if isinstance(cap, int) else 5
        if ph == 'prefill':
            ctx = next((m['ctx'] for m in ms if m.get('measured') is not None and m.get('ctx')), None)
            toks = ctx if (ctx and src == hsrc) else (grp or {}).get('prefill_tokens') or ctx
            if meas and toks:
                der = dict(state='derived', name='ttft_ms', value=round(toks / meas * 1000, 1),
                           formula='ttft_ms = prefill_tokens / prefill_tps * 1000', prefill_tokens=toks, source=src)
            elif meas:
                der = dict(state='absent', name='ttft_ms', reason='no prefill_tokens in the run log (TTFT n/a)')
            else:
                der = dict(state='absent', name='ttft_ms', reason='no prefill measurement yet')
        else:
            if meas:
                der = dict(state='derived', name='tpot_ms', value=round(1000 / meas, 2),
                           formula='tpot_ms = 1000 / decode_tps', source=src)
            else:
                der = dict(state='absent', name='tpot_ms', reason='no decode measurement yet')
        out[ph] = dict(metrics=ms, rounds_done=done, cap=cap, measured_tok_s=meas, measured_source=src, derived=der,
                      measured_ctx=mkey if meas is not None else None)
    return out


def _curve(rows, metrics, ph, cap, td=None):
    """Per-round roofline % series of one phase, derived read-only from the `rounds` rows and `metrics`.

    x = phase round index (0 = before the phase's first round). Every row is walked in round order and the
    newest known value of each point (`last`, from run.before / run.after of any round of either phase) is kept.
    A phase round that measured a point draws it (`kind: round`, `targeted: true` when the round tuned it); a
    round with no recorded after and `optimize == 'run'` shows the current measurement (`provisional`,
    `pending: true`); a point the round did not measure is `carried` (newest known value, `from_n`,
    `from_when`, `pending` of the round; never a measurement). Every point has `between`: the other-phase
    after-values of that point since the line's previous point."""
    by_id = {m.get('id'): m for m in metrics or []}
    inph = lambda i: str(i).startswith('prefill') == (ph == 'prefill')  # noqa: E731
    order, pts, gaps = [], {}, []
    last, between = {}, {}
    last_t = {}   # point id -> trust reason of its newest known value (None: trusted)
    nph = 0
    psrc = {}     # id(point) -> where its run log comes from (wall marks, display only)

    def add(mid, pt, reason=None, src=None):
        # T3: every point carries `trusted` (the epic T2 rule on the side that measured it) and the reason
        if mid not in order:
            order.append(mid)
        pt['between'] = between.pop(mid, [])
        pt['trusted'] = reason is None
        pt['trust_reason'] = reason
        pts.setdefault(mid, []).append(pt)
        psrc[id(pt)] = src

    for r in rows or []:
        mid = r.get('metric')
        bm = dict(r.get('run_before') or {})
        am = dict(r.get('run_after') or {})
        tb = r.get('trust_before') or {}
        ta = r.get('trust_after') or {}
        if r.get('before_pct') is not None:
            bm.setdefault(mid, r.get('before_pct'))
        if r.get('after_pct') is not None:
            am.setdefault(mid, r.get('after_pct'))
        for k, v in bm.items():
            if v is not None:
                last[k] = (v, r.get('n'), 'before')
                last_t[k] = tb.get(k)
        if not inph(mid):  # other-phase round: only the newest values and the between lists
            for k, v in am.items():
                if v is None:
                    continue
                last[k] = (v, r.get('n'), 'after')
                last_t[k] = ta.get(k)
                if inph(k):
                    between.setdefault(k, []).append(dict(n=r.get('n'), pct=v, metric=mid))
            continue
        nph += 1
        i = nph
        if mid not in order:
            order.append(mid)
        for pid in [mid] + [k for k in bm if k != mid and inph(k)]:
            if pid in bm and bm[pid] is not None and not pts.get(pid):  # first sighting: the point's base
                add(pid, dict(x=i - 1, pct=bm[pid], kind='base', n=r.get('n'), gain_pct=None, kept=None, met=None,
                              targeted=None), tb.get(pid), ('base', r))
        pending = False
        if not am:
            opt = r.get('optimize')
            pending = opt == 'run'
            if r.get('now_pct') is None:
                gaps.append(dict(x=i, n=r.get('n'), metric=mid, pending=pending,
                                 why=f'no run (optimize {opt})' if opt != 'run' else 'run result pending'))
            if pending or r.get('now_pct') is not None:
                # newest integrated round with no recorded after: current measurement of every phase point
                ids = [mid] + [k for k in (set(bm) | set(by_id)) if k != mid and inph(k)]
                for pid in ids:
                    v = r.get('now_pct') if pid == mid else (by_id.get(pid) or {}).get('pct')
                    if v is not None:
                        add(pid, dict(x=i, pct=v, kind='round', n=r.get('n'), gain_pct=None,
                                      kept=True if pid == mid else None, met=False if pid == mid else None,
                                      provisional=True, targeted=pid == mid, pending=pending),
                            _side_trust(by_id.get(pid) or {}), ('prov',))
        else:
            g, met = r.get('gain_pct'), r.get('met') is True
            for pid, v in am.items():
                if not inph(pid) or v is None:
                    continue
                t = pid == mid
                add(pid, dict(x=i, pct=v, kind='round', n=r.get('n'), gain_pct=g if t else None,
                              kept=((g is not None and g > 0) or met) if t else None, met=met if t else None,
                              targeted=t), ta.get(pid), ('log', (r.get('run_after_log') or {}).get(pid)))
        for pid in order:  # a point this round did not measure shows its newest known value
            if pts.get(pid) and pid in last and not any(q['x'] == i for q in pts[pid]):
                v, fn, fw = last[pid]
                add(pid, dict(x=i, pct=v, kind='carried', carried=True, from_n=fn, from_when=fw, n=r.get('n'),
                              targeted=pid == mid, pending=pending, gain_pct=None, kept=None, met=None),
                    last_t.get(pid))
        for k, v in am.items():
            if v is not None:
                last[k] = (v, r.get('n'), 'after')
                last_t[k] = ta.get(k)
    n = nph
    lines = []
    wsrc = _WallSrc(td, metrics)
    for mid in order:
        points = sorted(pts.get(mid, []), key=lambda q: q['x'])
        for q in points:
            if not q.get('carried'):
                wsrc.attach(mid, q, psrc.get(id(q)))
        if points:
            lines.append(dict(metric=mid, target_pct=(by_id.get(mid) or {}).get('target_pct'), points=points))
    tg = {}
    for m in metrics or []:
        if m.get('phase') == ph and m.get('target_pct') is not None:
            tg.setdefault(round(m['target_pct'], 1), []).append(m.get('id'))
    reason = 'no rounds yet' if n == 0 else ('no measured round yet' if not lines else None)
    return dict(xmax=max(cap if isinstance(cap, int) else 0, n), rounds=n, reason=reason, lines=lines,
                targets=[dict(pct=p, metrics=tg[p]) for p in sorted(tg)], gaps=gaps)


_TRUST_SHORT = {'untrusted': 'profile untrusted', 'unconfirmed': 'not confirmed', 'changed': 'profile changed'}


def _trust_keys(reasons):
    """Value keys a trust reason names: ^(no )?bandwidth -> bandwidth, ^xmx -> xmx, any other -> both."""
    out = set()
    for r in reasons:
        s = str(r)
        if s.startswith('bandwidth') or s.startswith('no bandwidth'):
            out.add('bandwidth_gbps')
        elif s.startswith('xmx'):
            out.add('xmx_tflops')
        else:
            out.update(('bandwidth_gbps', 'xmx_tflops'))
    return out


def _trust_values(state, now, reasons):
    named_reasons = {'bandwidth_gbps': [], 'xmx_tflops': []}
    for r in reasons:
        for k in _trust_keys([r]):
            named_reasons[k].append(str(r))
    named = _trust_keys(reasons)
    vals = {}
    for k in ('bandwidth_gbps', 'xmx_tflops'):
        if state == 'confirmed':
            vals[k] = dict(value=None, level='ok', reason=None, short=None)
            continue
        bad = now == 'untrusted' and k in named
        lvl = 'bad' if bad else 'warn'
        mine = ', '.join(named_reasons[k])
        if state == 'changed':
            full = 'basis derived from an older profile (sha mismatch)'
            if now == 'untrusted':
                full += '; current profile untrusted: ' + (mine if bad else ', '.join(str(r) for r in reasons))
            elif now == 'unconfirmed':
                full += '; current profile not confirmed'
            short = 'profile changed' + (', ' + mine if bad else '')
        elif now == 'unconfirmed':
            full, short = 'profile trusted, not confirmed by the user', 'not confirmed'
        elif bad:
            full, short = 'profile untrusted: ' + mine, mine
        else:
            full = 'profile untrusted (' + ', '.join(str(r) for r in reasons) + '): not gate-backed'
            short = 'profile untrusted'
        vals[k] = dict(value=None, level=lvl, reason=full, short=short)
    return vals


def _profile_trust(parent, td, e, derived):
    """sec['trust']: state of the platform profile behind the bounds. Read-only; never writes a profile."""
    t = dict(state='none', now=None, profile=None, path=None, sha=None, reasons=[], confirmed_by=None,
             sha_match=None, values={}, summary='no platform profile id')
    dirs = [d for d in (Path(td) if td else None,
                        Path(parent) / e['task'] if parent and e and isinstance(e.get('task'), str) else None,
                        Path(parent) if parent else None) if d]
    sio = _stage_io(dirs[0]) if dirs else None
    if sio is None:
        return t
    pid = (derived or {}).get('platform') if isinstance(derived, dict) else None
    pid = pid if isinstance(pid, str) and pid else None
    root = None
    for d in dirs:
        try:
            ctx = sio.Ctx(d)
            if root is None:
                root = ctx.root
            if pid is None:
                pid = ctx.platform_id() or None
        except Exception:
            continue
    if not pid or root is None:
        return t
    path = Path(root) / '.laiath' / 'platforms' / f'{pid}.json'
    t.update(profile=pid, path=str(path))
    if not path.is_file():
        t.update(state='missing', summary=f'platform profile {pid} is missing ({path})')
        return t
    try:
        raw = path.read_bytes()
        prof = json.loads(raw.decode('utf-8'))
        if not isinstance(prof, dict):
            raise ValueError('not an object')
    except Exception:
        t.update(state='unreadable', summary=f'platform profile {pid} is unreadable ({path})')
        return t
    import hashlib
    sha = hashlib.sha256(raw).hexdigest()
    reasons = [str(r) for r in prof['reasons']] if isinstance(prof.get('reasons'), list) else []
    cb = prof.get('confirmed_by')
    now_s = 'untrusted' if prof.get('trusted') is not True else ('unconfirmed' if not cb else 'confirmed')
    dsha = derived.get('profile_sha') if isinstance(derived, dict) else None
    match = (dsha == sha) if isinstance(dsha, str) and dsha else None
    state = 'changed' if match is False else now_s
    vals = _trust_values(state, now_s, reasons)
    bw, xm = prof.get('bandwidth'), prof.get('xmx')
    vals['bandwidth_gbps']['value'] = _num(bw.get('median_gbps')) if isinstance(bw, dict) else None
    vals['xmx_tflops']['value'] = _num(xm.get('sustained_tflops')) if isinstance(xm, dict) else None
    t.update(now=now_s, sha=sha, reasons=reasons, confirmed_by=cb or None, sha_match=match, state=state,
             values=vals)
    t['summary'] = f'platform profile {pid}: {state}' + (f' (now {now_s})' if state == 'changed' else '')
    return t


_git_lines_cache = {}


def _git_lines(root, args, cache=True):
    """stdout lines of `git -C <root> <args>` (10 s timeout, cached per (root, args) unless cache=False); None when git fails or is missing."""
    if not root:
        return None
    key = (str(root), tuple(args))
    if not cache:
        _git_lines_cache.pop(key, None)
    if key not in _git_lines_cache:
        try:
            import subprocess
            r = subprocess.run(['git', '-C', str(root)] + list(args), capture_output=True, text=True, timeout=10)
            _git_lines_cache[key] = r.stdout.splitlines() if r.returncode == 0 else None
        except Exception:
            _git_lines_cache[key] = None
    return _git_lines_cache[key]


def _exec_id_view(w):
    """Copy of LAIATH .laiath/scripts/gpu_target.py exec_id."""
    w = (w or '').strip()
    if not w:
        return ''
    if w == 'local':
        return 'local'
    try:
        toks = shlex.split(w, posix=True)
    except ValueError:
        return w
    for i, t in enumerate(toks):
        if t == '--box' and i + 1 < len(toks):
            return toks[i + 1]
    return w


def _wrapper_pin_view(w):
    """Copy of LAIATH .laiath/scripts/gpu_target.py wrapper_pin."""
    try:
        toks = shlex.split((w or '').strip(), posix=True)
    except ValueError:
        return ''
    return ','.join(t for t in toks if t.partition('=')[0] in ('ZE_AFFINITY_MASK', 'ONEAPI_DEVICE_SELECTOR')
                    and t.partition('=')[2])


def _primary_box_view(td):
    """{'exec', 'selector'[, 'pin']} of `<td>/gpu-target.json` (schema laiath.gpu-target/v1), else None.
    'pin' (HG-006) is the wrapper's own card pin, present only when the wrapper sets one."""
    try:
        d = json.loads((Path(td) / 'gpu-target.json').read_text(encoding='utf-8'))
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(d, dict) or d.get('schema') != 'laiath.gpu-target/v1':
        return None
    env = d.get('env')
    ex = env.get('LAIATH_GPU_EXEC') if isinstance(env, dict) else None
    if not isinstance(ex, str) or not ex.strip():
        return None
    sel = env.get('LAIATH_GPU_SELECTOR')
    out = {'exec': _exec_id_view(ex), 'selector': sel.strip() if isinstance(sel, str) else ''}
    pin = _wrapper_pin_view(ex)
    if pin:
        out['pin'] = pin
    return out


def _run_unfit_view(r, primary=None):
    """Display replica of epic._run_unfit (.laiath/scripts/epic.py:2276): True when the record cannot be a measurement,
    including a record from a box that is not the task's primary box (gpu_target.record_matches rule)."""
    if r.get('outcome') != 'PASS' or r.get('machine') == 'local' or r.get('at_base'):
        return True
    rc = r.get('remote_commit')
    if rc and not r.get('sync_commit') and rc != r.get('commit'):
        return True
    b = r.get('box')
    if primary and isinstance(b, dict):
        if b.get('exec') != primary['exec']:
            return True
        got = (b.get('card') or {}).get('selector') or ''
        if primary['selector']:
            return got != primary['selector']
        pin = primary.get('pin') or ''
        if pin and got and got != pin:
            return True
    return False


def _run_records(td, bounds):
    """Eligible records of `<td>/validation-runs.jsonl` as {commit, sync, ts, log, points{id: pct}, case}, file order.

    Eligibility replicates epic._run_unfit and epic._run_perf_row (base within 0.1 % of the perf-targets bound).
    `bounds` = {metric id: (bound, higher_is_better)}."""
    out = []
    try:
        lines = (Path(td) / 'validation-runs.jsonl').read_text(encoding='utf-8', errors='replace').splitlines()
    except (OSError, TypeError):
        return out
    prim = _primary_box_view(td)
    for ln in lines:
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if not isinstance(r, dict) or _run_unfit_view(r, prim) or not isinstance(r.get('commit'), str):
            continue
        pts = {}
        for mid, (bound, up) in bounds.items():
            for x in r.get('perf') or []:
                if not isinstance(x, dict) or x.get('metric') != f'roofline.{mid}':
                    continue
                v, b = _f(x.get('value')), _f(x.get('base'))
                if v is None or b is None or abs(b - bound) > abs(bound) * 0.001:
                    continue
                if v:
                    pts[mid] = round((v / bound if up else bound / v) * 100, 1)
                break
        if pts:
            out.append(dict(commit=r['commit'], sync=r.get('sync_commit') or None, ts=str(r.get('timestamp') or ''),
                            log=re.split(r'[\\/]', str(r.get('artifact') or ''))[-1], points=pts, case=r.get('case')))
    return out


def _evidence_lines(ev):
    out = []
    if isinstance(ev, str):
        out += ev.splitlines()
    elif isinstance(ev, dict):
        if isinstance(ev.get('line'), str) or isinstance(ev.get('text'), str):
            out += _evidence_lines(ev.get('line') if isinstance(ev.get('line'), str) else ev.get('text'))
        else:
            for v in ev.values():
                out += _evidence_lines(v)
    elif isinstance(ev, (list, tuple)):
        for v in ev:
            out += _evidence_lines(v)
    return [x.strip() for x in out]


def _accept_of(rec):
    """accept data of one validation-runs record from its `evidence` lines, or None.

    Precedence: PERF_ACCEPT > `V<n> ROUND` > PERF_MTP; drafted/accepted/rate are filled from any of the three lines."""
    if not isinstance(rec, dict):
        return None
    lines = _evidence_lines(rec.get('evidence'))
    pa = next((_kv(x) for x in lines if x.startswith('PERF_ACCEPT ')), None)
    rd = next((_kv(x) for x in lines if re.match(r'V\d+ ROUND ', x)), None)
    mtp = next((_kv(x) for x in lines if x.startswith('PERF_MTP ') and x.split()[1:] != ['none']), None)
    if pa is not None and _fnum(pa.get('accept_len')) is not None:
        src, first = 'PERF_ACCEPT', pa
    elif rd is not None and _fnum(rd.get('accept_len')) is not None:
        src, first = 'ROUND', rd
    elif mtp is not None and (_fnum(mtp.get('drafted')) is not None or _fnum(mtp.get('accepted')) is not None
                              or _fnum(mtp.get('accept_rate')) is not None):
        src, first = 'PERF_MTP', mtp
    else:
        return None

    def pick(key):
        for d in (first, rd, mtp, pa):
            v = _fnum((d or {}).get(key))
            if v is not None:
                return v
        return None
    drafted, accepted = pick('drafted'), pick('accepted')
    rate = _fnum((mtp or {}).get('accept_rate'))
    if rate is None and drafted and accepted is not None:
        rate = accepted / drafted
    return dict(accept_len=_fnum(first.get('accept_len')) if src != 'PERF_MTP' else None,
                basis_accept_len=_fnum((pa or {}).get('basis_accept_len')), rate=rate,
                drafted=int(drafted) if drafted is not None else None,
                accepted=int(accepted) if accepted is not None else None,
                width=_fnum((pa or {}).get('width')), source=src)


def _accept_records(td):
    """Eligible records of `<td>/validation-runs.jsonl` that carry accept data, file order."""
    out = []
    try:
        lines = (Path(td) / 'validation-runs.jsonl').read_text(encoding='utf-8', errors='replace').splitlines()
    except (OSError, TypeError):
        return out
    prim = _primary_box_view(td)
    for ln in lines:
        try:
            r = json.loads(ln)
        except ValueError:
            continue
        if not isinstance(r, dict) or _run_unfit_view(r, prim):
            continue
        a = _accept_of(r)
        if a is None:
            continue
        mets = []
        for x in r.get('perf') or []:
            mt = x.get('metric') if isinstance(x, dict) else None
            if isinstance(mt, str) and mt.startswith('roofline.'):
                mets.append(mt[len('roofline.'):])
        out.append(dict(a, log=re.split(r'[\\/]', str(r.get('artifact') or ''))[-1], commit=r.get('commit'),
                        ts=str(r.get('timestamp') or ''), metrics=mets))
    return out


def _ts_key(s):
    """Sortable UTC epoch seconds of an ISO-ish timestamp, else None."""
    from datetime import datetime, timezone
    try:
        d = datetime.fromisoformat(str(s).strip().replace('Z', '+00:00'))
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.timestamp()


def _mid(m):
    return str(m).replace('roofline.', '', 1)


def _accept(sec, td, rounds_raw):
    """sec['accept'] and, for a speculative session only, accept on decode metrics, rounds and ledger rows."""
    b = sec.get('basis') if isinstance(sec.get('basis'), dict) else {}
    width = _num(b.get('spec_width'))
    if not (width is not None and width > 1):
        sec['accept'] = dict(present=False, speculative=False, reason='not speculative (spec_width <= 1)')
        return
    recs = _accept_records(td) if td is not None else []
    by_point = {}
    for m in sec['metrics']:
        if m['phase'] != 'decode':
            continue
        hit = [r for r in recs if m['id'] in r['metrics']]
        by_point[m['id']] = max(hit, key=lambda r: (_ts_key(r['ts']) or 0, r['ts'])) if hit else None
    sec['accept'] = dict(present=True, speculative=True, width=width, basis_accept_len=_num(b.get('accept_len')),
                         reason=None if recs else 'no accept line in validation-runs.jsonl', by_point=by_point)
    for m in sec['metrics']:
        if m['phase'] == 'decode':
            m['accept'] = by_point.get(m['id'])
            if m['accept'] is None:
                m['accept_reason'] = 'no accept line for this point'
    for i, row in enumerate(sec['rounds']):
        mid = _mid(row.get('metric'))
        if _phase(mid) != 'decode':
            continue
        raw = rounds_raw[i] if i < len(rounds_raw) else {}
        run = raw.get('run') if isinstance(raw.get('run'), dict) else {}
        ax = next((x for x in run.get('after') or [] if isinstance(x, dict) and _mid(x.get('id')) == mid), None)
        rl = ax.get('run_log') if isinstance(ax, dict) else None
        acc = dict(before=None, after=None, before_reason=None, after_reason=None)
        if not (isinstance(rl, str) and rl):
            acc['after_reason'] = 'no run_log in run.after'
        else:
            lg = re.split(r'[\\/]', rl)[-1]
            acc['after'] = next((r for r in recs if r['log'] == lg), None)
            if acc['after'] is None:
                acc['after_reason'] = 'no record with that run_log'
        at = _ts_key(row.get('at'))
        cand = [r for r in recs if mid in r['metrics'] and at is not None and (_ts_key(r['ts']) or 0) <= at]
        if cand:
            acc['before'] = max(cand, key=lambda r: _ts_key(r['ts']) or 0)
        else:
            acc['before_reason'] = 'no record of this point before the round opened'
        row['accept'] = acc
        led = next((x for x in sec.get('ledger') or [] if x.get('n') == row['n']), None)
        if led is not None:
            led['accept'] = acc


def _accept_post(sec, td):
    """After `_inprogress`: chain rows and the open round get accept (speculative session, decode ids only)."""
    ac = sec.get('accept') or {}
    ip = sec.get('inprogress')
    if not ac.get('speculative') or not isinstance(ip, dict):
        return
    recs = _accept_records(td) if td is not None else []
    chain = ip.get('chain')
    ids = [m['id'] for m in sec['metrics'] if m['phase'] == 'decode']
    for row in (chain or {}).get('rows', []):
        got = {}
        for mid in ids:
            hit = [r for r in recs if r['log'] in (row.get('run_logs') or []) and mid in r['metrics']
                   and r['accept_len'] is not None]
            if hit:
                got[mid] = max(hit, key=lambda r: _ts_key(r['ts']) or 0)['accept_len']
        row['accept'] = got
    o = ip.get('open_round')
    if isinstance(o, dict) and _phase(_mid(o.get('metric'))) == 'decode':
        o['accept'] = ac['by_point'].get(_mid(o.get('metric')))
        if o['accept'] is None:
            o['accept_reason'] = 'no accept line for this point'


def _round_commit(raw):
    run = raw.get('run') if isinstance(raw.get('run'), dict) else {}
    return run['commit'] if isinstance(run.get('commit'), str) and run.get('commit') else None


def _baseline(rounds_raw, lo_i, ids):
    """{id: {pct, label}} from the newest round with a commit: its after, else its before, else the newest earlier after."""
    out = {}
    for mid in ids:
        cands = []
        for i in range(lo_i, -1, -1):
            run = rounds_raw[i].get('run') if isinstance(rounds_raw[i].get('run'), dict) else {}
            for key in (('after', 'before') if i == lo_i else ('after',)):
                x = next((y for y in run.get(key) or [] if isinstance(y, dict) and y.get('id') == mid
                          and _num(y.get('pct')) is not None), None)
                if x:
                    cands.append(dict(pct=_num(x['pct']), label=f'R{i + 1} {key}'))
                    break
            if cands:
                break
        out[mid] = cands[0] if cands else dict(pct=None, label=None)
    return out


def _chain(root, td, rounds_raw, metrics, bounds):
    """(chain, reason): where the "now" numbers come from (C-CHAIN); (None, reason) when git or a round commit is missing."""
    ids = [m['id'] for m in metrics]
    lo_i = next((i for i in range(len(rounds_raw) - 1, -1, -1) if _round_commit(rounds_raw[i])), None)
    if lo_i is None:
        return None, 'no round commit recorded'
    lo = _round_commit(rounds_raw[lo_i])
    hl = _git_lines(root, ['rev-parse', 'HEAD'], cache=False)
    head = hl[0].strip() if hl else None
    if not head:
        return None, 'git unavailable or commit range unreadable'
    rev = _git_lines(root, ['rev-list', '--reverse', f'{lo}..{head}'])
    log = _git_lines(root, ['log', '--reverse', '--format=%H%x09%s', f'{lo}..{head}', '--', 'laiath/'])
    if rev is None or log is None:
        return None, 'git unavailable or commit range unreadable'
    order = [lo] + [x.strip() for x in rev if x.strip()]
    pos = {sha: i for i, sha in enumerate(order)}
    unat = []
    for ln in log:
        sha, _, subj = ln.partition('\t')
        if sha.strip() in pos:
            unat.append(dict(sha=sha.strip(), subject=subj.strip(), index=pos[sha.strip()]))
    by_idx = {}
    for r in sorted(_run_records(td, bounds), key=lambda x: x['ts']):
        if r['commit'] in pos:
            by_idx.setdefault(pos[r['commit']], []).append(r)
    base = _baseline(rounds_raw, lo_i, ids)
    cur = {mid: base[mid]['pct'] for mid in ids}
    src = {mid: base[mid]['label'] for mid in ids}
    lrun = rounds_raw[lo_i].get('run') if isinstance(rounds_raw[lo_i].get('run'), dict) else {}
    after_logs = {re.split(r'[\\/]', x['run_log'])[-1] for x in lrun.get('after') or []
                  if isinstance(x, dict) and isinstance(x.get('run_log'), str) and x['run_log']}
    rows, prev_idx, prev_meas = [], 0, {mid: True for mid in ids}
    for idx in sorted(by_idx):
        recs = by_idx[idx]
        pts, meas = {}, {}
        for mid in ids:
            hit = [r for r in recs if mid in r['points']]
            meas[mid] = bool(hit)
            if not hit:
                continue
            to = hit[-1]['points'][mid]
            pts[mid] = dict(**{'from': cur[mid]}, to=to,
                            delta_pp=round(to - cur[mid], 1) if cur[mid] is not None else None,
                            since=None if prev_meas[mid] else src[mid])
        label = f'R{lo_i + 1}' if idx == 0 else f'@{order[idx][:9]}'
        for mid, p in pts.items():
            cur[mid], src[mid] = p['to'], label
        logs = [r['log'] for r in recs]
        same = f'R{lo_i + 1} after' if idx > 0 and logs and all(x in after_logs for x in logs) else None
        rows.append(dict(index=idx, commit=order[idx], label=label, sync=next((r['sync'] for r in reversed(recs) if r['sync']), None),
                         run_logs=logs, **({'same_as': same} if same else {}),
                         commits=[dict(sha=c['sha'], subject=c['subject']) for c in unat if prev_idx < c['index'] <= idx and idx > 0],
                         points=pts))
        prev_idx, prev_meas = idx, meas
    last_idx = rows[-1]['index'] if rows else 0
    now = {m['id']: m.get('pct') for m in metrics}
    rem, why = {}, {}
    for m in metrics:
        mid = m['id']
        rem[mid] = round(now[mid] - cur[mid], 1) if now[mid] is not None and cur[mid] is not None else None
        if rem[mid] is not None and abs(rem[mid]) >= 0.05:
            why[mid] = (f"now comes from {m.get('case') or 'a case'} record outside the chain "
                        f"(not an eligible PASS record in {lo[:9]}..HEAD)")
    untested = [dict(sha=c['sha'], subject=c['subject']) for c in unat if c['index'] > last_idx]
    all_zero = (all(p['delta_pp'] in (0.0, None) for r in rows for p in r['points'].values())
                and all(v is None or abs(v) < 0.05 for v in rem.values()))
    labels = {base[mid]['label'] for mid in ids}
    summary = ['now = ' + (next(iter(labels)) if len(labels) == 1 and None not in labels else 'baseline (mixed)')]
    moved = [f"{r['label']} {mid} {p['delta_pp']:+.1f} pp" for r in rows for mid, p in r['points'].items()
             if p['delta_pp'] not in (0.0, None)]
    summary += moved[:4]
    if len(moved) > 4:
        summary.append(f'+{len(moved) - 4} more')
    if untested:
        summary.append(f"{len(untested)} later laiath/ commit(s) not measured yet ({', '.join(c['sha'][:9] for c in untested)})")
    summary += [f'{mid} {v:+.1f} pp unexplained' for mid, v in rem.items() if v is not None and abs(v) >= 0.05]
    return dict(lo=lo, baseline=base, rows=rows, untested=untested,
                now=now, remainder=rem, remainder_reason=why, all_zero=all_zero, summary=summary), None


def _exp_running(td):
    """Experiments of `<td>/debug-graph*.json` with status running or pending (replica of runner_work._exp_status)."""
    out = []
    if not td:
        return out
    for p in sorted(Path(td).glob('debug-graph*.json')):
        try:
            exps = json.loads(p.read_text(encoding='utf-8')).get('experiments') or []
        except Exception:
            continue
        for e in exps:
            if isinstance(e, dict) and e.get('id') is not None and e.get('status') in ('running', 'pending'):
                out.append(dict(kind='experiment', label=str(e.get('title') or e['id']), status=e['status'],
                                source=f'{p.name}#{e["id"]}'))
    return out


def _open_raw(raw):
    run = raw.get('run') if isinstance(raw.get('run'), dict) else {}
    return raw.get('optimize') == 'run' and (not run.get('after') or run.get('state') == 'pending')


def _ideas(td, loop, rounds_raw, workflow=None):
    """Untried hotspot candidates (C-IDEAS): the first 3 candidate rows of the last ranked table, when the file is
    newer than the newest closed round on this point. The point is the open round's, else loop.current."""
    cur = loop.get('current') if isinstance(loop, dict) else None
    if rounds_raw and _open_raw(rounds_raw[-1]):
        m = rounds_raw[-1].get('metric')
        if isinstance(m, str) and m:
            cur = m
    if not td or not cur:
        return []
    names = (str(cur), str(cur).replace('roofline.', '', 1))
    last_at = None
    for raw in reversed(rounds_raw or []):
        if _open_raw(raw) or raw.get('metric') not in names:
            continue
        run = raw.get('run') if isinstance(raw.get('run'), dict) else {}
        last_at = _epoch(run.get('result_at')) or _epoch(raw.get('at'))
        break
    for cand in names:
        name = f'perf-hotspots-{cand}.md'
        try:
            mt = (Path(td) / name).stat().st_mtime
        except OSError:
            continue
        if last_at is not None and mt <= last_at:
            return []
        rows = _hotspots(name, [td], section='last')
        if not rows:
            return []
        hdr = [h.lower() for h in rows[0]]
        sh = next((i for i, h in enumerate(hdr) if 'share' in h), None)
        if sh is None:
            sh = next((i for i, h in enumerate(hdr) if h.startswith('% of')), None)
        rc = next((i for i, h in enumerate(hdr) if h.startswith('recoverable')), None)
        from datetime import datetime, timezone
        at = datetime.fromtimestamp(mt, timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
        pairs = [(r, c) for r, c in zip(rows[1:], _candidates(rows)) if c['kind'] == 'candidate']
        skip = None
        if isinstance(workflow, dict) and workflow.get('for_round'):
            cells = {}
            for i, (r, _) in enumerate(pairs):
                cells.setdefault(r[1] if len(r) > 1 else '', i)
            skip = _share_lookup(cells, workflow.get('kernel'), workflow.get('combination') or [])
        out = []
        for i, (r, c) in enumerate(pairs):
            if skip is not None and i == skip:
                continue
            full = r[1] if len(r) > 1 else ''
            m = re.search(r'`([^`]+)`', full)
            short = m.group(1) if m else re.sub(r'\s*\([^)]*\)\s*$', '', full).strip()
            rec = None
            if rc is not None and rc < len(r) and r[rc].strip():
                rec = re.split(r' \(|;|,', r[rc].strip(), maxsplit=1)[0].strip()[:24] or None
            out.append(dict(metric=str(cur), rank=c['rank'], name=full[:90], short=short, full=full, recoverable=rec,
                            share=r[sh] if sh is not None and sh < len(r) else None, table=name, table_at=at, status='open'))
            if len(out) == 3:
                break
        return out
    return []


def _inprogress(td, root, rounds_raw, rows, metrics, loop, steps, workflow, reuse=None):
    """sec['inprogress'] (C-OPEN, C-CHAIN, C-IDEAS, C-INFLIGHT): the open round, where "now" comes from, untried ideas."""
    bounds = {}
    tg = _load_yaml(Path(td) / 'perf-targets.yaml') if td else None
    for m in [m for m in (tg.get('metrics') if isinstance(tg, dict) else None) or [] if isinstance(m, dict)]:
        b = _f(m.get('bound'))
        if isinstance(m.get('id'), str) and b:
            bounds[m['id']] = (b, m.get('higher_is_better', True))
    chain, why = _chain(root, td, rounds_raw, metrics, bounds)
    open_round = None
    if rounds_raw and _open_raw(rounds_raw[-1]):
        raw, row = rounds_raw[-1], rows[-1]
        did = raw.get('decision') if isinstance(raw.get('decision'), str) and raw.get('decision') else None
        rec, _ = _decision(root, did)
        rsn = raw.get('reason')
        idea = (rsn if isinstance(rsn, str) and rsn else None) or (rec.get('subject') if isinstance(rec, dict) else None)
        act = next(((i, s['label']) for i, s in enumerate(steps or []) if s.get('state') == 'active'), None)
        if act is None and len(steps or []) > 4:  # an open round awaits its re-measure (step 5)
            act = (4, steps[4]['label'])
        commit = _round_commit(raw)
        latest = None
        if commit is not None and chain and commit == chain.get('lo'):
            latest = next((r for r in chain.get('rows', []) if r['index'] == 0), None)
        ids = [m['id'] for m in metrics]
        miss = [i for i in ids if not latest or i not in latest['points']]
        if commit is None:
            reason = f"no round commit yet (state {raw.get('run', {}).get('state') if isinstance(raw.get('run'), dict) else None})"
        elif chain is None:
            reason = f'chain unavailable: {why}'
        else:
            reason = f"{', '.join(miss)} unmeasured (no PASS record at {commit[:9]})"
        refs = []
        clean = idea
        if isinstance(idea, str):
            for g in re.finditer(r'\s*\((?:d-[A-Za-z0-9._-]+[,; ]*)+\)', idea):
                refs += re.findall(r'd-[A-Za-z0-9._-]+', g.group(0))
            clean = re.sub(r'\s*\((?:d-[A-Za-z0-9._-]+[,; ]*)+\)', '', idea)
            lead = re.match(r'\s*round\s+(\d+)\s+(\S+?):\s*', clean, re.I)
            mname = str(row['metric'] or '')
            if lead and int(lead.group(1)) == row['n'] and lead.group(2).lower() in (mname.lower(),
                                                                                    mname.replace('roofline.', '', 1).lower()):
                clean = clean[lead.end():]
            clean = clean.strip()
        if did:
            refs.append(did)
        refs = list(dict.fromkeys(refs))
        mnames = (str(row['metric']), str(row['metric']).replace('roofline.', '', 1))
        ment = next((m for m in metrics if m['id'] in mnames), None) or {}
        sid = steps[act[0]].get('id') if act and act[0] < len(steps or []) else None
        tail = ['round result recorded with its commit', 'perf cases PASS at that commit (step 5)']
        if sid == 'optimize':
            counts = ['tuning run returns', 'kernel review + R2R x2 pass'] + tail
        elif sid == 'verify':
            counts = [f"{', '.join(miss)} measured at {commit[:9]} (PASS records)"] if commit else tail
        else:
            counts = []
        tuning = None
        w = workflow if isinstance(workflow, dict) else {}
        if raw.get('optimize') == 'run' and (w.get('run_id') or w.get('reason')):
            if w.get('for_round') is True:
                if not w.get('present'):
                    rs = w.get('reason') or ''
                    state = 'results not copied back yet' if 'not copied back' in rs else rs
                elif w.get('current') is None:
                    state = 'results not copied back yet' if w.get('remote_host') else 'no trace yet'
                elif w.get('report') or w.get('integration') in _INTEG:
                    notes = w.get('notes') or {}
                    done = [k for k, v in (w.get('stages') or {}).items() if v == 'done']
                    state = 'finished: ' + str(notes.get('summary') or w.get('integration') or (done[-1] if done else ''))
                else:
                    state = f"stage {w['current']} {(w.get('stages') or {}).get(w['current'])} · try {w.get('tries')}/{w.get('budget_max')}"
                tuning = dict(run_id=w.get('run_id'), kernel=w.get('kernel'), host=w.get('remote_host'),
                              launched_at=w.get('launched_at'), for_round=True, state=state, mirror_at=w.get('mirror_at'),
                              mirror_error=w.get('mirror_error'))
                if w.get('present') and 'best_speedup' in w:
                    atts = w.get('attempts') or []
                    tuning.update({k: w.get(k) for k in (
                        'agent', 'best_speedup', 'target_speedup', 'target_met', 'mode', 'budget_used', 'budget_max',
                        'baseline_ms', 'finished', 'finished_at', 'integration', 'report', 'loop_back',
                        'best_node', 'best_path', 'kernel_roofline', 'kernel_view', 'agents', 'best_curve', 'trust',
                        'contract_card', 'output_card', 'base_step', 'case_base', 'case_base_reason')})
                    tuning.update(attempts=atts)
            elif not ((cur_ := (reuse or {}).get('current') or {}).get('round_n') == row['n']
                      and cur_.get('ko') is False):
                # a G0-G3 (no-KO) round has no KO run to show: tuning stays None (plan-lite sketch A)
                tuning = dict(run_id=None, kernel=None, host=None, launched_at=None, for_round=False,
                              state=w.get('reason') or 'no tuning run launched')
        open_round = dict(n=row['n'], metric=row['metric'], idea=clean, idea_raw=idea, idea_refs=refs, decision=did,
                          commit=commit, step=f'{act[0] + 1} {act[1]}' if act else None,
                          step_n=act[0] + 1 if act else None, step_label=act[1] if act else None,
                          before_pct=ment.get('pct'), target_pct=ment.get('target_pct'),
                          gap_pp=ment.get('gap_to_target_pct'), counts_when=counts, tuning=tuning, latest=latest,
                          reuse=(reuse or {}).get('current')
                          if ((reuse or {}).get('current') or {}).get('round_n') == row['n'] else None,
                          verified=bool(ids) and not miss and latest is not None,
                          verified_reason=None if (not miss and latest is not None) else reason)
    idle = None
    if open_round is None:
        lp = loop if isinstance(loop, dict) else {}
        if lp.get('state') == 'open' and lp.get('current'):
            a = next(((i, s['label']) for i, s in enumerate(steps or []) if s.get('state') == 'active'), None)
            if a is None and steps:
                a = (0, steps[0]['label'])
            idle = f"No round open · next point {lp['current']} ({_phase(lp['current'])})" + \
                   (f' · step {a[0] + 1} {a[1]}' if a else '')
        else:
            idle = f"Loop {lp.get('state')}: {lp.get('reason')}"
    flight = []
    if open_round:
        flight.append(dict(kind='round', label=f"R{open_round['n']} {open_round['metric']} step {open_round['step']}",
                           status='open', source=open_round['decision']))
    w = workflow if isinstance(workflow, dict) else {}
    if w.get('present') and w.get('current') is not None:
        flight.append(dict(kind='workflow', label=f"tuning run {w.get('run_id')} stage {w['current']}",
                           status=(w.get('stages') or {}).get(w['current']), source=w.get('run_dir')))
    flight += _exp_running(td)
    return dict(open_round=open_round, in_flight=flight, ideas=_ideas(td, loop, rounds_raw, w), chain=chain,
                chain_reason=why, idle=idle)


def _progress(rounds_raw, rows, metrics, loop, steps):
    """sec['progress'] (C-PROGRESS): per-round step cells, caps, next point, per-point progress to target."""
    st = {s['id']: s['state'] for s in steps or []}
    out_rounds = []
    for i, (raw, row) in enumerate(zip(rounds_raw, rows)):
        run = raw.get('run') if isinstance(raw.get('run'), dict) else {}
        opt = raw.get('optimize')
        aft = [x for x in run.get('after') or [] if isinstance(x, dict)]
        if opt == 'run':
            ver = ('done' if any(_num(x.get('pct')) is not None for x in aft) else 'unmeasured') if aft else 'active'
        else:
            ver = 'skipped'
        # a round before the last is closed: an unprofiled one (optimize next/declined/waived) was skipped, not active
        cells = dict(profile='done' if raw.get('profiled') else 'skipped',
                     optimize='done' if opt == 'run' else 'skipped', verify=ver,
                     exit='done' if raw.get('met') is True else 'no')
        if i == len(rounds_raw) - 1:
            cells = dict(profile=st.get('profile'), optimize=st.get('optimize'), verify=st.get('verify'), exit=st.get('exit'))
        out_rounds.append(dict(n=row['n'], metric=row['metric'], phase=_phase(row['metric']), cells=cells, gain_pp=row['gain_pct'],
                               reuse=row.get('reuse')))
    lp = loop if isinstance(loop, dict) else {}
    nxt = None
    if lp.get('state') == 'open' and lp.get('current') and not (rounds_raw and _open_raw(rounds_raw[-1])):
        nxt = dict(metric=lp['current'], phase=_phase(lp['current']))
    pts = []
    for m in metrics:
        closed = next((r['run_after'][m['id']] for r in reversed(rows) if r['run_after'].get(m['id']) is not None), None)
        pts.append(dict(id=m['id'], pct=m.get('pct'), target_pct=m.get('target_pct'), gap_pp=m.get('gap_to_target_pct'),
                        first_pct=m.get('first_pct'), last_closed_pct=closed))
    return dict(shared=dict(basis=st.get('basis'), baseline=st.get('baseline')), rounds=out_rounds, next=nxt,
                caps=dict(phases=lp.get('phases') or {}, plateau=lp.get('plateau') or {}, min_gain_pp=round(_MIN_GAIN * 100, 1)),
                points=pts)


def build(parent, task_dir, now=None, machine=None):
    """Section for the perf child bound as `task_dir` (or the epic's live perf entry). None-safe: returns empty()."""
    sec = empty()
    td = Path(task_dir) if task_dir else None
    task = td.name if td else None
    e = _find_perf_entry(parent, task, epic=td is None or td == Path(parent),
                         stage=_child_stage(td) if td is not None and td != Path(parent) else None) if parent else None
    child = Path(parent).parent / e['task'] if e and isinstance(e.get('task'), str) else None  # children are siblings
    if td is not None and child is not None and td == Path(parent) and child.is_dir():
        td = child  # the epic itself is bound: its perf section reads the perf child's dir (runs, verdict, KO args)
    derived = None
    for d in ([td] if td else []) + ([child] if child else []):
        derived = _read(d / 'platform-derived.json') if derived is None else derived
    logs = _run_logs(td)
    runpts = _runlog_points(logs, td)
    if e is None and derived is None and not runpts:
        try:
            import perf_live
            if td and perf_live.freq_live(td, now)['state'] != 'absent':
                sec.update(present=True, task=task, source='runs')
                sec['live'] = perf_live.build_live(td, sec, machine, now)
        except Exception:
            pass
        sec['trust'] = _profile_trust(parent, td, e, derived)
        return sec
    sec.update(present=True, task=(e or {}).get('task') or task,
               source='handoff.json' if e else ('platform-derived.json' if derived else 'runs'))
    p = (e or {}).get('perf') or {}
    pts = {pt.get('ctx'): pt for pt in (derived or {}).get('points') or [] if isinstance(pt, dict)}
    if derived:
        sec['basis'] = {k: derived.get(k) for k in _BASIS_KEYS}
        sec['basis']['profile_state'] = 'derived'
    elif sec['present']:
        sec['basis'] = dict(profile_state='absent', reason='no platform-derived.json (no confirmed platform profile)')
    basis_ok = bool(derived)
    clock_run = _runlog_clock(logs)
    rounds_raw = [r for r in ((p.get('followup') or {}).get('rounds') or []) if isinstance(r, dict)]
    vm, vwhy, vread, vnote = _verdict_metrics(td)
    hm = [m for m in p.get('metrics') or [] if isinstance(m, dict) and isinstance(m.get('id'), str)]
    metrics = []
    for m in (p.get('metrics') or vm or _last_metrics(td)):
        if not isinstance(m, dict) or not isinstance(m.get('id'), str):
            continue
        bound, mn = _num(m.get('bound')), _num(m.get('min'))
        pt = pts.get(m.get('ctx')) or {}
        is_pre = m['id'].startswith('prefill')
        bkey = m.get('basis_key') if isinstance(m.get('basis_key'), str) and not is_pre else None
        if bkey:  # the metric names its own basis key; never fall back to the AR bound
            bound = _num(pt.get(bkey))
        elif bound is None and pt:
            bound = _num(pt.get('prefill_bound_tok_s' if is_pre else 'decode_bound_tok_s'))
        b = sec['basis'] if basis_ok else {}
        if is_pre:
            ref = b.get('prefill_ref_mhz')
            penalty = dict(chunk=b.get('prefill_chunk'), chunk_eta=b.get('chunk_eta'), ref_mhz=ref)
            clock = dict(clock_run, ref_mhz=clock_run['ref_mhz'] if clock_run['ref_mhz'] is not None else ref) \
                if clock_run else dict(_NO_CLOCK, ref_mhz=ref)
            rule = _target_rule('prefill', b, ref, b.get('chunk_eta')) if basis_ok else None
        else:
            penalty = {k: pt.get(k) for k in ('tpot_pen_ms', 'eta_ma', 'eta_dense', 'decay', 'T',
                                              'penalty_source', 'eta_total')}
            penalty['tpot_raw_ms'] = pt.get('tpot_raw_ms', pt.get('tpot_ideal_ms'))  # legacy key
            clock = None
            rule = _target_rule('decode', b, None, None, bkey, pt) if basis_ok else None
        # raw roofline = no-penalty roofline (bytes / BW [+ comm]); legacy key *_bound_ideal_tok_s. Internal view only.
        ph = 'prefill' if is_pre else 'decode'
        if bkey:
            stem = bkey[:-len('_bound_tok_s')] if bkey.endswith('_bound_tok_s') else bkey
            bound_raw = _num(pt.get(f'{stem}_bound_raw_tok_s', pt.get(f'{stem}_bound_ideal_tok_s')))
        else:
            bound_raw = _num(pt.get(f'{ph}_bound_raw_tok_s', pt.get(f'{ph}_bound_ideal_tok_s')))
        meas = _num(m.get('measured'))
        pct = _num(m.get('pct')) if m.get('pct') is not None else _pct(meas, bound)
        tgt = _pct(mn, bound)
        first = None
        for r in rounds_raw:
            run = r.get('run') if isinstance(r.get('run'), dict) else {}
            b = next((x for x in run.get('before') or [] if isinstance(x, dict) and x.get('id') == m['id']), None)
            if b:
                first = _num(b.get('pct')) if b.get('pct') is not None else _pct(b.get('measured'), bound)
                break
        metrics.append(dict(id=m['id'], phase='prefill' if m['id'].startswith('prefill') else 'decode', ctx=m.get('ctx'),
                            unit=m.get('unit'), bound=bound, bound_raw=bound_raw, raw_pct=_pct(meas, bound_raw), penalty=penalty,
                            target_rule=rule, clock=clock, min=mn, target_pct=tgt, measured=meas, pct=pct,
                            gap_to_roofline_pct=round(100 - pct, 1) if pct is not None else None,
                            gap_to_target_pct=round(max(0.0, tgt - pct), 1) if pct is not None and tgt is not None else None,
                            first_pct=first, met=m.get('met') if isinstance(m.get('met'), bool) else None,
                            priority=m.get('priority'), stale=bool(m.get('stale')), case=m.get('case'),
                            kv_bytes=_num(pt.get('kv_bytes')), wall=_wall_brief((_pick_group(runpts, m.get('ctx')) or {}).get('wall')),
                            bound_basis='xmx_tflops' if is_pre else 'bandwidth_gbps'))
    sec['metrics'] = metrics
    sec['rounds'] = _rows(rounds_raw, metrics)
    last = rounds_raw[-1] if rounds_raw else None
    roots = [x for x in (td, td.parent if td else None, Path(parent) if parent else None,
                         (td.parents[2] if td and len(td.parents) > 2 else None)) if x]
    fu = p.get('followup') if isinstance(p.get('followup'), dict) else {}
    exited = bool(e) and e.get('status') in _DONE
    if vm is not None:
        lm, lmet, lsrc, lwhy = vm, all(x['met'] for x in vm), 'perf-targets+validation-status', vnote
    elif hm and not vread:
        lm = [dict(x, pct=_num(x.get('pct')) if x.get('pct') is not None else _pct(x.get('measured'), x.get('bound')),
                   met=x.get('met') if isinstance(x.get('met'), bool) else None) for x in hm]
        lmet, lsrc, lwhy = p.get('met') if isinstance(p.get('met'), bool) else None, 'handoff', None
    else:
        lm, lmet, lsrc, lwhy = None, None, None, vwhy
    sec['loop'] = _loop(rounds_raw, fu, lm, lmet, lsrc, lwhy, exited)
    hpath = last.get('table') if last and isinstance(last.get('table'), str) else None
    hrows = _hotspots(hpath, roots, section='last') if hpath else []
    if not hrows and td:  # no round table yet: the current point's profiling file in the task dir
        try:
            hmid = sec['loop'].get('current') or (last.get('metric') if last else None) \
                or (metrics[0]['id'] if metrics else None)
            for cand in ((str(hmid), str(hmid).replace('roofline.', '', 1)) if hmid else ()):
                rr = _hotspots(f'perf-hotspots-{cand}.md', [td], section='last')
                if rr:
                    hpath, hrows = f'perf-hotspots-{cand}.md', rr
                    break
        except Exception:
            pass
    if hrows or last:
        sec['hotspots'] = dict(path=hpath, rows=hrows, candidates=_candidates(hrows))
    sec['phases'] = _phases(metrics, rounds_raw, sec['basis'] if basis_ok else None, runpts, 'handoff.json',
                            sec['loop'])
    for ph, P in sec['phases'].items():
        P['curve'] = _curve(sec['rounds'], metrics, ph, P.get('cap'), td)
    loop = sec['loop']['state']
    met = p.get('met') if isinstance(p.get('met'), bool) else (lmet if vm is not None else None)
    sec['verdict'] = 'met' if met is True else ('shortfall' if met is False else 'pending')
    sec['steps'] = _steps(sec['basis'] if basis_ok else None, metrics, sec['rounds'], loop, exited)
    sec['trust'] = _profile_trust(parent, td, e, derived)
    if td is None or len(td.parents) < 3:
        why = 'no perf task dir'
        sec['workflow'] = dict(present=False, reason=why)
        sec['kernels'] = dict(present=False, reason=why, runs=[])
    else:
        try:
            tables = [_hotspots(r.get('table'), roots, section='last' if k == 0 else 'first')
                      for k, r in enumerate(reversed(rounds_raw))]
            sec['workflow'], sec['kernels'] = _ko_runs(td, sec['rounds'], tables)
        except Exception as ex:
            why = f'tuning run unreadable ({type(ex).__name__})'
            sec['workflow'] = dict(present=False, reason=why)
            sec['kernels'] = dict(present=False, reason=why, runs=[])
            sec['warnings'].append(f'tuning run: {type(ex).__name__}: {ex}')
    try:
        sec['ledger'] = _ledger(rounds_raw, sec['rounds'], sec['kernels'], metrics, sec['loop'],
                                td.parents[2] if td is not None and len(td.parents) > 2 else None)
    except Exception as ex:
        sec['warnings'].append(f'ledger: {type(ex).__name__}: {ex}')
    try:
        sec['reuse'] = _reuse(td, td.parents[2] if td is not None and len(td.parents) > 2 else None, rounds_raw,
                              sec['rounds'], sec.get('workflow') or {})
        agg = {}
        for n in sorted({o['round_n'] for o in sec['reuse']['ops'] if o['round_n'] is not None}):
            a = _round_reuse(sec['reuse']['ops'], n)
            if a:
                agg[n] = a
        for d in sec['reuse']['decisions']:          # a record for a round with no ledger row (the open round)
            agg.setdefault(d['round_n'], dict(d))
        for row in sec['rounds']:
            a = agg.get(row.get('n'))
            if a is not None and 'reuse' not in row:
                row['reuse'] = dict(a)
            elif a is None and 'reuse' not in row:
                row['reuse_reason'] = 'no ledger row'
        for row in sec['ledger']:
            a = agg.get(row.get('n'))
            if a is not None and 'reuse' not in row:
                row['reuse'] = {k: a.get(k) for k in ('level', 'ko', 'budget', 'op', 'reason', 'decision_id')}
    except Exception as ex:
        sec['warnings'].append(f'reuse: {type(ex).__name__}: {ex}')
    try:
        _accept(sec, td, rounds_raw)
    except Exception as ex:
        sec['warnings'].append(f'accept: {type(ex).__name__}: {ex}')
    try:
        sec['inprogress'] = _inprogress(td, td.parents[2] if td is not None and len(td.parents) > 2 else None, rounds_raw,
                                        sec['rounds'], metrics, sec['loop'], sec['steps'], sec['workflow'],
                                        reuse=sec.get('reuse'))
        sec['progress'] = _progress(rounds_raw, sec['rounds'], metrics, sec['loop'], sec['steps'])
    except Exception as ex:
        sec['warnings'].append(f'inprogress: {type(ex).__name__}: {ex}')
    try:
        _accept_post(sec, td)
    except Exception as ex:
        sec['warnings'].append(f'accept: {type(ex).__name__}: {ex}')
    try:
        import perf_live
        sec['live'] = perf_live.build_live(td, sec, machine, now)
    except Exception:
        pass
    return sec
