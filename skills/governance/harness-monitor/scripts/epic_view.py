# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Epic view for the harness monitor: stage x session rows from the parent's handoff.json.

Pure and read-only (stdlib only; never imports epic.py, a monitor sparse checkout
carries this directory only). Contract: plan.md C-EPIC. Session attribution (window, cost roll-up)
is filled in by a later package; here `sessions_fn` is accepted but not called.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

_SCALARS = (str, int, float, bool, type(None))


def empty():
    return dict(present=False, source=None, merged=None, parent=None, schema=None, bound_task=None, focus=None,
                rows=[], stages=[],
                total=dict(cost_usd=None, cost_usd_incl_aux=None, cost_missing=0, duration_s=0.0, sessions=0),
                unbound=dict(sessions=0, cost_usd=None, cost_missing=0), cost_note=None, warnings=[])


def _read(p):
    """(parsed json, error text or None); a missing file is (None, None)."""
    try:
        p = Path(p)
        if not p.is_file():
            return None, None
        with open(p, 'r', encoding='utf-8') as f:
            return json.load(f), None
    except Exception as e:
        return None, f'{type(e).__name__}: {e}'


def _plain_name(s):
    return isinstance(s, str) and bool(s) and s not in ('.', '..') and '/' not in s and '\\' not in s


def find_epic(task_dir):
    """Parent dir of the epic the bound task belongs to (parent itself, or a child's parent), else None."""
    if task_dir is None:
        return None
    td = Path(task_dir)
    data, _ = _read(td / 'task.json')
    if not isinstance(data, dict):
        return None
    if isinstance(data.get('children'), list) and data['children'] and (td / 'handoff.json').is_file():
        return td
    par = data.get('parent')
    if _plain_name(par) and (td.parent / par / 'handoff.json').is_file():
        return td.parent / par
    return None


def _scalars(d):
    return {k: v for k, v in d.items() if isinstance(k, str) and isinstance(v, _SCALARS)}


def _perf_block(e, session, status, warns, label):
    if 'perf' in e and not isinstance(e['perf'], dict):
        warns.append(f'{label}: perf is not an object')
        return None, None
    p = e.get('perf')
    if not isinstance(p, dict):
        if session == 'perf' and status != 'skipped':
            return dict(verdict='pending', met=None, metrics=[]), None
        return dict(verdict='n/a', met=None, metrics=[]), None
    w = p.get('waiver')
    waiver = None
    if isinstance(w, dict):
        waiver = dict(by=w.get('by'), at=w.get('at'), user_quote=w.get('user_quote'))
    met = p.get('met')
    if met is True:
        verdict = 'met'
    elif met is False:
        verdict = 'waived' if waiver else 'shortfall'
    else:
        verdict = 'pending'
    metrics = []
    for m in p.get('metrics') if isinstance(p.get('metrics'), list) else []:
        if isinstance(m, dict):
            metrics.append({k: m.get(k) for k in ('id', 'measured', 'min', 'pct', 'met')})
    return dict(verdict=verdict, met=met if isinstance(met, bool) else None, metrics=metrics), waiver


def _base_commit(parent_dir, task):
    if not _plain_name(task):
        return None
    data, _ = _read(Path(parent_dir).parent / task / 'task.json')
    meta = data.get('meta') if isinstance(data, dict) else None
    bc = meta.get('base_commit') if isinstance(meta, dict) else None
    return bc if isinstance(bc, str) and bc else None


def _inherits_from(entries, e, v2):
    """Replica of epic.render_stage_context's v2 rule: which handoff entries feed this session's block."""
    session = e.get('session')
    if not v2 or session not in ('quality', 'perf'):
        return []
    sid = e.get('stage')
    if session == 'perf':
        src = [x for x in entries if x.get('stage') == sid and x.get('session') == 'quality']
    else:
        ids = [x.get('stage') for x in entries]
        prev = ids[ids.index(sid) - 1] if sid in ids and ids.index(sid) > 0 else None
        src = [x for x in entries if prev is not None and x.get('stage') == prev and x.get('stage') != sid]
    return [f"{x.get('stage')}:{x.get('session')}" for x in src]


def _row(i, parent_dir, entries, e, v2, prev_commit):
    warns = []
    stage, session = e.get('stage'), e.get('session')
    task = e.get('task') if _plain_name(e.get('task')) else None
    status = e.get('status') if isinstance(e.get('status'), str) else 'pending'
    label = f'{stage}/{session}'
    skip = e.get('skip')
    skip_reason = skip.get('reason') if isinstance(skip, dict) and isinstance(skip.get('reason'), str) else None
    base = _base_commit(parent_dir, task) if task else None
    commit = e.get('commit') if isinstance(e.get('commit'), str) else None
    if not v2 or not base or not prev_commit:
        link = 'n/a'
    else:
        link = 'ok' if base == prev_commit else 'mismatch'
    inh = e.get('inherits') if isinstance(e.get('inherits'), dict) else {}
    smoke = inh.get('smoke_cases') if isinstance(inh.get('smoke_cases'), list) else []
    rc = e.get('capability_rows_changed')
    kl = e.get('known_limits') if isinstance(e.get('known_limits'), list) else []
    sr = e.get('smoke_rerun')
    q = e.get('quality')
    quality = None
    if isinstance(q, dict):
        quality = _scalars(q['summary']) if isinstance(q.get('summary'), dict) else {}
    perf, waiver = _perf_block(e, session, status, warns, label)
    row = dict(i=i, stage=stage, session=session if isinstance(session, str) else None, task=task, status=status,
               commit=commit, base_commit=base, base_link=link,
               inherits_from=_inherits_from(entries, e, v2),
               inherits=dict(testset=inh.get('testset') if isinstance(inh.get('testset'), str) else None,
                             smoke_cases=[s for s in smoke if isinstance(s, str)]),
               finished=e.get('finished') if isinstance(e.get('finished'), str) else None,
               skip_reason=skip_reason, rows_changed=len(rc) if isinstance(rc, list) else 0,
               known_limits=[s for s in kl if isinstance(s, str)],
               smoke_rerun=sr.get('result') if isinstance(sr, dict) and isinstance(sr.get('result'), str) else None,
               quality=quality, perf=perf, waiver=waiver,
               window=None, sessions=[], cost_usd=None, cost_missing=0, duration_s=0.0,
               current=False, why=None, quote=None, reason=None)
    return row, warns


def _stage_rolls(rows):
    order, by = [], {}
    for r in rows:
        if r['stage'] not in by:
            order.append(r['stage'])
            by[r['stage']] = []
        by[r['stage']].append(r)
    out = []
    for sid in order:
        rs = by[sid]
        done = [r['status'] in ('completed', 'skipped') for r in rs]
        status = 'completed' if all(done) else ('in_progress' if any(done) else 'pending')
        out.append(dict(stage=sid, rows=[r['i'] for r in rs], status=status, cost_usd=None, cost_missing=0,
                        duration_s=0.0))
    return out


def _its(s):
    """Epoch seconds of an ISO `...Z` string (second or ms resolution), None when absent or unparsable."""
    if not isinstance(s, str) or not s:
        return None
    try:
        d = datetime.fromisoformat(s[:-1] + '+00:00' if s.endswith('Z') else s)
        if d.tzinfo is None:
            d = d.replace(tzinfo=timezone.utc)
        return d.timestamp()
    except Exception:
        return None


def _num(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _child_start(tasks_root, task, sessions):
    """Real start (epoch s) of the child task, or None when its own bookkeeping has no timestamp. Source: the earliest
    `ts` of the child's entries.jsonl and `created_at` of its subtasks.json items (task.json `createdTs` is the epic's
    create time, so it is not used). Snapped back to the `first_ts` of the latest session that was already running
    then (first_ts <= start <= last_ts), since that session did the work before the first record was written."""
    if not (tasks_root is not None and _plain_name(task)):
        return None
    td = Path(tasks_root) / task
    cands = []
    try:
        with open(td / 'entries.jsonl', 'r', encoding='utf-8') as f:
            for ln in f:
                try:
                    t = _num(json.loads(ln).get('ts'))
                except Exception:
                    t = None
                if t is not None:
                    cands.append(t)
    except OSError:
        pass
    d, _ = _read(td / 'subtasks.json')
    items = d.get('items') if isinstance(d, dict) else None
    for it in items.values() if isinstance(items, dict) else []:
        t = _its(it.get('created_at')) if isinstance(it, dict) else None
        if t is not None:
            cands.append(t)
    if not cands:
        return None
    start = min(cands)
    live = [_num(x.get('first_ts')) for x in sessions or []
            if _num(x.get('first_ts')) is not None and _num(x.get('last_ts')) is not None
            and _num(x['first_ts']) <= start <= _num(x['last_ts'])]
    return max(live) - 0.001 if live else start  # windows are (start, end]: keep that session's own first_ts inside


def _windows(rows, entries, h, now, warns, tasks_root=None, sessions=None):
    """Set row['window'] = {start, end} (epoch s): a row ends at its `finished` (the first open entry ends at `now`) and
    starts at the child task's real start (`_child_start`, never earlier than the previous row's end). Without any
    child timestamp the start is the previous row's `finished` (the first row: roadmap_confirmed.at). A session in the
    gap between two windows is unbound. Anything else is None (zero width: no sessions)."""
    rc = h.get('roadmap_confirmed')
    at = rc.get('at') if isinstance(rc, dict) else None
    prev_end = _its(at)
    if at is not None and prev_end is None:
        warns.append('roadmap_confirmed.at unparsable: no session window')
    open_seen = False
    for r, e in zip(rows, entries):
        r['window'] = None
        real = _child_start(tasks_root, r['task'], sessions) if r['task'] is not None else None
        if r['status'] in ('completed', 'skipped'):
            raw = e.get('finished')
            fin = _its(raw)
            if raw is not None and fin is None:
                warns.append(f"{r['stage']}/{r['session']}: finished unparsable, no session window")
                prev_end = None
            elif fin is not None and prev_end is not None:
                st = prev_end if real is None else max(prev_end, min(real, fin))
                r['window'] = dict(start=st, end=fin)
                prev_end = fin
            elif fin is not None:
                prev_end = fin
        elif not open_seen:
            open_seen = True
            if r['task'] is not None and prev_end is not None:
                st = prev_end if real is None else max(prev_end, min(real, float(now)))
                r['window'] = dict(start=st, end=float(now))
            prev_end = None


def _sum(vals):
    """(sum rounded to 4 dp or None when every value is None, number of None values)."""
    have = [v for v in vals if v is not None]
    return (round(sum(have), 4) if have else None), len(vals) - len(have)


def attribute_sessions(rows, sessions):
    """Bind each session (by `first_ts`) to the row whose window contains it; -> (per-row session lists, unbound list)."""
    bound = {r['i']: [] for r in rows}
    unbound = []
    for s in sessions:
        ft = _num(s.get('first_ts'))
        lt = _num(s.get('last_ts'))
        item = dict(sid=s.get('sid'), first_ts=ft, last_ts=lt,
                    duration_s=round(max(0.0, lt - ft), 3) if ft is not None and lt is not None else 0.0,
                    cost_usd=_num(s.get('cost_usd')), cost_usd_incl_aux=_num(s.get('cost_usd_incl_aux')))
        hit = None
        if ft is not None:
            for r in rows:
                w = r['window']
                if w and w['start'] < ft <= w['end']:
                    hit = r['i']
                    break
        (bound[hit] if hit is not None else unbound).append(item)
    return bound, unbound


def rollup(out, bound, unbound):
    """Fill row, stage, total and unbound figures. A figure is None when every session in it has no cost, else
    the sum over the sessions that have one plus `cost_missing` (RT-10)."""
    for r in out['rows']:
        ss = bound.get(r['i'], [])
        r['sessions'] = ss
        r['cost_usd'], r['cost_missing'] = _sum([s['cost_usd'] for s in ss])
        r['duration_s'] = round(sum(s['duration_s'] for s in ss), 3)
    byi = {r['i']: r for r in out['rows']}
    for st in out['stages']:
        rs = [byi[i] for i in st['rows']]
        st['cost_usd'], _ = _sum([r['cost_usd'] for r in rs])
        st['cost_missing'] = sum(r['cost_missing'] for r in rs)
        st['duration_s'] = round(sum(r['duration_s'] for r in rs), 3)
    allb = [s for r in out['rows'] for s in r['sessions']]
    t = out['total']
    t['cost_usd'], t['cost_missing'] = _sum([s['cost_usd'] for s in allb])
    t['cost_usd_incl_aux'], _ = _sum([s['cost_usd_incl_aux'] for s in allb])
    t['duration_s'] = round(sum(r['duration_s'] for r in out['rows']), 3)
    t['sessions'] = len(allb)
    u = out['unbound']
    u['sessions'] = len(unbound)
    u['cost_usd'], u['cost_missing'] = _sum([s['cost_usd'] for s in unbound])


_NO_META = {'path': None, 'path_parts': [], 'score_total': None, 'feature_name': None, 'capabilities': [],
            'feature_why': 'no roadmap entry for this stage in scope/scope.json'}


def _stage_meta(parent_dir, warnings):
    """roadmap stage id -> path / path_parts / score_total, from scope/scope.json (read once)."""
    d, err = _read(Path(parent_dir) / 'scope' / 'scope.json')
    if err:
        warnings.append(f'scope.json unreadable: {err}')
        return {}
    road = d.get('roadmap') if isinstance(d, dict) else None
    meta = {}
    for st in road if isinstance(road, list) else []:
        if not (isinstance(st, dict) and isinstance(st.get('id'), str)):
            continue
        parts = st.get('path_parts')
        caps = st.get('capabilities')
        score = st.get('score')
        total = None
        if isinstance(score, dict):
            total = 0
            for r in score.get('rows') if isinstance(score.get('rows'), list) else []:
                if isinstance(r, dict):
                    for k in ('engine', 'kernel'):
                        v = r.get(k)
                        if isinstance(v, (int, float)) and not isinstance(v, bool):
                            total += v
        meta[st['id']] = {'path': st['path'] if isinstance(st.get('path'), str) else None,
                          'path_parts': [x for x in parts if isinstance(x, str)] if isinstance(parts, list) else [],
                          'score_total': total,
                          'feature_name': st['title'] if isinstance(st.get('title'), str) and st['title'] else None,
                          'capabilities': [x for x in caps if isinstance(x, str)] if isinstance(caps, list) else [],
                          'feature_why': None if isinstance(st.get('title'), str) and st['title']
                          else 'roadmap entry has no title'}
    return meta


def _merge_record(task_dir, warnings):
    """The session-merge.json record of `task_dir` (C-MERGE) -> {rows: {(stage, session): row}, selected, total, at,
    by}, or None when there is no usable record (an unreadable or malformed one adds a warning)."""
    d, err = _read(Path(task_dir) / 'session-merge.json')
    if err:
        warnings.append(f'session-merge.json unreadable: {err}')
        return None
    if d is None:
        return None
    sess = d.get('sessions') if isinstance(d, dict) else None
    if not isinstance(sess, list):
        warnings.append('session-merge.json: sessions is not a list')
        return None
    rows = {}
    for x in sess:
        if isinstance(x, dict) and isinstance(x.get('stage'), str) and isinstance(x.get('session'), str):
            rows[(x['stage'], x['session'])] = x
    return dict(rows=rows, selected=sum(1 for x in rows.values() if x.get('selected') is True), total=len(rows),
                at=d.get('at') if isinstance(d.get('at'), str) else None,
                by=d.get('by') if isinstance(d.get('by'), str) else None)


def _task_status(task_dir):
    d, _ = _read(Path(task_dir) / 'task.json')
    st = d.get('status') if isinstance(d, dict) else None
    return st if isinstance(st, str) and st else 'in_progress'


def _overlay_record(out, rec, rows, task_status):
    """Mark the rows the combined session does: current = selected; a selected row that is still pending (epic
    source) or planned (roadmap source) takes the task's status; an unselected one becomes `skipped` with its
    `skip_reason` when it has one (the row's own, else the record row's: `epic.py create` writes a skipped perf
    session as pending plus `skip`), else `not_requested`; completed / skipped rows keep their status."""
    for r in rows:
        x = rec['rows'].get((r['stage'], r['session']), {})
        sel = x.get('selected') is True
        r['current'] = sel
        for k in ('why', 'quote', 'reason'):
            r[k] = x[k] if isinstance(x.get(k), str) else None
        if sel and r['status'] in ('pending', 'planned'):
            r['status'] = task_status
        elif not sel and r['status'] in ('pending', 'planned'):
            reason = next((v for v in (r.get('skip_reason'), x.get('skip_reason')) if isinstance(v, str) and v), None)
            if reason:
                r['status'], r['skip_reason'] = 'skipped', reason
            else:
                r['status'] = 'not_requested'
    out['merged'] = dict(selected=rec['selected'], total=rec['total'], at=rec['at'], by=rec['by'])


def _finish(out, rows, sessions_fn, now, kept, h, windowed, note, tasks_root=None):
    """Rows, stages, focus, then costs: bound by window (`windowed`) or all unbound (a combined session)."""
    out['rows'] = rows
    out['stages'] = _stage_rolls(rows)
    out['present'] = True
    bt = out['bound_task']
    out['focus'] = next((r['i'] for r in rows if bt and r['task'] == bt), None)
    out['cost_note'] = note
    try:
        sess = [s for s in (sessions_fn() or []) if isinstance(s, dict)] if sessions_fn else []
    except Exception as ex:
        out['warnings'].append(f'epic: {type(ex).__name__}: {ex}')
        sess = []
        out['cost_note'] = None
    if windowed:
        _windows(rows, kept, h, now, out['warnings'], tasks_root, sess)
    bound, unbound = attribute_sessions(rows, sess)
    rollup(out, bound, unbound)


def build(parent_dir, bound_task_dir, sessions_fn, now):
    out = empty()
    out['source'] = 'epic'
    parent_dir = Path(parent_dir)
    out['parent'] = parent_dir.name
    out['bound_task'] = Path(bound_task_dir).name if bound_task_dir is not None else None
    h, err = _read(parent_dir / 'handoff.json')
    if err:
        out['warnings'].append(f'handoff.json unreadable: {err}')
        return out
    if not isinstance(h, dict):
        return out
    out['schema'] = h.get('schema') if isinstance(h.get('schema'), str) else None
    stages = h.get('stages')
    if not isinstance(stages, list):
        out['warnings'].append('handoff.json: stages is not a list')
        return out
    v2 = str(out['schema'] or '').endswith('/v2')
    stage_meta = _stage_meta(parent_dir, out['warnings'])
    entries = [e for e in stages if isinstance(e, dict) and isinstance(e.get('stage'), str)]
    rows, prev_commit = [], None
    for n, e in enumerate(stages):
        if not (isinstance(e, dict) and isinstance(e.get('stage'), str)):
            out['warnings'].append(f'entry {n} skipped: malformed')
            continue
        row, warns = _row(len(rows), parent_dir, entries, e, v2, prev_commit)
        out['warnings'].extend(warns)
        row.update(stage_meta.get(row['stage'], _NO_META))
        rows.append(row)
        if row['status'] == 'completed' and row['commit']:
            prev_commit = row['commit']
    rec = _merge_record(parent_dir, out['warnings'])
    if rec:
        _overlay_record(out, rec, rows, _task_status(parent_dir))
        _finish(out, rows, sessions_fn, now, entries, h, False, 'combined session: costs not split per session')
        return out
    _finish(out, rows, sessions_fn, now, entries, h, True, 'sessions of this checkout, bound by time window',
            parent_dir.parent)
    for r in rows:
        r['current'] = r['i'] == out['focus']
    return out


def build_roadmap(task_dir, sessions, now, sessions_fn=None):
    """Roadmap source (no epic exists): one row per `capabilities.roadmap_sessions` entry of the bound task's
    scope.json (`sessions`, passed in so this module stays stdlib only). Without a session-merge.json record every
    row is `planned` (`skipped` for a skipped perf session) and none is current; with one, see `_overlay_record`."""
    out = empty()
    out['source'] = 'scope-roadmap'
    task_dir = Path(task_dir)
    out['parent'] = task_dir.name
    out['bound_task'] = task_dir.name
    stage_meta = _stage_meta(task_dir, out['warnings'])
    entries = [s for s in sessions if isinstance(s, dict) and isinstance(s.get('stage'), str)
               and isinstance(s.get('session'), str)]
    rows = []
    for s in entries:
        skip = s['skip_reason'] if isinstance(s.get('skip_reason'), str) and s['skip_reason'] else None
        row = dict(i=len(rows), stage=s['stage'], session=s['session'], task=None,
                   status='skipped' if skip else 'planned', commit=None, base_commit=None, base_link='n/a',
                   inherits_from=_inherits_from(entries, s, True),
                   inherits=dict(testset=None, smoke_cases=[]), finished=None, skip_reason=skip, rows_changed=0,
                   known_limits=[], smoke_rerun=None, quality=None,
                   perf=dict(verdict='n/a', met=None, metrics=[]), waiver=None,
                   window=None, sessions=[], cost_usd=None, cost_missing=0, duration_s=0.0,
                   current=False, why=None, quote=None, reason=None)
        row.update(stage_meta.get(row['stage'], _NO_META))
        rows.append(row)
    rec = _merge_record(task_dir, out['warnings'])
    note = 'no epic: sessions are not bound to roadmap sessions'
    if rec:
        _overlay_record(out, rec, rows, _task_status(task_dir))
        for r in rows:
            if r['current']:
                r['task'] = out['bound_task']
        note = 'combined session: costs not split per session'
    _finish(out, rows, sessions_fn, now, entries, {}, False, note)
    return out


def build_plan(task_dir, plan, k_current, sessions_map, now, sessions_fn=None):
    """Epic-plan source (no handoff): one row per `sessions[]` entry of epic-plan.json, then one `not_requested` row per
    `not_done` label. `k_current` (1-based, or None for s0) is `in_progress`; another k takes the status of the task
    `sessions_map[str(k)]` names (a task dir name or path), else `planned`."""
    out = empty()
    out['source'] = 'epic-plan'
    task_dir = Path(task_dir)
    out['bound_task'] = task_dir.name
    par = plan.get('parent') if isinstance(plan, dict) else None
    out['parent'] = Path(par).name if isinstance(par, str) and par else task_dir.name
    out['schema'] = plan.get('schema') if isinstance(plan, dict) and isinstance(plan.get('schema'), str) else None
    sessions = plan.get('sessions') if isinstance(plan, dict) else None
    if not isinstance(sessions, list):
        out['warnings'].append('epic-plan.json: sessions is not a list')
        return out
    smap = sessions_map if isinstance(sessions_map, dict) else {}
    entries = [s for s in sessions if isinstance(s, dict) and isinstance(s.get('stage'), str)
               and isinstance(s.get('session'), str)]
    empty_meta = dict(_NO_META, feature_why='no scope roadmap read for an epic-plan source')

    def _row_of(i, stage, session, status, task, why, reason, inherits):
        r = dict(i=i, stage=stage, session=session, task=task, status=status, commit=None, base_commit=None,
                 base_link='n/a', inherits_from=inherits, inherits=dict(testset=None, smoke_cases=[]),
                 finished=None, skip_reason=None, rows_changed=0, known_limits=[], smoke_rerun=None, quality=None,
                 perf=dict(verdict='n/a', met=None, metrics=[]), waiver=None, window=None, sessions=[],
                 cost_usd=None, cost_missing=0, duration_s=0.0, current=False, why=why, quote=None, reason=reason)
        r.update(empty_meta)
        return r

    rows = []
    for n, s in enumerate(entries):
        k = s.get('k') if isinstance(s.get('k'), int) and not isinstance(s.get('k'), bool) else n + 1
        task, status = None, 'planned'
        if k_current is not None and k == k_current:
            status, task = 'in_progress', task_dir.name
        else:
            v = smap.get(str(k))
            if isinstance(v, str) and v:
                sk = Path(v)
                if not sk.is_absolute():
                    sk = task_dir.parents[2] / v
                task = sk.name
                status = _task_status(sk) if sk.is_dir() else 'planned'
        title = s.get('title') if isinstance(s.get('title'), str) and s['title'] else None
        row = _row_of(len(rows), s['stage'], s['session'], status, task, title, None,
                      _inherits_from(entries, s, True))
        row['current'] = k_current is not None and k == k_current
        rows.append(row)
    dev = plan.get('deviation_reason')
    reason = dev if isinstance(dev, str) and dev else 'not in this run (max sessions)'
    nd = plan.get('not_done')
    for lab in nd if isinstance(nd, list) else []:
        if not (isinstance(lab, str) and '/' in lab):
            continue
        stage, session = lab.split('/', 1)
        rows.append(_row_of(len(rows), stage, session, 'not_requested', None, None, reason, []))
    note = 'epic plan: sessions are not bound to roadmap sessions'
    _finish(out, rows, sessions_fn, now, entries, {}, False, note)
    return out
