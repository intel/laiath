# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Perf lane of the flow graph (C-FLOWLANE): six nodes basis..exit, five `next` edges, one `return` edge verify -> profile.

Read-only view over the perf section (`perf_view.build`); `collect.flow_section` appends it only when the section is present.
`workflow_row` adds the row of eight `perfwf_*` nodes drawn under the lane: the stages of the tuning workflow that runs
inside `Tune kernels`, with the per-attempt loop as a return edge.
"""
import json
from pathlib import Path

import perf_view

_IDS = ('basis', 'baseline', 'profile', 'optimize', 'verify', 'exit')
_NODE_STATE = dict(done='done', active='running', skipped='skipped', pending='idle')
_WF = ('accept', 'reference', 'propose', 'write', 'test', 'keep', 'engine', 'summary')
_WF_LABELS = dict(accept='Accept job', reference='Reference run', propose='Propose change', write='Write kernel',
                  test='Test and time', keep='Keep or drop', engine='Add to engine', summary='Summary')
_WF_TIPS = dict(
    accept='The tuning job is checked and accepted or refused before any work starts.',
    reference='Run the original kernel once to record the reference speed every attempt is compared with.',
    propose='Per attempt loop, step 1: pick one change to try (budget %s attempts).',
    write='Per attempt loop, step 2: write the kernel with that change (budget %s attempts).',
    test='Per attempt loop, step 3: check the result is correct and time it (budget %s attempts).',
    keep='Per attempt loop, step 4: keep the attempt if it is faster and correct, else drop it (budget %s attempts).',
    engine='Copy the best kept kernel into the engine source.',
    summary='The run writes its summary report (report.html).')


def _pen_sentence(perf_sec, cur):
    """Tooltip sentence: percentages are of the roofline (with penalty), with the current metric's rooflines when known."""
    s = 'Percentages are of the roofline (with penalty)'
    ms = [m for m in perf_sec.get('metrics') or [] if isinstance(m, dict)]
    m = next((x for x in ms if cur and x.get('id') == cur), ms[0] if ms else None)
    if m and m.get('bound') is not None and m.get('bound_ideal') is not None:
        try:
            return '%s; raw roofline (no penalty) %g tok/s, roofline %g tok/s.' % (s, float(m['bound_ideal']), float(m['bound']))
        except (TypeError, ValueError):
            pass
    return s + '.'


def lane(perf_sec, base_nodes):
    """(nodes, edges) of the perf lane; ([], []) when the perf section is absent."""
    if not isinstance(perf_sec, dict) or not perf_sec.get('present'):
        return [], []
    steps = {s['id']: s.get('state', 'pending') for s in perf_sec.get('steps') or [] if isinstance(s, dict)}
    lbl = {s['id']: s.get('label') or s['id'] for s in perf_sec.get('steps') or [] if isinstance(s, dict)}
    tips = {s['id']: s.get('title') for s in perf_sec.get('steps') or [] if isinstance(s, dict)}
    loop = perf_sec.get('loop') or {}
    ph = loop.get('phases') or {}
    pl = loop.get('plateau') or {}
    rounds = loop.get('rounds') or 0
    y = max([n.get('y', 0) for n in base_nodes if isinstance(n, dict)] or [-1]) + 1
    notes = dict(basis='roofline (w/ pen.)', baseline='% of roofline')
    if ph:
        p, d = ph.get('prefill') or {}, ph.get('decode') or {}
        notes['optimize'] = 'P %s/%s D %s/%s' % (p.get('k', 0), p.get('cap', 5), d.get('k', 0), d.get('cap', 5))
    if pl:
        notes['verify'] = 'plateau %s/%s' % (pl.get('count', 0), pl.get('of', 3))
    if loop.get('state'):
        notes['exit'] = str(loop['state'])
    cur = loop.get('current')
    phase_txt = None
    if cur:
        phase = 'prefill' if str(cur).startswith('prefill') else 'decode'
        phase_txt = 'current phase: %s (%s)' % (phase, cur)
        notes['profile'] = 'round %d %s' % (rounds + 1 if loop.get('state') == 'open' else rounds, phase)
    nodes = []
    for x, k in enumerate(_IDS):
        st = steps.get(k, 'pending')
        n = dict(id='perf_' + k, label=lbl.get(k, k), group='perf', optional=False, state=_NODE_STATE.get(st, 'idle'),
                 runs=rounds if k in ('profile', 'optimize', 'verify') else 0, fails=0, x=x, y=y)
        if k in notes:
            n['note'] = notes[k]
        tip = tips.get(k) or perf_view.TIPS.get(k)
        n['title'] = '%s %s' % (tip, phase_txt) if (k == 'optimize' and phase_txt) else tip
        if k in ('basis', 'baseline', 'verify', 'exit'):
            n['title'] = '%s %s' % (tip, _pen_sentence(perf_sec, cur)) if tip else _pen_sentence(perf_sec, cur)
        nodes.append(n)
    edges = []
    for a, b in zip(_IDS, _IDS[1:]):
        sa, sb = steps.get(a, 'pending'), steps.get(b, 'pending')
        state = 'traversed' if sa in ('done', 'skipped') and sb != 'pending' else 'idle'
        if sb == 'active':
            state = 'active'
        edges.append(dict(**{'from': 'perf_' + a, 'to': 'perf_' + b}, kind='next', label='', state=state,
                          count=1 if state != 'idle' else 0, current=state == 'active'))
    back = max(rounds - 1, 0)
    edges.append(dict(**{'from': 'perf_verify', 'to': 'perf_profile'}, kind='return', label='next round',
                      state='traversed' if back else 'idle', count=back, current=False))
    model = _model()
    if isinstance(model, dict):
        rn, re_ = reuse_row(perf_sec, nodes, model)
        nodes += rn
        edges += re_
    return nodes, edges


def _edge(a, b, kind, label, state, count):
    return dict(**{'from': a, 'to': b}, kind=kind, label=label, state=state, count=count, current=state == 'active')


_MODEL = {}
_REUSE_TIPS = dict(
    perfreuse_revisit='Start of the round: read perf-reuse-ledger.md; an op below its target is re-opened one level up.',
    perfreuse_scan='Scan the LAIATH kernels and the KO skills and assets for the op: one candidate table per op.',
    perfreuse_level='Pick the reuse level G0-G7 for the op and record why. G4 and above run the KO workflow.',
    perfreuse_kdi='Levels G0-G3 hand the work to kernel-design-impl: no KO run for this op.')


def _model():
    """`flows.perf_reuse` of flow.json (memo on mtime_ns), or None when unreadable."""
    p = Path(__file__).with_name('flow.json')
    try:
        mt = p.stat().st_mtime_ns
        if _MODEL.get('mt') != mt:
            m = (json.loads(p.read_text(encoding='utf-8')).get('flows') or {}).get('perf_reuse')
            _MODEL.update(mt=mt, m=m if isinstance(m, dict) else None)
        return _MODEL['m']
    except Exception:
        return None


def reuse_row(perf_sec, lane_nodes, model):
    """(nodes, edges) of the Step 0b row `perfreuse_*` drawn under the perf lane (model = flows.perf_reuse).

    The edge `perfreuse_level -> perfwf_accept` of the model is drawn by `workflow_row` (it replaces its entry edge)."""
    reuse = perf_sec.get('reuse') if isinstance(perf_sec.get('reuse'), dict) else {}
    cur = reuse.get('current') if isinstance(reuse.get('current'), dict) else None
    ops = [o for o in reuse.get('ops') or [] if isinstance(o, dict)]
    lane_y = max([n.get('y', 0) for n in lane_nodes if isinstance(n, dict)] or [0])
    opt = next((n.get('state') for n in lane_nodes if isinstance(n, dict) and n.get('id') == 'perf_optimize'), 'idle')
    st = dict(perfreuse_revisit='idle', perfreuse_scan='idle', perfreuse_level='idle', perfreuse_kdi='idle')
    notes = {}
    why = reuse.get('current_reason')
    if opt != 'idle':
        if cur:
            st.update(perfreuse_revisit='done', perfreuse_scan='done', perfreuse_level='done')
            notes['perfreuse_level'] = '%s · %s' % (cur.get('level'), 'no KO' if cur.get('ko') is False
                                                    else 'KO %s' % (cur.get('budget') or ''))
            notes['perfreuse_level'] = notes['perfreuse_level'].strip()
            if cur.get('ko') is False:
                st['perfreuse_kdi'] = 'done' if opt == 'done' else 'running'
            elif cur.get('ko') is True:
                st['perfreuse_kdi'] = 'skipped'
        elif opt == 'running':
            st['perfreuse_level'] = 'running'
            notes['perfreuse_level'] = 'no reuse record'
    notes['perfreuse_revisit'] = ('ledger: %d ops · %d re-open' % (len(ops), sum(1 for o in ops if o.get('reopen') == 'yes'))
                                  if reuse.get('present') else 'no ledger')
    nodes = []
    for m in model.get('nodes') or []:
        k = m['id']
        s = st.get(k, 'idle')
        tip = m.get('title') or _REUSE_TIPS.get(k) or m.get('label')
        if k == 'perfreuse_level':
            tip = '%s %s' % (tip, (cur or {}).get('reason') or why or '')
            tip = tip.strip()
        n = dict(id=k, label=m.get('label') or k, group='perf-reuse', optional=False, state=s,
                 runs=1 if s == 'done' else 0, fails=0, x=m.get('x', 0), y=lane_y + 1, title=tip)
        if notes.get(k):
            n['note'] = notes[k]
        nodes.append(n)

    def tstate(b):
        sb = st.get(b, 'idle')
        return 'active' if sb == 'running' else ('traversed' if sb == 'done' else 'idle')
    edges = []
    for e in model.get('edges') or []:
        a, b = e['from'], e['to']
        if b == 'perfwf_accept':
            continue
        if b == 'perf_verify':
            state = 'traversed' if st['perfreuse_kdi'] == 'done' else 'idle'
        elif a == 'perf_optimize':
            state = 'traversed' if opt != 'idle' else 'idle'
        else:
            state = tstate(b)
        edges.append(_edge(a, b, e.get('kind', 'next'), e.get('label', ''), state, 1 if state != 'idle' else 0))
    return nodes, edges


def workflow_row(perf_sec, lane_nodes):
    """(nodes, edges) of the workflow row inside `Tune kernels`; ([], []) when there is no perf section or no lane."""
    if not isinstance(perf_sec, dict) or not perf_sec.get('present') or not lane_nodes:
        return [], []
    wf = perf_sec.get('workflow')
    if not isinstance(wf, dict):
        return [], []
    y = max(n.get('y', 0) for n in lane_nodes if isinstance(n, dict)) + 1
    absent = not wf.get('present')
    if absent and not wf.get('reason'):
        return [], []
    # no run data: the same eight idle nodes, with the reason on the first one
    st = {} if absent else (wf.get('stages') if isinstance(wf.get('stages'), dict) else {})
    notes = {} if absent else (wf.get('notes') if isinstance(wf.get('notes'), dict) else {})
    tries = 0 if absent else (wf.get('tries') or 0)
    bud = '0/10' if absent else '%g/%s' % (wf.get('budget_used') or 0, wf.get('budget_max', 10))
    nodes = []
    for x, k in enumerate(_WF):
        s = st.get(k, 'pending')
        tip = _WF_TIPS[k] % bud if '%s' in _WF_TIPS[k] else _WF_TIPS[k]
        n = dict(id='perfwf_' + k, label=_WF_LABELS[k], group='perf-run', optional=False,
                 state=_NODE_STATE.get(s, 'idle'),
                 runs=tries if k in ('propose', 'write', 'test', 'keep') else (1 if s == 'done' else 0),
                 fails=0 if absent else ((wf.get('dropped') or 0) if k == 'keep' else 0), x=x, y=y, title=tip)
        if notes.get(k):
            n['note'] = str(notes[k])
        if absent and k == 'accept':
            n['note'] = 'no run data'
            n['title'] = '%s %s' % (tip, wf['reason'])
        nodes.append(n)
    estate = 'active' if st.get('accept') == 'active' else ('traversed' if st.get('accept', 'pending') != 'pending' else 'idle')
    ecount = 0 if st.get('accept', 'pending') == 'pending' else 1
    if any(isinstance(n, dict) and n.get('id') == 'perfreuse_level' for n in lane_nodes):
        cur = (perf_sec.get('reuse') or {}).get('current') if isinstance(perf_sec.get('reuse'), dict) else None
        if isinstance(cur, dict) and cur.get('ko') is False:
            estate, ecount = 'idle', 0
        edges = [_edge('perfreuse_level', 'perfwf_accept', 'next', 'G4-G7 KO run', estate, ecount)]
    else:
        edges = [_edge('perf_optimize', 'perfwf_accept', 'next', 'inside', estate, ecount)]
    for a, b in zip(_WF, _WF[1:]):
        sa, sb = st.get(a, 'pending'), st.get(b, 'pending')
        state = 'traversed' if sa in ('done', 'skipped') and sb != 'pending' else 'idle'
        if sb == 'active':
            state = 'active'
        edges.append(_edge('perfwf_' + a, 'perfwf_' + b, 'next', '', state, 1 if state != 'idle' else 0))
    back = max(tries - 1, 0)
    edges.append(_edge('perfwf_keep', 'perfwf_propose', 'return', 'next attempt', 'traversed' if back else 'idle', back))
    return nodes, edges
