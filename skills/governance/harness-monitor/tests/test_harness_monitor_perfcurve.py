# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""perf_view `phases.<ph>.curve`: per-round roofline % series (C1 of plan-lite)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import epic_view  # noqa: E402
import perf_fixtures  # noqa: E402
import perf_view  # noqa: E402


def _curves(tmp_path, name):
    child = perf_fixtures.build_curve(tmp_path, name)
    sec = perf_view.build(epic_view.find_epic(child), child)
    return {ph: P['curve'] for ph, P in sec['phases'].items()}


def _pts(line):
    return [(p['x'], p['kind'], p['pct']) for p in line['points']]


def test_curve_full(tmp_path):
    cv = _curves(tmp_path, 'curve-full')
    pre = cv['prefill']
    assert pre['rounds'] == 5 and pre['xmax'] == 5 and pre['reason'] is None
    lines = {ln['metric']: ln for ln in pre['lines']}
    assert [ln['metric'] for ln in pre['lines']] == ['prefill-4k', 'prefill-8k']
    p4 = lines['prefill-4k']
    assert _pts(p4) == [(0, 'base', 40), (1, 'round', 46), (2, 'carried', 46), (3, 'round', 46),
                       (4, 'carried', 46), (5, 'round', 55)]
    assert p4['points'][3]['kept'] is False
    assert lines['prefill-8k']['points'][0]['x'] == 1 and lines['prefill-8k']['points'][0]['kind'] == 'base'
    assert pre['targets'] == [{'pct': 60.0, 'metrics': ['prefill-4k', 'prefill-8k']}]
    dec = cv['decode']
    dl = {ln['metric']: ln for ln in dec['lines']}
    last = dl['decode-4k']['points'][-1]
    assert last['met'] is True and last['kept'] is True
    d8 = [p for p in dl['decode-8k']['points'] if p['x'] == 4]
    assert d8 and d8[0]['kept'] is False
    assert [t['pct'] for t in dec['targets']] == [80.0]


def test_curve_none(tmp_path):
    for P in _curves(tmp_path, 'curve-none').values():
        assert P['rounds'] == 0 and P['reason'] == 'no rounds yet' and P['lines'] == [] and P['xmax'] == 5


def test_curve_one(tmp_path):
    cv = _curves(tmp_path, 'curve-one')
    pre = cv['prefill']
    assert len(pre['lines']) == 1 and pre['xmax'] == 5
    assert _pts(pre['lines'][0]) == [(0, 'base', 40), (1, 'round', 46)]
    assert cv['decode']['reason'] == 'no rounds yet'


def test_curve_trust_marks(tmp_path, monkeypatch):
    """WP-HARNESS-STAB-2 T3: a heat-soaked point is `trusted: False` with its reason; the others are trusted."""
    monkeypatch.delenv('LAIATH_PERF_TRUST_MIN_RUNS', raising=False)
    pre = _curves(tmp_path, 'curve-trust')['prefill']
    pts = pre['lines'][0]['points']
    got = [(p['x'], p['kind'], p['pct'], p['trusted'], p['trust_reason']) for p in pts]
    assert got[:3] == [(0, 'base', 40, True, None), (1, 'round', 46, True, None), (2, 'round', 52, False, 'heatsoak')], got
    # positive control: the same series without the flag has every point trusted
    rows = [dict(_lrow(1, 'prefill-4k', 40, 46), trust_before={'prefill-4k': None}, trust_after={'prefill-4k': None})]
    assert all(p['trusted'] for p in perf_view._curve(rows, [], 'prefill', 5)['lines'][0]['points'])
    # a single-run side is untrusted with reason single-run
    assert perf_view._side_trust({'id': 'x', 'n': 1}) == 'single-run' and perf_view._side_trust({'n': 3}) is None
    # a carried point keeps the trust of the value it carries
    rows = [dict(_lrow(1, 'prefill-4k', 40, 46), trust_before={'prefill-4k': None}, trust_after={'prefill-4k': 'heatsoak'}),
            _lrow(2, 'prefill-8k', 30, 33)]
    cr = {p['kind']: p for p in perf_view._curve(rows, [], 'prefill', 5)['lines'][0]['points'] if p['x'] == 2}
    assert cr['carried']['trusted'] is False and cr['carried']['trust_reason'] == 'heatsoak'


def _row(n, metric, optimize='run', bp=None, ap=None):
    return dict(n=n, metric=metric, optimize=optimize, before_pct=bp, after_pct=ap,
                gain_pct=round(ap - bp, 1) if ap is not None and bp is not None else None, met=None)


def test_curve_direct_edges():
    c = perf_view._curve([_row(3, 'prefill-4k', 'declined')], [], 'prefill', 5)
    assert c['gaps'] == [{'x': 1, 'n': 3, 'metric': 'prefill-4k', 'why': 'no run (optimize declined)', 'pending': False}]
    c = perf_view._curve([_row(1, 'prefill-4k')], [], 'prefill', 5)
    assert c['gaps'][0]['why'] == 'run result pending' and c['gaps'][0]['pending'] is True
    assert c['reason'] == 'no measured round yet' and c['lines'] == []
    rows = [_row(i, 'prefill-4k', bp=40, ap=41) for i in range(1, 8)] + [_row(8, 'decode-4k', bp=60, ap=61)]
    c = perf_view._curve(rows, [], 'prefill', None)
    assert c['xmax'] == 7 and c['rounds'] == 7 and [ln['metric'] for ln in c['lines']] == ['prefill-4k']


def _lrow(n, metric, bp=None, ap=None, rb=None, ra=None, opt='run'):
    return dict(n=n, metric=metric, optimize=opt, before_pct=bp, after_pct=ap, now_pct=None, gain_pct=None, met=None,
                run_before=rb or {}, run_after=ra or {})


def test_curve_carry_live_shape():
    rows = [
        _lrow(1, 'decode_4k', 51.5, 57.8, {'decode_4k': 51.5, 'decode_8k': 47.5, 'prefill_4k': 5.4},
              {'decode_4k': 57.8, 'decode_8k': 58.0, 'prefill_4k': 5.5}),
        _lrow(2, 'prefill_4k', ra={'decode_4k': 57.5, 'decode_8k': 56.3}),
        _lrow(3, 'decode_8k', 56.3, 67.8, ra={'decode_4k': 68.8}),
        _lrow(4, 'prefill_8k', ra={'decode_4k': 66.9, 'decode_8k': 64.2}),
        _lrow(5, 'decode_4k', 66.9, 68.5, ra={'decode_8k': 59.5}),
        _lrow(6, 'decode_4k', 68.5, 72.3, ra={'decode_8k': None}),
        _lrow(7, 'prefill_4k', ra={'decode_4k': 70.9, 'decode_8k': 73.1}),
        _lrow(8, 'decode_4k', 70.9),
    ]
    cv = perf_view._curve(rows, [], 'decode', 5)
    ln = {x['metric']: x for x in cv['lines']}
    assert set(ln) == {'decode_4k', 'decode_8k'}
    for L in ln.values():
        assert [p['x'] for p in L['points']] == [0, 1, 2, 3, 4, 5]
    d8 = {p['x']: p for p in ln['decode_8k']['points']}
    assert d8[4]['kind'] == 'carried' and d8[4]['from_n'] == 5 and d8[4]['pct'] == 59.5
    assert d8[5]['kind'] == 'carried' and d8[5]['pct'] == 73.1 and d8[5]['from_n'] == 7
    assert d8[5]['from_when'] == 'after' and d8[5]['pending'] is True
    d4 = {p['x']: p for p in ln['decode_4k']['points']}
    assert d4[5]['kind'] == 'carried' and d4[5]['pct'] == 70.9 and d4[5]['pending'] is True and d4[5]['targeted'] is True
    for p in (d8[4], d8[5], d4[5]):
        assert not p.get('gain_pct') and not p.get('kept') and not p.get('provisional')
    assert d4[3]['between'] == [{'n': 4, 'pct': 66.9, 'metric': 'prefill_8k'}]
    assert [(g['x'], g['n'], g['pending']) for g in cv['gaps']] == [(5, 8, True)]
    cur = [dict(id='decode_8k', pct=74.0, phase='decode')]
    cv2 = perf_view._curve(rows, cur, 'decode', 5)
    p = {x['metric']: x for x in cv2['lines']}['decode_8k']['points'][-1]
    assert p['x'] == 5 and p['provisional'] is True and p['pct'] == 74.0 and p['pending'] is True
    print('PERFCURVE carry-live ok=1')


def test_empty_keeps_no_phases():
    assert perf_view.empty()['phases'] is None
