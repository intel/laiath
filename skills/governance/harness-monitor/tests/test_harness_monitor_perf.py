# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""perf_view: roofline gap math, steps, rounds, hotspots, empty cases (snapshot key `perf`)."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import epic_view  # noqa: E402
import perf_fixtures  # noqa: E402
import perf_view  # noqa: E402


def _sec(tmp_path, pending=True):
    child = perf_fixtures.build(tmp_path, pending)
    return perf_view.build(epic_view.find_epic(child), child)


def test_empty_without_epic(tmp_path):
    assert perf_view.build(None, None)['present'] is False
    assert perf_view.build(None, tmp_path)['present'] is False


def test_metric_gaps(tmp_path):
    sec = _sec(tmp_path)
    assert sec['present'] and sec['task'] == 'ep-s1-perf' and sec['verdict'] == 'shortfall'
    m = {x['id']: x for x in sec['metrics']}
    p = m['prefill-4k']
    assert p['pct'] == 52.3 and p['gap_to_roofline_pct'] == 47.7
    assert p['target_pct'] == 60.0 and p['gap_to_target_pct'] == 7.7
    assert p['first_pct'] == 41.0 and p['met'] is False
    d = m['decode-4k']
    assert d['target_pct'] == 80.0 and d['gap_to_target_pct'] == 8.6


def test_rounds_steps_hotspots(tmp_path):
    sec = _sec(tmp_path)
    r1, r2 = sec['rounds']
    assert r1['gain_pct'] == 6.5 and r1['commit'] == 'a1b2c3d4e5f6' and r2['state'] == 'pending'
    assert sec['loop']['state'] == 'awaiting-run-result'
    st = {s['id']: s['state'] for s in sec['steps']}
    assert st['basis'] == 'done' and st['profile'] == 'done' and st['optimize'] == 'active' and st['exit'] == 'pending'
    assert sec['hotspots']['rows'][0][1] == 'kernel' and sec['hotspots']['rows'][1][1] == 'sdp_prefill_cascade'
    assert sec['basis']['prefill_chunk'] == 2048


def test_integrated_last_round(tmp_path):
    sec = _sec(tmp_path, pending=False)
    st = {s['id']: s['state'] for s in sec['steps']}
    assert st['optimize'] == 'done' and st['verify'] == 'done'
    assert sec['loop']['state'] == 'open'


def test_basis_verbatim_and_absent(tmp_path):
    sec = _sec(tmp_path)
    exp = {k: v for k, v in perf_fixtures.derived().items() if k != 'points'}
    exp.setdefault('accept_len', None)  # WP2 Part B: _BASIS_KEYS carries accept_len; None when derived has none (AR)
    got = dict(sec['basis'])
    assert got.pop('profile_state') == 'derived'
    assert got == exp
    child = tmp_path / 'lone'
    perf_fixtures.build_runs(child)
    s2 = perf_view.build(None, child)
    assert s2['basis']['profile_state'] == 'absent' and 'no platform-derived.json' in s2['basis']['reason']


def test_penalty_bounds_and_decode_keys(tmp_path):
    m = {x['id']: x for x in _sec(tmp_path)['metrics']}
    d, p = m['decode-4k'], m['prefill-4k']
    assert d['bound'] == 92.4 and d['bound_raw'] == 110.0
    assert p['bound'] == 3150.0 and p['bound_raw'] == 3705.9
    for k in ('tpot_raw_ms', 'tpot_pen_ms', 'eta_ma', 'eta_dense', 'decay', 'T', 'penalty_source', 'eta_total'):
        assert k in d['penalty']
    assert d['penalty']['penalty_source'] == 'tier'
    assert d['target_rule'] == 'decode >= 80% of roofline (AR 80, batch 1)'
    assert p['penalty'] == {'chunk': 2048, 'chunk_eta': 0.85, 'ref_mhz': 2400}
    assert p['target_rule'] == 'prefill >= 60% at ref clock 2400 MHz, chunk eta 0.85'


def _basis_key_metrics(tmp_path, keys):
    """Build the fixture, add spec keys to the 4k point and `basis_key: keys[id]` to the named handoff metrics."""
    child = perf_fixtures.build(tmp_path)
    dp = child / 'platform-derived.json'
    d = json.loads(dp.read_text(encoding='utf-8'))
    d['points'][0].update(spec_decode_bound_tok_s=150.0, spec_decode_bound_raw_tok_s=180.0, spec_decode_pct=65,
                          spec_decode_min_tok_s=97.5)
    dp.write_text(json.dumps(d), encoding='utf-8')
    hp = child.parent / 'ep' / 'handoff.json'
    h = json.loads(hp.read_text(encoding='utf-8'))
    for m in h['stages'][0]['perf']['metrics']:
        if m['id'] in keys:
            m['basis_key'] = keys[m['id']]
    hp.write_text(json.dumps(h), encoding='utf-8')
    return {x['id']: x for x in perf_view.build(epic_view.find_epic(child), child)['metrics']}


def test_metric_basis_key_uses_spec_keys(tmp_path):
    m = _basis_key_metrics(tmp_path, {'decode-4k': 'spec_decode_bound_tok_s'})
    d = m['decode-4k']
    assert d['bound'] == 150.0 and d['bound_raw'] == 180.0
    assert d['target_rule'] == 'decode >= 65% of roofline (spec 65, batch 1)'
    # without basis_key the AR keys still apply (decode-8k, prefill-4k)
    assert m['decode-8k']['bound'] == 88.1 and m['decode-8k']['bound_raw'] == 104.0
    assert m['prefill-4k']['bound'] == 3150.0


def test_metric_basis_key_absent_from_point_gives_none(tmp_path):
    m = _basis_key_metrics(tmp_path, {'decode-8k': 'spec_decode_bound_tok_s'})  # 8k point has no spec keys
    assert m['decode-8k']['bound'] is None and m['decode-8k']['bound_raw'] is None
    assert m['decode-4k']['bound'] == 92.4


def test_clock_factor_from_perf_clock_and_fallback(tmp_path):
    child = perf_fixtures.build(tmp_path)
    perf_fixtures.build_runs(child)
    sec = perf_view.build(epic_view.find_epic(child), child)
    c = {x['id']: x for x in sec['metrics']}['prefill-4k']['clock']
    assert c['factor'] == 0.875 and c['median_mhz'] == 2100.0 and c['ref_mhz'] == 2400.0 and c['source'].endswith('perf.log')
    assert {x['id']: x for x in sec['metrics']}['decode-4k']['clock'] is None
    c2 = {x['id']: x for x in _sec(tmp_path / 'b')['metrics']}['prefill-4k']['clock']
    assert c2['factor'] == 1 and c2['source'] is None and c2['note'] == 'factor=1 (no clock source)'
    child3 = perf_fixtures.build(tmp_path / 'c')
    perf_fixtures.build_runs(child3, clock=False)
    c3 = {x['id']: x for x in perf_view.build(epic_view.find_epic(child3), child3)['metrics']}['prefill-4k']['clock']
    assert c3['factor'] == 1 and c3['note'] == 'factor=1 (no clock source)'


def test_phases_derived_from_handoff(tmp_path):
    ph = _sec(tmp_path)['phases']
    pre, dec = ph['prefill'], ph['decode']
    assert pre['rounds_done'] == 2 and pre['cap'] == 5 and dec['rounds_done'] == 0
    assert pre['derived']['state'] == 'derived' and pre['derived']['source'] == 'handoff.json'
    assert pre['derived']['formula'] == 'ttft_ms = prefill_tokens / prefill_tps * 1000'
    assert pre['derived']['value'] == round(4096 / 1647.45 * 1000, 1)
    assert dec['derived']['formula'] == 'tpot_ms = 1000 / decode_tps'
    assert dec['derived']['value'] == round(1000 / dec['measured_tok_s'], 2)


def test_phases_run_log_median_ignores_invalid(tmp_path):
    child = tmp_path / 'lone'
    log = perf_fixtures.build_runs(child)
    sec = perf_view.build(None, child)
    assert sec['present'] is True and sec['source'] == 'runs' and sec['metrics'] == []
    pre, dec = sec['phases']['prefill'], sec['phases']['decode']
    assert pre['measured_tok_s'] == 2000.0 and dec['measured_tok_s'] == 50.0
    assert pre['derived']['value'] == 2048.0 and dec['derived']['value'] == 20.0
    assert pre['derived']['source'] == str(log) and pre['derived']['state'] == 'derived'


def _pp(ctx, dec, pre=None, tokens=True, valid='true'):
    s = f'PERF_POINT req=0 valid={valid} ctx={ctx} decode_tps={dec}'
    s += f' prefill_tps={pre}' if pre is not None else ''
    return s + (f' prefill_tokens={ctx}' if tokens else '') + '\n'


def _plog(root, sub, ctx, dec, n=2, extra='', age=0):
    """Producer-shaped log: `ME_PERF ctx=` header, PERF_POINT lines without ctx."""
    import os
    import time
    p = root / 'runs' / 'r1' / sub / 'measure.log'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f'ME_PERF ctx={ctx} max_ctx={ctx + 512}\n'
                 + f'PERF_POINT req=0 valid=true decode_tps={dec}\n' * n + extra, encoding='utf-8')
    t = time.time() - age
    os.utime(p, (t, t))
    return p


def test_runlog_medians_group_per_ctx(tmp_path):
    child = tmp_path / 'ctx'
    m1 = _plog(child, 'm1', 4096, 30, extra='PERF_POINT req=1 valid=false decode_tps=999\n', age=100)
    m2 = _plog(child, 'm2', 8192, 20, age=50)
    pts = perf_view._runlog_points(perf_view._run_logs(child))
    assert pts['by_ctx']['4096']['decode_tps'] == 30.0 and pts['by_ctx']['4096']['path'] == str(m1)
    assert pts['by_ctx']['8192']['decode_tps'] == 20.0 and pts['by_ctx']['8192']['path'] == str(m2)
    metrics = [dict(id='decode-4k', phase='decode', ctx=4096, measured=None)]
    ph = perf_view._phases(metrics, [], None, pts, 'handoff.json')
    assert ph['decode']['measured_tok_s'] == 30.0 and ph['decode']['measured_source'] == str(m1)
    # no group for the metric ctx -> nothing
    ph = perf_view._phases([dict(id='decode-2k', phase='decode', ctx=2048, measured=None)], [], None, pts, 'h')
    assert ph['decode']['measured_tok_s'] is None
    # newest log of the same ctx wins whole
    _plog(child, 'm3', 4096, 40, age=0)
    pts = perf_view._runlog_points(perf_view._run_logs(child))
    ph = perf_view._phases(metrics, [], None, pts, 'h')
    assert ph['decode']['measured_tok_s'] == 40.0


def test_phases_measured_ctx(tmp_path):
    ms = [dict(id='d4', phase='decode', ctx=4096, measured=None),
          dict(id='d32', phase='decode', ctx=32768, measured=10.0)]
    assert perf_view._phases(ms, [], None, None, 'h')['decode']['measured_ctx'] == '32768'
    child = tmp_path / 'mctx'
    _plog(child, 'm1', 4096, 30)
    pts = perf_view._runlog_points(perf_view._run_logs(child))
    ph = perf_view._phases([dict(id='d4', phase='decode', ctx=4096, measured=None)], [], None, pts, 'h')
    assert ph['decode']['measured_ctx'] == '4096'
    ph = perf_view._phases([dict(id='d4', phase='decode', ctx=4096, measured=None)], [], None, None, 'h')
    assert ph['decode']['measured_ctx'] is None and ph['decode']['measured_tok_s'] is None


def test_runlog_lone_group_and_explicit_ctx(tmp_path):
    child = tmp_path / 'lone8'
    _plog(child, 'm2', 8192, 20)
    pts = perf_view._runlog_points(perf_view._run_logs(child))
    m4 = [dict(id='decode-4k', phase='decode', ctx=4096, measured=None)]
    assert perf_view._phases(m4, [], None, pts, 'h')['decode']['measured_tok_s'] is None
    m0 = [dict(id='decode', phase='decode', measured=None)]
    assert perf_view._phases(m0, [], None, pts, 'h')['decode']['measured_tok_s'] == 20.0
    child2 = tmp_path / 'explicit'
    _plog(child2, 'm1', 4096, 30, extra=_pp(8192, 77))
    pts2 = perf_view._runlog_points(perf_view._run_logs(child2))
    assert pts2['by_ctx']['8192']['decode_tps'] == 77.0 and pts2['by_ctx']['4096']['decode_tps'] == 30.0


def test_prefill_without_tokens_names_reason(tmp_path):
    child = tmp_path / 'notok'
    log = child / 'runs' / 'r1' / 'perf.log'
    log.parent.mkdir(parents=True)
    log.write_text('PERF_POINT req=0 valid=true prefill_tps=2000.0 decode_tps=50.0\n', encoding='utf-8')
    der = perf_view.build(None, child)['phases']['prefill']['derived']
    assert der['state'] == 'absent' and 'prefill_tokens' in der['reason']


def test_phase_cap_follows_loop_extension(tmp_path):
    child = perf_fixtures.build_loop(tmp_path, 'extension')
    sec = perf_view.build(child.parent / 'ep', child)
    assert sec['phases']['prefill']['cap'] == sec['loop']['phases']['prefill']['cap'] == 6


def test_run_log_walk_is_bounded(tmp_path):
    child = tmp_path / 'deep'
    perf_fixtures.build_runs(child, name='runs/a/b/c/d/e/perf.log')
    assert perf_view._run_logs(child) == []
    perf_fixtures.build_runs(child, name='runs/a/b/c/d/perf.log')
    assert len(perf_view._run_logs(child)) == 1


def test_phases_absent_without_measurement(tmp_path):
    child = tmp_path / 'empty'
    child.mkdir()
    assert perf_view.build(None, child)['present'] is False
    perf_fixtures.build(tmp_path / 'z')
    h = tmp_path / 'z' / '.laiath' / 'tasks' / 'ep' / 'handoff.json'
    import json
    d = json.loads(h.read_text(encoding='utf-8'))
    for m in d['stages'][0]['perf']['metrics']:
        m.pop('measured')
        m.pop('pct')
    h.write_text(json.dumps(d), encoding='utf-8')
    child2 = tmp_path / 'z' / '.laiath' / 'tasks' / 'ep-s1-perf'
    sec = perf_view.build(epic_view.find_epic(child2), child2)
    assert sec['phases']['prefill']['derived']['state'] == 'absent'
    assert sec['phases']['decode']['derived']['state'] == 'absent'


def test_snapshot_section_registered():
    import collect
    assert 'perf' in dict(collect.SECTIONS) and 'perf' in collect.DEFAULTS
    html = (HERE.parent / 'scripts' / 'static' / 'index.html').read_text(encoding='utf-8')
    assert "'perf'" in html and 'renderPerf(s)' in html


# ---------------------------------------------------------------- trust (R8, V08 data half)

def _dash(v):
    return '-' if v is None else ('1' if v is True else ('0' if v is False else str(v)))


def _tsec(tmp_path, kind):
    td = perf_fixtures.trust_tree(tmp_path / kind, kind)
    return perf_view.build(epic_view.find_epic(td), td)


# kind -> (state, now, profile, bw level, xmx level, sha_match)
_TRUST_TABLE = {
    'noderived-untrusted': ('untrusted', 'untrusted', 'arc-b390-igpu', 'warn', 'bad', None),
    'remeasured-untrusted': ('changed', 'untrusted', 'bmg-g31-b60', 'warn', 'bad', False),
    'remeasured-confirmed': ('changed', 'confirmed', 'bmg-g31-b60', 'warn', 'warn', False),
    'confirmed': ('confirmed', 'confirmed', 'bmg-g31-b60', 'ok', 'ok', True),
    'unconfirmed': ('unconfirmed', 'unconfirmed', 'bmg-g31-b60', 'warn', 'warn', True),
    'lock-lost': ('untrusted', 'untrusted', 'bmg-g31-b60', 'bad', 'bad', True),
    'missing': ('missing', None, 'bmg-g31-b60', None, None, None),
    'unreadable': ('unreadable', None, 'bmg-g31-b60', None, None, None),
}
_XMX = 'xmx last-3 spread 0.090 > 0.05'


def test_trust_states(tmp_path):
    for kind, (state, now, pid, bw, xmx, match) in _TRUST_TABLE.items():
        sec = _tsec(tmp_path, kind)
        tr = sec['trust']
        assert tr['state'] == state and tr['now'] == now and tr['profile'] == pid, kind
        assert tr['sha_match'] is match, kind
        vals = tr['values']
        if bw is None:
            assert vals == {}, kind
            assert tr['summary'], kind
        else:
            assert vals['bandwidth_gbps']['level'] == bw and vals['xmx_tflops']['level'] == xmx, kind
        if state not in ('missing', 'none', 'unreadable'):
            import hashlib
            assert len(tr['sha']) == 64 and tr['sha'] == hashlib.sha256(open(tr['path'], 'rb').read()).hexdigest()
        if kind != 'noderived-untrusted':
            for m in sec['metrics']:
                assert m['bound_basis'] == ('xmx_tflops' if m['phase'] == 'prefill' else 'bandwidth_gbps'), kind
        print('TRUST-STATE %s state=%s now=%s profile=%s bw=%s xmx=%s sha_match=%s'
              % (kind, _dash(tr['state']), _dash(tr['now']), tr['profile'], _dash(bw), _dash(xmx), _dash(match)))
    v = _tsec(tmp_path, 'remeasured-untrusted')['trust']['values']
    assert v['xmx_tflops']['reason'] == 'basis derived from an older profile (sha mismatch); current profile untrusted: ' + _XMX
    assert v['xmx_tflops']['short'] == 'profile changed, ' + _XMX and v['bandwidth_gbps']['short'] == 'profile changed'
    v = _tsec(tmp_path, 'remeasured-confirmed')['trust']['values']
    assert v['xmx_tflops']['reason'] == 'basis derived from an older profile (sha mismatch)'
    v = _tsec(tmp_path, 'noderived-untrusted')['trust']['values']
    assert v['xmx_tflops']['reason'] == 'profile untrusted: ' + _XMX and v['xmx_tflops']['short'] == _XMX
    assert v['bandwidth_gbps']['reason'] == 'profile untrusted (' + _XMX + '): not gate-backed'
    assert v['bandwidth_gbps']['short'] == 'profile untrusted'
    v = _tsec(tmp_path, 'unconfirmed')['trust']['values']
    assert v['xmx_tflops']['reason'] == 'profile trusted, not confirmed by the user'
    assert v['bandwidth_gbps']['short'] == 'not confirmed'
    v = _tsec(tmp_path, 'lock-lost')['trust']['values']
    assert v['bandwidth_gbps']['reason'] == 'profile untrusted: lock lost' and v['xmx_tflops']['short'] == 'lock lost'
    assert _tsec(tmp_path, 'confirmed')['trust']['values']['xmx_tflops']['reason'] is None


def test_trust_id(tmp_path):
    import json
    ids = {}

    def check(name, parent, td, d):
        tr = perf_view.build(parent, td)['trust']
        want = perf_view._stage_io(d).Ctx(d).platform_id()
        assert tr['profile'] == want and want, name
        ids[name] = tr['profile']

    so = tmp_path / 'so' / '.laiath' / 'tasks' / 'so'
    perf_fixtures.scope_platforms(so, ['arc-b390-igpu'])
    check('scope_only', None, so, so)
    sv = tmp_path / 'sv' / '.laiath' / 'tasks' / 'sv'
    perf_fixtures.scope_platforms(sv, ['scope-a'])
    perf_fixtures.platforms_input(sv, 'input-b')
    check('scope_vs_input', None, sv, sv)
    child = perf_fixtures.build(tmp_path / 'ec')
    parent = child.parent / 'ep'
    (child / 'task.json').write_text(json.dumps({'parent': 'ep', 'meta': {'stage_id': 's1'}}), encoding='utf-8')
    perf_fixtures.scope_platforms(parent, ['bmg-g31-b60'])
    check('epic_child', parent, None, child)
    child2 = perf_fixtures.build(tmp_path / 'en')
    parent2 = child2.parent / 'ep'
    h = json.loads((parent2 / 'handoff.json').read_text(encoding='utf-8'))
    h['stages'][0]['task'] = 'ep-s2'
    (parent2 / 'handoff.json').write_text(json.dumps(h), encoding='utf-8')
    c2 = child2.parent / 'ep-s2'
    c2.mkdir()
    (c2 / 'task.json').write_text(json.dumps({'parent': 'ep', 'meta': {'stage_id': 's1'}}), encoding='utf-8')
    perf_fixtures.scope_platforms(parent2, ['scope-ep'])
    check('epic_child_noderived', parent2, c2, c2)
    assert len(ids) == 4
    print('TRUST-ID stage-io-parity n=4 ok=4 scope_only=%s scope_vs_input=%s epic_child=%s epic_child_noderived=%s'
          % (ids['scope_only'], ids['scope_vs_input'], ids['epic_child'], ids['epic_child_noderived']))


def test_trust_build_default(tmp_path):
    sec = _sec(tmp_path)
    tr = sec['trust']
    assert tr['state'] == 'confirmed' and tr['sha_match'] is True and tr['profile'] == 'bmg-g31-b60'
    assert all(v['level'] == 'ok' for v in tr['values'].values())
    assert perf_view.build(None, None)['trust']['state'] == 'none'
