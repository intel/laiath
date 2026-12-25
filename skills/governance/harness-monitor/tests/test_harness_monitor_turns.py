# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""R8 API turns / token totals (task 11-06-harness-monitor-local-llm WP4, V07): llm_backend.turn_stats (plan C-TURNS) and
the `llm.turns` key of collect.llm_section. `llm_backend.server_load` is stubbed in every snapshot test: no socket opens.
Names start `test_turns_` (V07 selects `-k test_turns_`).
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
sys.path.insert(0, str(HM))
sys.path.insert(0, str(HERE))
import collect  # noqa: E402
import harness_sim  # noqa: E402
import hra_lib  # noqa: E402
import llm_backend  # noqa: E402

BASE_URL = 'http://h.example:8123'
STUB_OK = {'state': 'ok', 'reason': None, 'url': BASE_URL + '/metrics', 'sampled_at': 1.0, 'elapsed_ms': 3,
           'running': 0, 'waiting': 0, 'kv_pct': 1.0, 'gen_tps': 1.0}


def _stub(monkeypatch):
    monkeypatch.setattr(llm_backend, 'server_load', lambda base_url, now, *a, **kw: dict(STUB_OK))


def _ctx(sim, flush=True):
    if flush:
        sim.flush()
    import server
    ctx = collect.load_ctx(server.parse_args(['--once', '--out', str(sim.root / 'out'), *sim.args()]))
    assert ctx.mode == 'live'
    return ctx


def _req(pid, agent, inp, out, cr, cc, t=0.0):
    return hra_lib.Req(t, pid, 0.0, inp, out, cr, cc, 'm', 1000, None, agent)


def _rows(pid='p'):
    """3 main, 4 sub (two subagent ids), 1 unattributed: hand sums per group below."""
    return [
        _req(pid, 'MAIN', 1, 10, 100, 5), _req(pid, 'MAIN', 2, 20, 200, 0), _req(pid, 'MAIN', 3, 30, 300, 7),
        _req(pid, 'a1', 4, 40, 400, 0), _req(pid, 'a1', 5, 50, 500, 1), _req(pid, 'a2', 6, 60, 600, 2),
        _req(pid, 'a2', 7, 70, 700, 3),
        _req(pid, None, 8, 80, 800, 4),
    ]


def test_turns_split_main_sub_other():
    t = llm_backend.turn_stats(_rows())
    assert (t['main']['turns'], t['sub']['turns'], t['other']['turns'], t['turns']) == (3, 4, 1, 8)
    assert t['main'] == {'turns': 3, 'in_tokens': 6 + 600 + 12, 'out_tokens': 60}
    assert t['sub'] == {'turns': 4, 'in_tokens': 22 + 2200 + 6, 'out_tokens': 220}
    assert t['other'] == {'turns': 1, 'in_tokens': 8 + 800 + 4, 'out_tokens': 80}
    assert t['outside'] == {'turns': 0, 'in_tokens': 0, 'out_tokens': 0}
    assert t['in_tokens'] == 618 + 2228 + 812 and t['out_tokens'] == 360
    extra = [_req('rep', None, 1000, 900, 800, 700), _req('rep', None, 1, 1, 1, 1)]
    cut = llm_backend.turn_stats(_rows() + extra)  # pid `rep` carries no attributed request -> outside the run cut
    assert cut['outside'] == {'turns': 2, 'in_tokens': 2500 + 3, 'out_tokens': 901}
    for k in ('turns', 'in_tokens', 'out_tokens', 'uncached_in', 'cache_read', 'cache_write', 'main', 'sub', 'other'):
        assert cut[k] == t[k], k
    nopid = llm_backend.turn_stats([_req(None, a, 1, 1, 1, 1) for a in ['MAIN'] * 3 + ['a1'] * 4 + [None] * 3])
    assert nopid['outside']['turns'] == 0 and nopid['turns'] == 10  # every pid None, none attributed pid -> no cut
    unattr = llm_backend.turn_stats([_req(None, None, 1, 1, 1, 1)] * 3)  # no attributed request: no cut
    assert unattr['outside']['turns'] == 0 and unattr['turns'] == 3 and unattr['other']['turns'] == 3


def test_turns_input_includes_cache():
    rows = _rows()
    t = llm_backend.turn_stats(rows)
    assert t['in_tokens'] == sum(r.inp + r.cr + r.cc for r in rows)
    assert t['uncached_in'] == sum(r.inp for r in rows) == 36
    assert t['cache_read'] == sum(r.cr for r in rows) == 3600
    assert t['cache_write'] == sum(r.cc for r in rows) == 22
    assert t['in_tokens'] == t['uncached_in'] + t['cache_read'] + t['cache_write']
    assert t['in_tokens'] == llm_backend.request_stats(rows, lambda a: a)['in_tokens']
    assert llm_backend.turn_stats([])['turns'] == 0


def test_turns_sim_attribution(tmp_path, monkeypatch):
    """RT-17: attribution through hra_lib.load_run (no hand-set `agent`): main / sub / other / outside = 3 / 4 / 1 / 2."""
    _stub(monkeypatch)
    sim = harness_sim.llm_turns(tmp_path, BASE_URL)
    snap = collect.build_snapshot(_ctx(sim))
    t = snap['llm']['turns']
    assert (t['main']['turns'], t['sub']['turns'], t['other']['turns'], t['outside']['turns']) == (3, 4, 1, 2), t
    assert t['turns'] == 8 and t['source'] == 'telemetry'
    assert t['main']['out_tokens'] == 60 and t['main']['in_tokens'] == 3 * (7 + 300)
    assert t['outside']['out_tokens'] == 40
    assert not [w for w in snap['warnings'] if w.startswith('llm')]


def test_turns_both_sources(tmp_path, monkeypatch):
    _stub(monkeypatch)
    sim = harness_sim.llm_local(tmp_path / 'tel', BASE_URL)
    n = sum(1 for e in sim.events if e['event'] == 'api_request')
    llm = collect.build_snapshot(_ctx(sim))['llm']
    assert llm['turns']['source'] == 'telemetry' and llm['turns']['turns'] == n == 4
    est = harness_sim.llm_local(tmp_path / 'est', BASE_URL)
    est.telemetry = False  # transcripts only: no events file
    llm = collect.build_snapshot(_ctx(est))['llm']
    assert llm['turns']['source'] == 'estimate' and llm['turns']['turns'] > 0
    assert llm['requests'] is None  # the throughput block stays telemetry-only
    empty = harness_sim.s9_empty(tmp_path / 'empty')
    import server
    ctx = collect.load_ctx(server.parse_args(['--once', '--out', str(tmp_path / 'empty' / 'out'), *empty.args()]))
    assert collect.build_snapshot(ctx)['llm']['turns'] is None
    assert collect.DEFAULTS['llm'](ctx)['turns'] is None


def test_turns_no_new_fold(tmp_path, monkeypatch):
    _stub(monkeypatch)
    sim = harness_sim.llm_local(tmp_path, BASE_URL)
    ctx1 = _ctx(sim)
    collect.build_snapshot(ctx1)
    ev = lambda: hra_lib.FOLD_STATS['by_key'].get('events', {}).get('lines', 0)  # noqa: E731
    lines0, keys0 = ev(), set(hra_lib.FOLD_STATS['by_key'])
    seen = []
    real = llm_backend.turn_stats

    def spy(reqs):
        seen.append(reqs)
        return real(reqs)

    monkeypatch.setattr(llm_backend, 'turn_stats', spy)
    ctx2 = _ctx(sim, flush=False)  # same files on disk: a second flush would rewrite them
    snap = collect.build_snapshot(ctx2)
    delta, new = ev() - lines0, len(set(hra_lib.FOLD_STATS['by_key']) - keys0)
    assert delta == 0 and new == 0, (delta, new)
    assert snap['llm']['turns']['turns'] == 4
    assert len(seen) == 1 and seen[0] is collect.cost_reqs(ctx2)[0]  # the list cost_reqs(ctx) returned, no second build
    print(f'\nFOLD-REUSE events_lines_delta={delta} new_keys={new}')


def test_turns_cost():
    n = 50000
    rows = [_req('p%d' % (i % 7), None if i % 11 == 0 else ('MAIN' if i % 3 else 'a%d' % (i % 5)), 3, 40, 1000, 10)
            for i in range(n)]
    t0 = time.perf_counter()
    t = llm_backend.turn_stats(rows)
    ms = (time.perf_counter() - t0) * 1000
    assert t['turns'] + t['outside']['turns'] == n
    assert ms < 250, f'turn_stats over {n} reqs took {ms:.1f} ms (RA-6 bound 250)'
    print(f'\nTURNS-COST reqs={n} ms={ms:.0f}')


def test_turns_hybrid_split():
    """C-HYB-TURNS (R8, RT-13): asymmetric sides. local `L` = MAIN + 2 sub (3 turns), cloud = 1 sub on `C` + 1 model-less
    (2 turns), distinct in/out per side, plus an outside pid on `L` (in neither side)."""
    def req(pid, agent, model, inp, out, cr, cc):
        return hra_lib.Req(0.0, pid, 0.0, inp, out, cr, cc, model, 1000, None, agent)

    rows = [
        req('p', 'MAIN', 'L', 1, 10, 100, 5), req('p', 'a1', 'L', 2, 20, 200, 0), req('p', 'a1', 'L', 3, 30, 300, 7),
        req('p', 'a2', 'C', 4, 40, 400, 1), req('p', 'a3', None, 5, 50, 500, 2),
        req('rep', None, 'L', 1000, 900, 800, 700),   # pid `rep` carries no attributed request: outside the run cut
    ]
    t = llm_backend.turn_stats(rows, local_model='L')
    bb = t['by_backend']
    assert bb['local'] == {'turns': 3, 'in_tokens': 106 + 202 + 310, 'out_tokens': 60}
    assert bb['cloud'] == {'turns': 2, 'in_tokens': 405 + 507, 'out_tokens': 90}   # the model-less request is cloud
    for k in ('turns', 'in_tokens', 'out_tokens'):
        assert bb['cloud'][k] + bb['local'][k] == t[k], k
    assert (t['turns'], t['in_tokens'], t['out_tokens']) == (5, 618 + 912, 150)
    assert t['outside'] == {'turns': 1, 'in_tokens': 2500, 'out_tokens': 900}   # in neither side
    for plain in (llm_backend.turn_stats(rows), llm_backend.turn_stats(rows, local_model=None)):
        assert plain['by_backend'] is None
        assert {k: v for k, v in plain.items() if k != 'by_backend'} == {k: v for k, v in t.items() if k != 'by_backend'}
