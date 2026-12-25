# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""llm_backend unit tests: backend_info, request_stats, Req.ttft_ms (task 11-06-harness-monitor-local-llm WP1a1, V01).

Pure functions, no socket and no process (smoke tier).
"""
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
HRA = HERE.parents[1] / 'harness-run-analysis' / 'scripts'
for _p in (str(HM), str(HRA)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import hra_lib  # noqa: E402
import llm_backend  # noqa: E402

AUX = ('generate_session_title',)


def _req(out, dur, ttft=0, inp=0, cr=0, cc=0, model='Served-Model-X', qs=None, agent=None):
    return hra_lib.Req(t=0.0, pid=None, cost=0.0, inp=inp, out=out, cr=cr, cc=cc, model=model,
                       dur_ms=dur, qs=qs, agent=agent, ttft_ms=ttft)


def _type_of(aid):
    return {'a1': 'main', 'a2': 'main', 'b1': 'review'}.get(aid, 'compaction/other')


def test_llm_backend_info_local_cloud_legacy():
    rc = {'llm_backend': 'local', 'local_model': 'm-key',
          'local_server': {'base_url': 'http://h.example:8123/', 'model': 'Served-Model-X', 'context_tokens': 65536}}
    b = llm_backend.backend_info(rc, [_req(1, 1, model='other')])
    assert b == {'kind': 'local', 'source': 'run_config', 'key': 'm-key', 'model': 'Served-Model-X',
                 'base_url': 'http://h.example:8123', 'host': 'h.example:8123', 'context_tokens': 65536,
                 'cloud_model': None, 'cloud_alias': None, 'local_agent_types': None}
    # local without local_server.model: most common request model, then key
    rc2 = {'llm_backend': 'local', 'local_model': 'm-key'}
    assert llm_backend.backend_info(rc2, [_req(1, 1, model='q'), _req(1, 1, model='q')])['model'] == 'q'
    assert llm_backend.backend_info(rc2, [])['model'] == 'm-key'
    assert llm_backend.backend_info(rc2, [])['host'] is None
    # cloud
    c = llm_backend.backend_info({'llm_backend': 'cloud', 'model': 'rc-model'}, [_req(1, 1, model='cloud-m')])
    assert (c['kind'], c['source'], c['model'], c['base_url'], c['host']) == ('cloud', 'run_config', 'cloud-m', None, None)
    assert llm_backend.backend_info({'llm_backend': 'cloud', 'model': 'rc-model'}, [])['model'] == 'rc-model'
    # legacy rc and None
    for legacy in ({'model': 'x'}, {}, None, 'junk', ['l']):
        b = llm_backend.backend_info(legacy, [])
        assert (b['kind'], b['source']) == ('cloud', None)
    # non-dict local_server never raises
    assert llm_backend.backend_info({'llm_backend': 'local', 'local_server': 'x'}, [])['model'] is None
    # aux rule: 5 aux haiku requests + 3 main requests -> the main model
    reqs = [_req(1, 1, model='haiku', qs='generate_session_title') for _ in range(5)] + \
           [_req(1, 1, model='main-m', qs='repl_main_thread') for _ in range(3)]
    assert llm_backend.backend_info({'llm_backend': 'cloud'}, reqs, AUX)['model'] == 'main-m'
    assert llm_backend.backend_info({'llm_backend': 'cloud'}, reqs)['model'] == 'haiku'
    assert llm_backend.backend_info({'llm_backend': 'local', 'local_model': 'k'}, reqs, AUX)['model'] == 'main-m'


def test_llm_request_stats_ttft_basis():
    reqs = [
        _req(101, 2000, 1000, inp=10, cr=5, cc=1, agent='a1'),   # 100 / 1.0 = 100.0
        _req(51, 1500, 500, inp=20, agent='a1'),                 # 50 / 1.0 = 50.0
        _req(201, 5000, 1000, inp=30, cc=4, agent='b1'),         # 200 / 4.0 = 50.0
        _req(1, 800, 0, inp=7, agent='zz'),                      # out < 2: no decode, counts in latency
    ]
    s = llm_backend.request_stats(reqs, _type_of)
    assert s['n'] == 4
    assert s['out_tokens'] == 101 + 51 + 201 + 1
    assert s['in_tokens'] == 16 + 20 + 34 + 7
    assert s['decode_basis'] == 'ttft'
    assert s['decode_tps_p50'] == 50.0                            # sorted [50, 50, 100], rank ceil(1.5) = 2
    assert s['decode_tps_run'] == round((100 + 50 + 200) / (1.0 + 1.0 + 4.0), 1)
    assert s['ttft_p50_ms'] == 1000                               # sorted [500, 1000, 1000]
    assert s['latency_p50_ms'] == 1500                            # sorted [800, 1500, 2000, 5000], rank 2
    assert s['latency_p95_ms'] == 5000
    assert sum(r['n'] for r in s['by_type']) == s['n']
    main = s['by_type'][0]
    assert (main['type'], main['n'], main['out_tokens']) == ('main', 2, 152)
    assert main['decode_tps'] == round((100 + 50) / 2.0, 1)
    assert main['ttft_p50_ms'] == 500 and main['latency_p50_ms'] == 1500 and main['latency_p95_ms'] == 2000


def test_llm_request_stats_e2e_fallback():
    reqs = [_req(100, 2000, 0, agent='a1'), _req(300, 3000, 0, agent='b1'), _req(0, 100, 0, agent='b1')]
    s = llm_backend.request_stats(reqs, _type_of)
    assert s['decode_basis'] == 'e2e'
    assert s['ttft_p50_ms'] is None
    assert s['decode_tps_p50'] == 50.0                            # per request [50.0, 100.0]: rank 1
    assert s['decode_tps_run'] == round(400 / 5.0, 1)
    assert all(r['ttft_p50_ms'] is None for r in s['by_type'])
    # nothing usable
    e = llm_backend.request_stats([_req(0, 0)], _type_of)
    assert e['decode_basis'] is None and e['decode_tps_p50'] is None and e['decode_tps_run'] is None
    assert e['latency_p50_ms'] is None and e['n'] == 1
    z = llm_backend.request_stats([], _type_of)
    assert z['n'] == 0 and z['by_type'] == [] and z['decode_basis'] is None


def test_llm_request_stats_by_type_same_basis():
    # run basis ttft: a type with no ttft-qualifying request gets no decode_tps (no e2e mixing)
    s = llm_backend.request_stats([_req(101, 2000, 1000, agent='a1'), _req(50, 1000, 0, agent='b1')], _type_of)
    assert s['decode_basis'] == 'ttft'
    rows = {r['type']: r for r in s['by_type']}
    assert rows['main']['decode_tps'] == 100.0
    assert rows['review']['decode_tps'] is None and rows['review']['ttft_p50_ms'] is None
    # all-e2e run: every row uses e2e
    e = llm_backend.request_stats([_req(100, 2000, 0, agent='a1'), _req(300, 3000, 0, agent='b1')], _type_of)
    assert e['decode_basis'] == 'e2e'
    rows = {r['type']: r for r in e['by_type']}
    assert rows['main']['decode_tps'] == 50.0 and rows['review']['decode_tps'] == 100.0
    # basis None: nothing usable, every row None
    z = llm_backend.request_stats([_req(0, 0, agent='a1')], _type_of)
    assert z['decode_basis'] is None and z['by_type'][0]['decode_tps'] is None


def test_llm_request_stats_by_type_order_and_percentiles():
    reqs = [_req(10, 100 * (i + 1), 10, agent='a1') for i in range(20)]       # type main, 20 requests
    reqs += [_req(10, 50, 10, agent='b1') for _ in range(3)]                  # type review, 3
    reqs += [_req(10, 50, 10, agent='zz') for _ in range(3)]                  # compaction/other, 3
    s = llm_backend.request_stats(reqs, _type_of)
    assert [r['type'] for r in s['by_type']] == ['main', 'compaction/other', 'review']   # n desc, then type asc
    assert [r['n'] for r in s['by_type']] == [20, 3, 3]
    main = s['by_type'][0]
    vals = sorted(100 * (i + 1) for i in range(20))
    assert main['latency_p95_ms'] == vals[18] == 1900                         # 19th sorted value
    assert main['latency_p50_ms'] == vals[math.ceil(0.5 * 20) - 1] == 1000
    assert s['latency_p95_ms'] == sorted(r.dur_ms for r in reqs)[math.ceil(0.95 * 26) - 1]


def test_llm_req_ttft_ms_from_api_request():
    def ev(**extra):
        a = {'event.timestamp': '2026-11-06T00:00:00Z', 'prompt.id': 'p1', 'cost_usd': 1.0, 'input_tokens': 100,
             'output_tokens': 10, 'cache_read_tokens': 0, 'cache_creation_tokens': 0, 'model': 'Served-Model-X',
             'duration_ms': 2000, 'session.id': 'S', 'query_source': 'x'}
        a.update(extra)
        return {'event': 'api_request', 'attributes': a}

    st = hra_lib._events_init()
    hra_lib._events_step(st, ev(ttft_ms=812), 0)
    hra_lib._events_step(st, ev(), 1)
    hra_lib._events_step(st, ev(ttft_ms=None), 2)
    hra_lib._events_step(st, ev(ttft_ms=0), 3)
    assert [r.ttft_ms for r in st['reqs']] == [812, 0, 0, 0]
    # the positional 12-arg constructor still builds, default ttft_ms 0
    r = hra_lib.Req(0.0, None, 0.0, 1, 2, 3, 4, 'm', 0, None, 'a', 'mid')
    assert r.ttft_ms == 0 and r.mid == 'mid'


def _hyb_type_of(aid):
    return {'r1': 'runner', 'p1': 'plan'}.get(aid, 'other')


def test_llm_backend_info_hybrid():
    rc = {'llm_backend': 'hybrid', 'model': 'alias-m', 'local_model': 'm-key', 'local_agent_types': ['runner'],
          'local_server': {'base_url': 'http://h.example:8123/', 'model': 'Served-Model-X', 'context_tokens': 65536}}
    # RT-1: the local model is the most common request model; two cloud models differ in count; aux is ignored
    reqs = [_req(1, 1, model='Served-Model-X') for _ in range(5)] + \
           [_req(1, 1, model='cloud-a') for _ in range(3)] + [_req(1, 1, model='cloud-b')] + \
           [_req(1, 1, model='haiku', qs='generate_session_title') for _ in range(9)]
    b = llm_backend.backend_info(rc, reqs, AUX)
    assert b == {'kind': 'hybrid', 'source': 'run_config', 'key': 'm-key', 'model': 'Served-Model-X',
                 'base_url': 'http://h.example:8123', 'host': 'h.example:8123', 'context_tokens': 65536,
                 'cloud_model': 'cloud-a', 'cloud_alias': 'alias-m', 'local_agent_types': ['runner']}
    # without the aux argument the 9 haiku requests win
    assert llm_backend.backend_info(rc, reqs)['cloud_model'] == 'haiku'
    # no cloud request -> null cloud_model; bad local_agent_types -> null
    rc_bad = dict(rc, local_agent_types=['runner', 3])
    only_local = llm_backend.backend_info(rc_bad, [_req(1, 1, model='Served-Model-X')], AUX)
    assert only_local['cloud_model'] is None and only_local['local_agent_types'] is None
    # no local_server: model = key, null base_url / host, every request counts as a cloud model
    nosrv = llm_backend.backend_info({'llm_backend': 'hybrid', 'model': 'alias-m', 'local_model': 'm-key'},
                                     [_req(1, 1, model='cloud-a')], AUX)
    assert (nosrv['model'], nosrv['base_url'], nosrv['host'], nosrv['cloud_model']) == ('m-key', None, None, 'cloud-a')
    # cloud / local keep the three keys null
    for rc2 in ({'llm_backend': 'cloud', 'model': 'x'}, {'llm_backend': 'local', 'local_model': 'k'}):
        b2 = llm_backend.backend_info(rc2, [])
        assert (b2['cloud_model'], b2['cloud_alias'], b2['local_agent_types']) == (None, None, None)


def test_llm_request_stats_hybrid_split():
    reqs = [
        _req(101, 2000, 1000, inp=10, agent='r1', model='L'),
        _req(51, 1500, 500, inp=20, agent='r1', model='L'),
        _req(201, 5000, 1000, inp=30, cr=4, agent='r1', model='cloud-m'),   # a runner on the cloud side (by model)
        _req(61, 2000, 500, inp=5, agent='p1', model='cloud-m'),
        _req(7, 700, 0, inp=3, agent='zz', model=None),                      # RT-4: model-less -> cloud
        _req(9, 800, 0, inp=2, agent='zz', model='haiku', qs='generate_session_title'),   # aux follows the model: cloud
    ]
    s = llm_backend.request_stats(reqs, _hyb_type_of, local_model='L')
    bb = s['by_backend']
    top = {k for k in s if k not in ('by_type', 'by_backend')}
    assert set(bb) == {'cloud', 'local'}
    for side in bb.values():
        assert set(side) == top | {'types'}
    assert (bb['local']['n'], bb['local']['out_tokens'], bb['local']['types']) == (2, 152, ['runner'])
    assert bb['cloud']['n'] == 4 and bb['cloud']['out_tokens'] == 201 + 61 + 7 + 9
    assert bb['cloud']['types'] == ['other', 'plan', 'runner']   # n desc (other 2, plan 1, runner 1), then name
    assert bb['cloud']['n'] + bb['local']['n'] == s['n'] == 6
    assert bb['cloud']['out_tokens'] + bb['local']['out_tokens'] == s['out_tokens']
    assert bb['cloud']['in_tokens'] + bb['local']['in_tokens'] == s['in_tokens']
    assert bb['local']['decode_basis'] == 'ttft' and bb['cloud']['decode_basis'] == 'ttft'
    assert sum(r['n'] for r in s['by_type']) == s['n']
    rows = {(r['type'], r['model']): r for r in s['by_type']}
    assert rows[('runner', 'L')]['backend'] == 'local' and rows[('runner', 'cloud-m')]['backend'] == 'cloud'
    assert rows[('plan', 'cloud-m')]['backend'] == 'cloud'
    assert rows[('other', None)]['backend'] == 'cloud'   # RT-4: model None stays cloud, by_type model None
    assert rows[('other', 'haiku')]['backend'] == 'cloud'
    # a side with no request
    e = llm_backend.request_stats([_req(5, 100, agent='r1', model='L')], _hyb_type_of, local_model='L')
    assert e['by_backend']['cloud']['n'] == 0 and e['by_backend']['cloud']['types'] == []
    # a non-hybrid call has no split
    assert llm_backend.request_stats(reqs, _hyb_type_of)['by_backend'] is None


def test_llm_request_stats_model_rows():
    reqs = [_req(10, 100, agent='a1', model='m1'), _req(10, 100, agent='a1', model='m1'),
            _req(10, 100, agent='a1', model='m2'), _req(10, 100, agent='a1', model=''),
            _req(10, 100, agent='b1', model='m1')]
    s = llm_backend.request_stats(reqs, _type_of)
    assert s['by_backend'] is None
    got = [(r['type'], r['model'], r['n'], r['backend']) for r in s['by_type']]
    assert got == [('main', 'm1', 2, None), ('main', None, 1, None), ('main', 'm2', 1, None),
                   ('review', 'm1', 1, None)]
    assert sum(r['n'] for r in s['by_type']) == s['n'] == 5
