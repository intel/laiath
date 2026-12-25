# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""collect llm_section tests (task 11-06-harness-monitor-local-llm WP1b, V01): the snapshot key `llm` (plan C-LLM, C-RC).

Runs harness_sim llm_local / llm_cloud / llm_legacy through collect.build_snapshot (git via flow_verify, so this module
is in conftest.HEAVY_MODULES). `llm_backend.server_load` is stubbed with monkeypatch in every test: no socket is opened.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
sys.path.insert(0, str(HM))
sys.path.insert(0, str(HERE))
import collect  # noqa: E402
import harness_sim  # noqa: E402
import llm_backend  # noqa: E402

BASE_URL = 'http://h.example:8123'
STUB_OK = {'state': 'ok', 'reason': None, 'url': BASE_URL + '/metrics', 'sampled_at': 1.0, 'elapsed_ms': 3,
           'running': 2, 'waiting': 1, 'kv_pct': 12.5, 'gen_tps': 40.0}


class _Stub:
    """server_load stand-in: records every call, returns STUB_OK (or raises when `boom`)."""

    def __init__(self, boom=False):
        self.calls = []
        self.boom = boom

    def __call__(self, base_url, now, *a, **kw):
        self.calls.append(base_url)
        if self.boom:
            raise AssertionError('server_load must not be called')
        return dict(STUB_OK)


def _ctx(sim):
    sim.flush()
    import server
    ctx = collect.load_ctx(server.parse_args(['--once', '--out', str(sim.root / 'out'), *sim.args()]))
    assert ctx.mode == 'live'
    return ctx


def _api_requests(sim):
    return sum(1 for e in sim.events if e['event'] == 'api_request')


def test_llm_section_local_snapshot(tmp_path, monkeypatch):
    stub = _Stub()
    monkeypatch.setattr(llm_backend, 'server_load', stub)
    sim = harness_sim.llm_local(tmp_path, BASE_URL)
    snap = collect.build_snapshot(_ctx(sim))
    llm = snap['llm']
    b = llm['backend']
    assert (b['kind'], b['source'], b['model']) == ('local', 'run_config', 'Served-Model-X')
    assert b['host'] == 'h.example:8123' and b['base_url'] == BASE_URL and b['context_tokens'] == 65536
    req = llm['requests']
    assert req['n'] == _api_requests(sim) == 4
    assert req['out_tokens'] == 670 and req['decode_basis'] == 'ttft'
    assert len(req['by_type']) == 2 and sorted(r['n'] for r in req['by_type']) == [2, 2]
    assert llm['cost_estimate'] is True
    assert llm['server'] == STUB_OK and stub.calls == [BASE_URL]  # one poll of the recorded base_url
    assert not [w for w in snap['warnings'] if w.startswith('llm')]


def test_llm_section_cloud_makes_no_request(tmp_path, monkeypatch):
    stub = _Stub(boom=True)
    monkeypatch.setattr(llm_backend, 'server_load', stub)
    for name, build in (('cloud', harness_sim.llm_cloud), ('legacy', harness_sim.llm_legacy)):
        snap = collect.build_snapshot(_ctx(build(tmp_path / name)))
        llm = snap['llm']
        assert llm['backend']['kind'] == 'cloud', name
        assert llm['server'] is None and llm['cost_estimate'] is False, name
        assert llm['requests']['n'] == 4, name
        assert not [w for w in snap['warnings'] if w.startswith('llm')], name
    assert stub.calls == []


def test_llm_section_legacy_run_config(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_backend, 'server_load', _Stub(boom=True))
    snap = collect.build_snapshot(_ctx(harness_sim.llm_legacy(tmp_path)))
    b = snap['llm']['backend']
    assert b['source'] is None and b['kind'] == 'cloud'
    assert b['model'] == 'claude-sonnet-sim' and b['host'] is None
    assert not [w for w in snap['warnings'] if w.startswith('llm')]


def test_llm_section_dump_and_missing_url(tmp_path, monkeypatch):
    stub = _Stub(boom=True)
    monkeypatch.setattr(llm_backend, 'server_load', stub)
    ctx = _ctx(harness_sim.llm_local(tmp_path / 'dump', BASE_URL))
    ctx.mode = 'dump'
    assert collect.llm_section(ctx)['server'] == {'state': 'not-polled', 'reason': 'dump mode'}
    sim = harness_sim.llm_local(tmp_path / 'nourl', BASE_URL)
    del sim.run_config['local_server']['base_url']
    sec = collect.llm_section(_ctx(sim))
    assert sec['backend']['kind'] == 'local' and sec['backend']['base_url'] is None
    assert sec['server'] == {'state': 'unavailable', 'reason': 'no local_server.base_url in run_config.json'}
    assert sec['cost_estimate'] is True
    assert stub.calls == []


def test_llm_section_hybrid_snapshot(tmp_path, monkeypatch):
    stub = _Stub()
    monkeypatch.setattr(llm_backend, 'server_load', stub)
    sim = harness_sim.llm_hybrid(tmp_path / 'tel', BASE_URL)
    snap = collect.build_snapshot(_ctx(sim))
    llm = snap['llm']
    b = llm['backend']
    assert (b['kind'], b['source'], b['model']) == ('hybrid', 'run_config', 'Served-Model-X')
    assert b['cloud_model'] == 'claude-opus-sim' and b['cloud_alias'] == 'cloud-alias-sim'
    assert b['local_agent_types'] == ['runner'] and b['host'] == 'h.example:8123' and b['base_url'] == BASE_URL
    req = llm['requests']
    assert req['n'] == _api_requests(sim) == 10
    assert (req['by_backend']['cloud']['n'], req['by_backend']['local']['n']) == (5, 5)
    runner_rows = [r for r in req['by_type'] if r['type'] == 'runner']
    assert sorted((r['backend'], r['model']) for r in runner_rows) == [
        ('cloud', 'claude-sonnet-sim'), ('local', 'Served-Model-X')]
    assert llm['server'] == STUB_OK and stub.calls == [BASE_URL]
    assert llm['cost_estimate'] is False
    assert not [w for w in snap['warnings'] if w.startswith('llm')]
    # RT-5: no telemetry -> no requests, the server is still polled, cloud_model unknown
    stub2 = _Stub()
    monkeypatch.setattr(llm_backend, 'server_load', stub2)
    sim2 = harness_sim.llm_hybrid(tmp_path / 'notel', BASE_URL)
    sim2.telemetry = False
    sec = collect.llm_section(_ctx(sim2))
    assert sec['requests'] is None and sec['backend']['kind'] == 'hybrid' and sec['backend']['cloud_model'] is None
    assert sec['server'] == STUB_OK and stub2.calls == [BASE_URL]


def test_llm_header_hybrid_keeps_cost_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_backend, 'server_load', _Stub())
    sim = harness_sim.llm_hybrid(tmp_path, BASE_URL)  # harness_sim passes --cost-limit 50 and --timeout-h 2
    snap = collect.build_snapshot(_ctx(sim))
    assert snap['header']['cost_limit_usd'] == 50.0 and snap['header']['timeout_h'] == 2.0
    assert snap['llm']['cost_estimate'] is False


def test_llm_header_cost_unchanged_local(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_backend, 'server_load', _Stub())
    hl = collect.build_snapshot(_ctx(harness_sim.llm_local(tmp_path / 'local', BASE_URL)))['header']
    plain = harness_sim.llm_local(tmp_path / 'plain', BASE_URL)
    del plain.run_config['llm_backend']
    hp = collect.build_snapshot(_ctx(plain))['header']
    assert hl['cost_source'] == hp['cost_source'] == 'telemetry'
    for k in ('cost_usd', 'cost_source', 'cost_usd_incl_aux'):  # cost_limit_usd differs on purpose (R12)
        assert hl[k] == hp[k], k


def test_llm_header_local_no_cost_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_backend, 'server_load', _Stub())
    sim = harness_sim.llm_local(tmp_path / 'arg', BASE_URL)  # harness_sim passes --cost-limit 50 and --timeout-h 2
    assert sim.cost_limit == '50'
    h = collect.build_snapshot(_ctx(sim))['header']
    assert h['cost_limit_usd'] is None and h['timeout_h'] == 2.0
    sim = harness_sim.llm_local(tmp_path / 'meta', BASE_URL)
    sim.cost_limit = '0'  # no --cost-limit arg: the limit would come from resolve_meta.json
    sim.finish_meta(cost_limit_usd=500)
    h = collect.build_snapshot(_ctx(sim))['header']
    assert h['cost_limit_usd'] is None and h['timeout_h'] == 2.0


def test_llm_header_cloud_keeps_cost_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_backend, 'server_load', _Stub(boom=True))
    h = collect.build_snapshot(_ctx(harness_sim.llm_cloud(tmp_path)))['header']
    assert h['cost_limit_usd'] == 50.0 and h['timeout_h'] == 2.0


def test_llm_header_no_run_config_keeps_cost_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_backend, 'server_load', _Stub(boom=True))
    sim = harness_sim.llm_cloud(tmp_path)
    sim.run_config = None  # flush writes no run_config.json: _run_config(ctx) is None (RT-22)
    h = collect.build_snapshot(_ctx(sim))['header']
    assert not (sim.art / 'run_config.json').exists() and h['cost_limit_usd'] == 50.0


def test_llm_sections_last_and_default(tmp_path, monkeypatch):
    keys = [k for k, _ in collect.SECTIONS]
    assert keys[-1] == 'llm' and keys.count('llm') == 1
    assert keys[3:5] == ['scope', 'machine_facts']
    monkeypatch.setattr(llm_backend, 'server_load', _Stub())
    ctx = _ctx(harness_sim.llm_local(tmp_path, BASE_URL))

    def boom(c):
        raise RuntimeError('llm boom')

    monkeypatch.setattr(collect, 'SECTIONS', [('llm', boom)])
    snap = collect.build_snapshot(ctx)
    assert snap['llm'] == collect.DEFAULTS['llm'](ctx)
    assert snap['llm'] == dict(backend=llm_backend.backend_info(None, []), requests=None, server=None,
                               cost_estimate=False, turns=None)  # WP4 (C-TURNS): DEFAULTS gains turns=None
    bad = [w for w in snap['warnings'] if w.startswith('llm:')]
    assert len(bad) == 1 and 'llm boom' in bad[0]


def test_llm_header_hybrid_cost_cloud_only(tmp_path, monkeypatch):
    """C-HYB-LID / C-HYB-COST / C-HYB-TURNS (R7-R9): hybrid header cost counts cloud-model requests only (RT-12, RT-14).
    llm_hybrid(cloud_cost=0.2): cloud 5 x 0.2 = 1.00, local 5 x 0.6 = 3.00, all requests 4.00."""
    monkeypatch.setattr(llm_backend, 'server_load', _Stub())
    sim = harness_sim.llm_hybrid(tmp_path / 'fold', BASE_URL, cloud_cost=0.2)
    runners = sorted(p.stem[len('agent-'):] for p in sim.sub.glob('agent-*runn.jsonl'))
    plans = sorted(p.stem[len('agent-'):] for p in sim.sub.glob('agent-*plan.jsonl'))
    aid_local, aid_cloud = runners[0], plans[0]   # runners 1..5 are the local ones (sim order), plans are cloud
    sim.subtask(1, owner='runner', agent_ids=[aid_local])
    sim.subtask(2, owner='plan', agent_ids=[aid_cloud])
    assert round(sum(e['attributes']['cost_usd'] for e in sim.events if e['event'] == 'api_request'), 2) == 4.0
    snap = collect.build_snapshot(_ctx(sim))
    h = snap['header']
    assert h['cost_source'] == 'telemetry'
    assert round(h['cost_usd'], 2) == round(h['cost_usd_incl_aux'], 2) == 1.0 and round(h['cost_usd'], 2) != 3.0
    assert h['cost_limit_usd'] == 50.0
    by = {r['id']: r for r in snap['subtasks']['rows']}
    assert by['t1']['cost_usd'] == 0.0 and by['t2']['cost_usd'] == 0.2, (by['t1'], by['t2'])
    bb = snap['llm']['turns']['by_backend']
    assert (bb['cloud']['turns'], bb['local']['turns']) == (5, 5)
    assert (bb['cloud']['in_tokens'], bb['local']['in_tokens']) == (5500, 5500)
    assert (bb['cloud']['out_tokens'], bb['local']['out_tokens']) == (530, 600)
    # req-sum path (no session fold)
    with monkeypatch.context() as m:
        m.setattr(collect, '_session_cost', lambda *a, **k: None)
        h2 = collect.build_snapshot(_ctx(sim))['header']
    assert round(h2['cost_usd'], 2) == round(h2['cost_usd_incl_aux'], 2) == 1.0 and round(h2['cost_usd'], 2) != 3.0
    # model-less request keeps its cost; run.reqs of the local side is not mutated
    ctx = _ctx(harness_sim.llm_hybrid(tmp_path / 'noid', BASE_URL, cloud_cost=0.2))
    import hra_lib
    n_before = len(ctx.run.reqs)
    ctx.run.reqs.append(hra_lib.Req(1.0, 'px', 0.7, 1, 1, 0, 0, None, 1000, None, 'MAIN'))
    rows, src, _ = collect._cost_reqs(ctx)
    assert src == 'telemetry' and len(rows) == n_before + 1
    assert [r.cost for r in rows if r.model is None] == [0.7]
    assert {r.cost for r in rows if r.model == 'Served-Model-X'} == {0.0}
    assert {r.cost for r in ctx.run.reqs if r.model == 'Served-Model-X'} == {0.6}
    # estimate path (no telemetry): the local model is counted at 0 and is not unpriced
    est = harness_sim.llm_hybrid(tmp_path / 'est', BASE_URL, transcript_models=True)
    est.telemetry = False
    ectx = _ctx(est)
    reqs, src, unpriced = collect.cost_reqs(ectx)
    assert src == 'estimate' and 'Served-Model-X' not in unpriced
    local_rows = [r for r in reqs if r.model == 'Served-Model-X']
    assert len(local_rows) == 5 and all(r.cost == 0.0 for r in local_rows)
    others = sum(r.cost for r in reqs if r.model != 'Served-Model-X')
    assert others > 0
    esnap = collect.build_snapshot(_ctx(est))
    assert esnap['header']['cost_source'] == 'estimate' and esnap['header']['cost_usd'] == round(others, 4)
    assert esnap['llm']['turns']['by_backend']['local']['turns'] == 5
    # cloud and local runs: all-request sum, no split
    for name, mk in (('cloud', lambda r: harness_sim.llm_cloud(r)), ('local', lambda r: harness_sim.llm_local(r, BASE_URL))):
        sim_c = mk(tmp_path / name)
        total = round(sum(e['attributes']['cost_usd'] for e in sim_c.events if e['event'] == 'api_request'), 4)
        sc = collect.build_snapshot(_ctx(sim_c))
        assert sc['header']['cost_usd_incl_aux'] == total, name
        assert sc['llm']['turns']['by_backend'] is None, name
