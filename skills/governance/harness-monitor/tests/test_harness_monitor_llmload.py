# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""llm_backend server side: parse_metrics, server_load (task 11-06-harness-monitor-local-llm WP1a2, V01).

Injected opener, no socket and no process (smoke tier, not heavy).
"""
import io
import socket
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
if str(HM) not in sys.path:
    sys.path.insert(0, str(HM))
import llm_backend  # noqa: E402

FIXTURE = HERE / 'fixtures' / 'vllm_metrics.txt'
BASE = 'http://srv.invalid:8000'


class _Resp:
    def __init__(self, body):
        self._b = body if isinstance(body, bytes) else body.encode('utf-8')

    def read(self, n=-1):
        return self._b if n is None or n < 0 else self._b[:n]

    def close(self):
        pass


class _Opener:
    """Records every open() call; `result` is a body (str / bytes) or an exception to raise."""

    def __init__(self, result):
        self.result = result
        self.calls = []

    def open(self, url, timeout=None):
        self.calls.append((url, timeout))
        if isinstance(self.result, BaseException):
            raise self.result
        return _Resp(self.result)


def _metrics(total, run=1, wait=0, kv=0.5):
    return ('# TYPE vllm:num_requests_running gauge\n'
            'vllm:num_requests_running{engine="0"} %s\n'
            'vllm:num_requests_waiting{engine="0"} %s\n'
            'vllm:kv_cache_usage_perc{engine="0"} %s\n'
            'vllm:generation_tokens_total{engine="0"} %s\n' % (run, wait, kv, total))


def test_llm_parse_metrics_vllm_fixture():
    m = llm_backend.parse_metrics(FIXTURE.read_text(encoding='utf-8'))
    assert m == {'running': 3, 'waiting': 1, 'kv_pct': 37.0, 'gen_total': 2236.0}
    # a text with only the legacy gauge gives the same kv_pct
    legacy = 'vllm:gpu_cache_usage_perc{engine="0"} 0.37\nvllm:gpu_cache_usage_perc{engine="1"} 0.12\n'
    m2 = llm_backend.parse_metrics(legacy)
    assert m2['kv_pct'] == 37.0
    assert m2['running'] is None and m2['waiting'] is None and m2['gen_total'] is None
    # the by_reason series must not be added into `waiting`
    assert llm_backend.parse_metrics('vllm:num_requests_waiting_by_reason{reason="capacity"} 5\n'
                                     'vllm:num_requests_waiting{engine="0"} 2\n')['waiting'] == 2


def test_llm_parse_metrics_non_vllm_none():
    assert llm_backend.parse_metrics('<html><body>404 Not Found</body></html>') is None
    assert llm_backend.parse_metrics('# HELP x y\nprocess_cpu_seconds_total 68.37\n') is None
    assert llm_backend.parse_metrics('') is None
    assert llm_backend.parse_metrics(None) is None


def test_llm_server_load_ok_and_gen_tps_delta():
    memo = {}
    first = llm_backend.server_load(BASE, 100.0, memo=memo, opener=_Opener(_metrics(1000)))
    assert first['state'] == 'ok' and first['reason'] is None
    assert first['url'] == BASE + '/metrics' and first['sampled_at'] == 100.0
    assert first['running'] == 1 and first['waiting'] == 0 and first['kv_pct'] == 50.0
    assert first['gen_tps'] is None
    assert isinstance(first['elapsed_ms'], int) and first['elapsed_ms'] >= 0
    second = llm_backend.server_load(BASE + '/', 102.0, memo=memo, opener=_Opener(_metrics(1600)))
    assert second['state'] == 'ok' and second['gen_tps'] == 300.0
    assert isinstance(second['elapsed_ms'], int) and second['elapsed_ms'] >= 0
    # counter decrease (server restart) -> None, and the memo restarts from the new value
    third = llm_backend.server_load(BASE, 104.0, memo=memo, opener=_Opener(_metrics(50)))
    assert third['state'] == 'ok' and third['gen_tps'] is None
    fourth = llm_backend.server_load(BASE, 105.0, memo=memo, opener=_Opener(_metrics(150)))
    assert fourth['gen_tps'] == 100.0
    # dt <= 0 -> None
    assert llm_backend.server_load(BASE, 105.0, memo=memo, opener=_Opener(_metrics(250)))['gen_tps'] is None


def test_llm_server_load_unavailable_reasons():
    cases = [
        (ConnectionRefusedError(10061, 'refused'), lambda r: r.startswith('unreachable:')),
        (urllib.error.URLError(ConnectionRefusedError(10061, 'refused')), lambda r: r.startswith('unreachable:')),
        (socket.timeout('timed out'), lambda r: r == 'timeout after 3.0s'),
        (urllib.error.URLError(socket.timeout('timed out')), lambda r: r == 'timeout after 3.0s'),
        (urllib.error.HTTPError(BASE + '/metrics', 500, 'boom', {}, io.BytesIO(b'')), lambda r: r == 'HTTP 500'),
        ('<html><body>not metrics</body></html>', lambda r: r == 'not a vLLM /metrics endpoint'),
    ]
    for result, ok in cases:
        op = _Opener(result)
        out = llm_backend.server_load(BASE, 10.0, memo={}, opener=op)
        assert out['state'] == 'unavailable', result
        assert ok(out['reason']), (result, out['reason'])
        assert out['running'] is None and out['waiting'] is None and out['kv_pct'] is None and out['gen_tps'] is None
        assert isinstance(out['elapsed_ms'], int) and out['elapsed_ms'] >= 0
        assert out['url'] == BASE + '/metrics' and out['sampled_at'] == 10.0
        assert op.calls == [(BASE + '/metrics', llm_backend.METRICS_TIMEOUT_S)]
    assert llm_backend.METRICS_TIMEOUT_S == 3.0


def test_llm_server_load_direct_opener(monkeypatch):
    seen = {}

    def fake_build_opener(*handlers):
        seen['handlers'] = handlers
        return _Opener(_metrics(10))

    monkeypatch.setattr(urllib.request, 'build_opener', fake_build_opener)
    out = llm_backend.server_load(BASE, 1.0, memo={})
    assert out['state'] == 'ok'
    proxy = [h for h in seen['handlers'] if isinstance(h, urllib.request.ProxyHandler)]
    assert len(proxy) == 1 and proxy[0].proxies == {}
