# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""LLM backend facts for the harness monitor: which backend served the run and how fast it was.

Pure stdlib, no IO, no import of `collect` (the collector imports this module).
R6: this module names no model, host or port. Every value comes from the run's `run_config.json`
(`llm_backend`, `local_model`, `local_server`) or from the telemetry requests (`hra_lib.Req`).

- `backend_info(rc, reqs, aux=())` -> backend identity (C-BACKEND).
- `request_stats(reqs, type_of, local_model=None)` -> request / token / latency / decode tok/s stats (C-STATS).
- `parse_metrics(text)`            -> vLLM Prometheus text -> running / waiting / kv_pct / gen_total (C-METRICS).
- `server_load(base_url, now, ...)` -> one bounded poll of `<base_url>/metrics`, never raises (C-LOAD).
"""
import math
import socket
import time
import urllib.error
import urllib.request
from collections import Counter
from urllib.parse import urlparse


def _dict(v):
    return v if isinstance(v, dict) else {}


def _str(v):
    return v if isinstance(v, str) and v else None


def _most_common_model(reqs, aux, exclude=None):
    c = Counter(r.model for r in reqs if r.model and r.qs not in aux and r.model != exclude)
    return c.most_common(1)[0][0] if c else None  # ties: first seen (insertion order)


def hybrid_local_id(rc):
    """The local model id of a hybrid run (the id the producer router compares, DA-1); None for any other run."""
    rc = _dict(rc)
    if rc.get('llm_backend') != 'hybrid':
        return None
    return _str(_dict(rc.get('local_server')).get('model')) or _str(rc.get('local_model'))


def backend_info(rc, reqs, aux=()):
    rc = _dict(rc)
    kind = rc.get('llm_backend') if rc.get('llm_backend') in ('local', 'hybrid') else 'cloud'
    local = kind != 'cloud'
    srv = _dict(rc.get('local_server'))
    key = _str(rc.get('local_model'))
    seen = _most_common_model(reqs or (), aux)
    cloud_model = cloud_alias = lat = None
    if kind == 'hybrid':
        model = hybrid_local_id(rc)   # the id the producer router compares (DA-1)
        cloud_model = _most_common_model(reqs or (), aux, exclude=model)
        cloud_alias = _str(rc.get('model'))
        lat = rc.get('local_agent_types')
        lat = list(lat) if isinstance(lat, list) and all(isinstance(t, str) for t in lat) else None
        base_url = _str(srv.get('base_url'))
        base_url = base_url.rstrip('/') if base_url else None
    elif local:
        model = _str(srv.get('model')) or seen or key
        base_url = _str(srv.get('base_url'))
        base_url = base_url.rstrip('/') if base_url else None
    else:
        model = seen or _str(rc.get('model'))
        base_url = None
    host = None
    if base_url:
        try:
            host = urlparse(base_url).netloc or None
        except ValueError:
            host = None
    ctx = srv.get('context_tokens')
    return {
        'kind': kind,
        'source': 'run_config' if 'llm_backend' in rc else None,
        'key': key,
        'model': model,
        'base_url': base_url if local else None,
        'host': host if local else None,
        'context_tokens': ctx if isinstance(ctx, int) and not isinstance(ctx, bool) else None,
        'cloud_model': cloud_model,
        'cloud_alias': cloud_alias,
        'local_agent_types': lat,
    }


def _pct(vals, q):
    """Nearest-rank percentile of an unsorted list; None when empty."""
    if not vals:
        return None
    v = sorted(vals)
    return v[max(math.ceil(q * len(v)) - 1, 0)]


def _r1(x):
    return None if x is None else round(x, 1)


def _decode(rows, basis=None):
    """rows: Req list -> (basis, per-request tok/s list, run tok/s) over the decode set, ttft basis first.

    basis None: pick ttft when any row qualifies, else e2e. basis 'ttft' / 'e2e': evaluate only that basis."""
    ttft = [r for r in rows if r.out >= 2 and r.dur_ms > r.ttft_ms > 0] if basis in (None, 'ttft') else []
    if ttft:
        per = [(r.out - 1) / ((r.dur_ms - r.ttft_ms) / 1000) for r in ttft]
        secs = sum((r.dur_ms - r.ttft_ms) / 1000 for r in ttft)
        return 'ttft', per, sum(r.out - 1 for r in ttft) / secs
    e2e = [r for r in rows if r.out >= 1 and r.dur_ms > 0] if basis in (None, 'e2e') else []
    if e2e:
        per = [r.out / (r.dur_ms / 1000) for r in e2e]
        return 'e2e', per, sum(r.out for r in e2e) / sum(r.dur_ms / 1000 for r in e2e)
    return None, [], None


def _latency(rows):
    return [r.dur_ms for r in rows if r.dur_ms > 0]


def _summary(rows, basis=None):
    """Request / token / latency / decode figures of one Req list (one basis pick unless `basis` is given)."""
    b, per, run_tps = _decode(rows, basis)
    lat = _latency(rows)
    ttfts = [r.ttft_ms for r in rows if r.ttft_ms > 0]
    return {
        'n': len(rows),
        'out_tokens': sum(r.out for r in rows),
        'in_tokens': sum(r.inp + r.cr + r.cc for r in rows),
        'decode_basis': b,
        'decode_tps_p50': _r1(_pct(per, 0.5)),
        'decode_tps_run': _r1(run_tps),
        'ttft_p50_ms': _pct(ttfts, 0.5) if b == 'ttft' else None,
        'latency_p50_ms': _pct(lat, 0.5),
        'latency_p95_ms': _pct(lat, 0.95),
    }


def request_stats(reqs, type_of, local_model=None):
    """local_model: a str only for a hybrid run; a request is local iff its model equals it (DA-1), else cloud."""
    reqs = list(reqs or ())
    hybrid = isinstance(local_model, str)
    out = _summary(reqs)
    basis = out['decode_basis']

    def side(r):
        return ('local' if r.model == local_model else 'cloud') if hybrid else None

    groups = {}
    for r in reqs:
        groups.setdefault((type_of(r.agent), r.model or None), []).append(r)
    by_type = []
    for (typ, model), rows in groups.items():
        b, p, t = _decode(rows, basis) if basis else (None, [], None)   # the run's basis (plan C-STATS)
        tl = [r.ttft_ms for r in rows if r.ttft_ms > 0]
        l = _latency(rows)
        by_type.append({
            'type': typ,
            'model': model,
            'backend': side(rows[0]),
            'n': len(rows),
            'out_tokens': sum(r.out for r in rows),
            'decode_tps': _r1(t),
            'ttft_p50_ms': _pct(tl, 0.5) if b == 'ttft' else None,
            'latency_p50_ms': _pct(l, 0.5),
            'latency_p95_ms': _pct(l, 0.95),
        })
    by_type.sort(key=lambda x: (-x['n'], str(x['type']), str(x['model'])))
    by_backend = None
    if hybrid:
        by_backend = {}
        for name in ('cloud', 'local'):
            rows = [r for r in reqs if side(r) == name]
            cnt = Counter(type_of(r.agent) for r in rows)
            types = sorted(cnt, key=lambda t: (-cnt[t], str(t)))
            by_backend[name] = dict(_summary(rows), types=types)
    out['by_type'] = by_type
    out['by_backend'] = by_backend
    return out


def turn_stats(reqs, local_model=None):
    """API turns and token totals of a Req list, split main / sub / other (plan C-TURNS). One pass, no I/O.

    One turn = one request. main = agent 'MAIN', sub = any other attributed agent id, other = agent None. Input =
    inp + cr + cc. Run cut: when some request is attributed, a request on a pid that carries no attributed request
    goes to `outside` only (the rule of collect._cost_reqs local mode); every other key excludes it.
    `by_backend`: null unless `local_model` is a str (hybrid run); else cloud / local {turns, in_tokens, out_tokens}
    over the same run cut, a request is local iff its model equals `local_model` (DA-1), else cloud."""
    reqs = reqs if isinstance(reqs, (list, tuple)) else list(reqs or ())
    pids = {r.pid for r in reqs if r.agent is not None}
    g = {k: {'turns': 0, 'in_tokens': 0, 'out_tokens': 0} for k in ('main', 'sub', 'other', 'outside')}
    hybrid = isinstance(local_model, str)
    sides = {k: {'turns': 0, 'in_tokens': 0, 'out_tokens': 0} for k in ('cloud', 'local')} if hybrid else None
    inp = cr = cc = 0
    for r in reqs:
        if pids and r.pid not in pids:
            k = 'outside'
        else:
            k = 'other' if r.agent is None else 'main' if r.agent == 'MAIN' else 'sub'
            inp += r.inp
            cr += r.cr
            cc += r.cc
            if hybrid:
                s = sides['local' if r.model == local_model else 'cloud']
                s['turns'] += 1
                s['in_tokens'] += r.inp + r.cr + r.cc
                s['out_tokens'] += r.out
        d = g[k]
        d['turns'] += 1
        d['in_tokens'] += r.inp + r.cr + r.cc
        d['out_tokens'] += r.out
    inside = [g['main'], g['sub'], g['other']]
    return {
        'turns': sum(d['turns'] for d in inside),
        'in_tokens': inp + cr + cc,
        'out_tokens': sum(d['out_tokens'] for d in inside),
        'uncached_in': inp,
        'cache_read': cr,
        'cache_write': cc,
        **g,
        'by_backend': sides,
    }


METRICS_TIMEOUT_S = 3.0  # latency budget of one /metrics poll; on expiry the sample is 'unavailable' (plan §Bounds)
_MAX_BODY = 4 * 1024 * 1024
_PREV = {}  # url -> (sampled_at, generation_tokens_total) of the last ok sample


def _sample(line):
    """One Prometheus sample line -> (name, float value) or None."""
    line = line.strip()
    if not line or line.startswith('#'):
        return None
    brace = line.find('{')
    if brace >= 0:
        end = line.rfind('}')
        if end < brace:
            return None
        name, rest = line[:brace], line[end + 1:]
    else:
        parts = line.split(None, 1)
        if len(parts) < 2:
            return None
        name, rest = parts
    toks = rest.split()
    if not toks:
        return None
    try:
        return name.strip(), float(toks[0])
    except ValueError:
        return None


def parse_metrics(text):
    """vLLM Prometheus text -> {running, waiting, kv_pct, gen_total}; None when no `vllm:` sample is present."""
    sums = {}
    kv = {'vllm:kv_cache_usage_perc': [], 'vllm:gpu_cache_usage_perc': []}
    found = False
    for line in (text or '').splitlines():
        smp = _sample(line)
        if smp is None:
            continue
        name, val = smp
        if not name.startswith('vllm:'):
            continue
        found = True
        if name in kv:
            kv[name].append(val)
        elif name in ('vllm:num_requests_running', 'vllm:num_requests_waiting', 'vllm:generation_tokens_total'):
            sums[name] = sums.get(name, 0.0) + val
    if not found:
        return None
    kvs = kv['vllm:kv_cache_usage_perc'] or kv['vllm:gpu_cache_usage_perc']
    run = sums.get('vllm:num_requests_running')
    wait = sums.get('vllm:num_requests_waiting')
    return {
        'running': None if run is None else int(run),
        'waiting': None if wait is None else int(wait),
        'kv_pct': round(100 * max(kvs), 1) if kvs else None,
        'gen_total': sums.get('vllm:generation_tokens_total'),
    }


def _is_timeout(exc):
    return isinstance(exc, (socket.timeout, TimeoutError)) or (
        isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, (socket.timeout, TimeoutError)))


def server_load(base_url, now, memo=None, timeout_s=METRICS_TIMEOUT_S, opener=None):
    """One poll of `<base_url>/metrics`. Never raises; `elapsed_ms` is the wall ms of the poll on every path."""
    t0 = time.monotonic()
    url = (base_url or '').rstrip('/') + '/metrics'
    memo = _PREV if memo is None else memo
    out = {'state': 'unavailable', 'reason': None, 'url': url, 'sampled_at': now, 'elapsed_ms': 0,
           'running': None, 'waiting': None, 'kv_pct': None, 'gen_tps': None}
    try:
        try:
            if opener is None:
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            resp = opener.open(url, timeout=timeout_s)
            try:
                body = resp.read(_MAX_BODY)
            finally:
                close = getattr(resp, 'close', None)
                if close:
                    close()
            text = body.decode('utf-8', errors='replace') if isinstance(body, (bytes, bytearray)) else str(body)
            m = parse_metrics(text)
        except urllib.error.HTTPError as e:
            out['reason'] = 'HTTP %s' % e.code
            m = None
        except Exception as e:  # noqa: BLE001 - the poll must never raise
            if _is_timeout(e):
                out['reason'] = 'timeout after %ss' % timeout_s
            else:
                why = getattr(e, 'reason', None) or e
                out['reason'] = 'unreachable: %s' % (str(why).strip() or type(why).__name__)
            m = None
        if m is not None:
            total = m['gen_total']
            prev = memo.get(url)
            tps = None
            if total is not None:
                if prev is not None and now - prev[0] > 0 and total >= prev[1]:
                    tps = round((total - prev[1]) / (now - prev[0]), 1)
                memo[url] = (now, total)
            out.update(state='ok', reason=None, running=m['running'], waiting=m['waiting'],
                       kv_pct=m['kv_pct'], gen_tps=tps)
        elif out['reason'] is None:
            out['reason'] = 'not a vLLM /metrics endpoint'
    except Exception as e:  # noqa: BLE001 - last resort, e.g. a bad `now` or memo
        out.update(state='unavailable', reason='unreachable: %s' % e)
    out['elapsed_ms'] = int((time.monotonic() - t0) * 1000)
    return out
