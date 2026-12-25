# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""perf_live: freq panel data (state, skew, tail row, large file)."""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import perf_live  # noqa: E402

HEADER = 't,act,cur,reason_pl1,reason_thermal,temp_mC\n'


def _csv(task, rows, name='prefill_freq.csv', tail=''):
    d = task / 'runs' / 'box-job'
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    p.write_text(HEADER + ''.join(
        '%.4f,%s,%s,%s,%s,%s\n' % r for r in rows) + tail, encoding='utf-8')
    return p


def _rows(t_end, n=200, dt=0.5, act=2000, flag=0):
    return [(t_end - (n - 1 - i) * dt, act, act + 50, flag, 0, 55000) for i in range(n)]


def test_freq_fresh_live(tmp_path):
    now = time.time()
    _csv(tmp_path, _rows(now - 1, flag=1))
    d = perf_live.freq_live(tmp_path, now)
    assert d['state'] == 'live' and d['act_mhz'] == 2000 and d['cur_mhz'] == 2050
    assert len(d['history']) <= 60 and d['history'][-1][1] == 2000
    assert d['throttle'] == ['reason_pl1'] and d['temp_c'] == 55.0
    assert abs(d['dt_s'] - 0.5) < 1e-6 and d['source'].endswith('prefill_freq.csv')
    assert d['t_last'] and d['age_s'] is not None


def test_freq_stale(tmp_path):
    now = time.time()
    _csv(tmp_path, _rows(now - 40))
    d = perf_live.freq_live(tmp_path, now)
    assert d['state'] == 'stale' and 'old' in d['reason']


def test_freq_absent(tmp_path):
    d = perf_live.freq_live(tmp_path, time.time())
    assert d['state'] == 'absent' and d['reason'] and d['source'] is None


def test_freq_idle(tmp_path):
    now = time.time()
    _csv(tmp_path, _rows(now - 1, act=0))
    d = perf_live.freq_live(tmp_path, now)
    assert d['state'] == 'live' and d['label'] == 'idle (RC6)'


def test_freq_skew(tmp_path):
    now = time.time()
    p = _csv(tmp_path, _rows(now - 120 - 1))  # box clock 120 s behind
    d = perf_live.freq_live(tmp_path, now)
    assert d['state'] == 'stale' and 'no clock.json' in d['note']
    (p.parent / 'clock.json').write_text(json.dumps({'skew_s': 120}), encoding='utf-8')
    d = perf_live.freq_live(tmp_path, now)
    assert d['state'] == 'live' and 'note' not in d


def test_freq_partial_last_row(tmp_path):
    now = time.time()
    _csv(tmp_path, _rows(now - 1), tail='%.4f,2100,21' % now)
    d = perf_live.freq_live(tmp_path, now)
    assert d['state'] == 'live' and d['act_mhz'] == 2000


def test_large_csv_reads_tail(tmp_path):
    now = time.time()
    n = 120000
    rows = [(now - (n - 1 - i) * 0.01 - 1, 1000 + i % 7, 1100, 0, 0, 50000) for i in range(n)]
    p = _csv(tmp_path, rows)
    assert p.stat().st_size > 4 * 1024 * 1024
    t0 = time.time()
    d = perf_live.freq_live(tmp_path, now)
    assert time.time() - t0 < 1.0
    assert d['state'] == 'live' and len(d['history']) <= 60
    assert d['history'][0][0] > now - 1 - 0.01 * 7000  # only the last ~64 KiB of rows


# ---- WP2b: machine, bandwidth, build_live (V01, V02, V05) ----
import perf_view  # noqa: E402


def _live_file(path, host, now, age=1.0, interval=30.0, busy=61.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    ent = dict(last_sample=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(now - age)), reachable=True,
               cpu_busy_pct=7.0, cpu_state='busy', gpus=[dict(id='card0', busy_pct=busy, name='Arc B390', dut=True)],
               gpu_mem=[dict(id='card0', name='Arc B390', pool='shared', used=4 << 30, total=16 << 30, reason='ok')],
               gpu_mem_reason='ok', host=host)
    path.write_text(json.dumps(dict(schema='laiath.machine-liveness/v1', updated=ent['last_sample'],
                                    interval_s=interval, machines={'gpu': ent})), encoding='utf-8')
    return path


def _sec(dec=50.0, wb=2e9, peak=100.0, kv=None, ctx=4096):
    ms = [dict(id='decode_ctx%d' % ctx, phase='decode', ctx=ctx, kv_bytes=kv)] if kv is not None else []
    return dict(basis=dict(weight_bytes=wb, bandwidth_gbps=peak), metrics=ms,
                phases=dict(decode=dict(measured_tok_s=dec, measured_ctx=str(ctx), measured_source='handoff.json')))


def test_bandwidth_weights_only():
    d = perf_live.bandwidth_live(_sec())
    assert d['decode_gbps'] == 100.0 and d['label'] == 'weights only' and d['pct_of_peak'] == 100.0
    assert d['source'] == 'handoff.json' and d['hw_live']['state'] == 'absent'
    assert perf_live.bandwidth_live(dict(basis={}, phases={}))['state'] == 'absent'
    assert perf_live.bandwidth_live(_sec(dec=None))['state'] == 'absent'


def test_bandwidth_with_kv():
    d = perf_live.bandwidth_live(_sec(dec=20.0, wb=1e9, kv=1e8))
    assert d['decode_gbps'] == 22.0 and d['label'] == 'weights + kv (ctx 4096)'
    assert 'kv_bytes' in d['formula']


def test_bandwidth_kv_from_measured_ctx():
    sec = dict(basis=dict(weight_bytes=1e9, bandwidth_gbps=100.0),
               metrics=[dict(id='d4', phase='decode', ctx=4096, kv_bytes=1e8),
                        dict(id='d32', phase='decode', ctx=32768, kv_bytes=8e8)],
               phases=dict(decode=dict(measured_tok_s=10.0, measured_ctx='32768', measured_source='h')))
    d = perf_live.bandwidth_live(sec)
    assert d['decode_gbps'] == 18.0 and d['label'] == 'weights + kv (ctx 32768)'
    sec['phases']['decode']['measured_ctx'] = '8192'
    d = perf_live.bandwidth_live(sec)
    assert d['decode_gbps'] == 10.0 and d['label'] == 'weights only'


def test_hw_live_absent():
    assert perf_live.hw_live()['state'] == 'absent'


def test_hot_bw():
    assert perf_live.hot_bw(dict(hotspots=dict(rows=[['kernel', 'BW GB/s'], ['a', '1']]))) == [['kernel', 'BW GB/s'], ['a', '1']]
    assert perf_live.hot_bw(dict(hotspots=dict(rows=[['kernel', 'us'], ['a', '1']]))) == []
    assert perf_live.hot_bw({}) == []


def test_build_live_no_task_dir_freq_reason():
    assert perf_live.build_live(None, _sec(), None, 1.0)['freq']['reason'] == 'no task dir'


def test_machine_live_fresh_and_stale(tmp_path):
    import collect
    now = time.time()
    p = _live_file(tmp_path / 'm.json', 'A', now)
    d = perf_live.machine_live(collect.read_machine_liveness(p, now), now)
    assert d['state'] == 'live' and d['machine'] == 'gpu' and d['gpu_busy_pct'] == 61.0
    assert d['gpu_mem'][0]['used'] == 4 << 30 and d['cpu_busy_pct'] == 7.0
    d = perf_live.machine_live(collect.read_machine_liveness(p, now + 100), now + 100)
    assert d['state'] == 'stale'  # 3 x 30 s = 90 s
    assert perf_live.machine_live(None, now)['state'] == 'absent'


def test_build_live_snapshot_and_source_order(tmp_path):
    import collect
    now = time.time()
    task = tmp_path / 'task'
    _csv(task, _rows(now - 1))
    repo = _live_file(tmp_path / 'repo.json', 'A', now, age=500)  # stale, host A
    _live_file(task / 'runs' / 'box' / 'machine-liveness.json', 'B', now, busy=88.0)
    fallback = collect.read_machine_liveness(repo, now)
    fallback['source'] = 'repo.json'
    live = perf_live.build_live(task, _sec(), fallback, now)
    assert live['snapshot_at'] == now
    assert live['machine']['state'] == 'live' and live['machine']['gpu_busy_pct'] == 88.0
    assert live['machine']['source'].endswith('machine-liveness.json') and live['machine']['machine'] == 'gpu'
    assert live['bandwidth']['hw_live']['state'] == 'absent' and live['freq']['state'] == 'live'
    # no task file: the fallback shows (stale here)
    live2 = perf_live.build_live(tmp_path / 'empty', _sec(), fallback, now)
    assert live2['machine']['state'] == 'stale' and live2['machine']['source'] == 'repo.json'


def test_perf_view_freq_only_task_passes(tmp_path):
    now = time.time()
    task = tmp_path / 'task'
    _csv(task, _rows(now - 1))
    sec = perf_view.build(None, task, now)
    assert sec['present'] and sec['live']['snapshot_at'] == now and sec['live']['freq']['state'] == 'live'
    assert perf_view.build(None, tmp_path / 'nothing', now)['present'] is False
