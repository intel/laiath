# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Sensors (C-SENSE data half): freq_sampler temp source chain + sidecar, perf_live temp fields, hw_live probe reason.

Every SENSORS line is formatted from returned values after the asserts of its test (run with -s).
"""
import contextlib
import importlib.util
import io
import json
import signal
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE.parent / 'scripts'))
import perf_live  # noqa: E402

_SPEC = importlib.util.spec_from_file_location(
    'freq_sampler_under_test',
    REPO / 'skills' / 'optimization' / 'kernel_optimizer' / 'tools' / 'freq_sampler' / 'freq_sampler.py')
fs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fs)

HEADER = 't,act,cur,reason_pl1,reason_thermal,temp_mC,cpu_temp_mC,cpu_pkg_thr'


@pytest.fixture(scope='module', autouse=True)
def _count_line(request):
    yield
    print('SENSORS count collected=%d failed=%d' % (request.session.testscollected, request.session.testsfailed))


def _w(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding='utf-8')


def _hwmon(root, n, name, **temps):
    h = root / 'class' / 'hwmon' / ('hwmon%d' % n)
    _w(h / 'name', name + '\n')
    for k, v in temps.items():
        _w(h / k, '%s\n' % v)
    return h


def _zone(root, n, ztype, temp):
    z = root / 'class' / 'thermal' / ('thermal_zone%d' % n)
    _w(z / 'type', ztype + '\n')
    _w(z / 'temp', '%s\n' % temp)


def _box_shape(root):
    _hwmon(root, 0, 'acpitz', temp1_input=27800)
    th = _hwmon(root, 1, 'thinkpad', temp1_input=40000)
    (th / 'temp2_input').mkdir()  # reading a directory raises: the ENODEV GPU label is never a candidate
    _hwmon(root, 2, 'nvme', temp1_input=35000)
    _zone(root, 0, 'acpitz', 27800)
    _zone(root, 1, 'TCPU', 43050)
    _zone(root, 2, 'SEN1', 30000)


def _card(root, n, xe_hwmon=None):
    dev = root / 'class' / 'drm' / ('card%d' % n) / 'device'
    f0 = dev / 'tile0' / 'gt0' / 'freq0'
    _w(f0 / 'act_freq', '1800\n')
    _w(f0 / 'cur_freq', '1850\n')
    _w(f0 / 'throttle' / 'reason_pl1', '0\n')
    _w(f0 / 'throttle' / 'reason_thermal', '0\n')
    if xe_hwmon:
        _w(dev / 'hwmon' / xe_hwmon / 'name', 'xe\n')
        _w(dev / 'hwmon' / xe_hwmon / 'temp1_input', '61000\n')
    return dev, f0


def _sample(f0, out):
    a = SimpleNamespace(card=None, out=str(out), dt=0.01, duration=0.05, stop_file=None)
    old = (signal.getsignal(signal.SIGINT), signal.getsignal(signal.SIGTERM))
    orig, orig_ts = fs.freq0_dir, fs.temp_source
    sys_root = str(f0.parents[6])  # cmd_sample defaults to the real /sys: point it at the fixture tree
    fs.freq0_dir = lambda card: str(f0)
    fs.temp_source = lambda root='/sys', card_dev=None: orig_ts(sys_root, card_dev)
    try:
        assert fs.cmd_sample(a) == 0
    finally:
        fs.freq0_dir = orig
        fs.temp_source = orig_ts
        signal.signal(signal.SIGINT, old[0])
        signal.signal(signal.SIGTERM, old[1])


def _summarize_json(csv_path):
    a = SimpleNamespace(csv=str(csv_path), windows_log=None, window=None, windows_json=None)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert fs.cmd_summarize(a) == 0
    return json.loads(buf.getvalue())


def test_box_shape(tmp_path):
    root = tmp_path / 'sys'
    _box_shape(root)
    _dev, f0 = _card(root, 0)
    src = fs.temp_source(str(root), card_dev=str(_dev))
    assert src['kind'] == 'soc-proxy' and src['label'] == 'thermal:TCPU'
    out = tmp_path / 'prefill_freq.csv'
    _sample(f0, out)
    lines = out.read_text().splitlines()
    assert lines[0] == HEADER
    first = lines[1].split(',')
    assert first[5] == '43050'
    side = out.with_name(out.name + '.temp.json')
    sc = json.loads(side.read_text())
    assert sc['kind'] == 'soc-proxy' and sc['note']
    assert not out.with_name(out.name + '.temp.json.tmp').exists()
    summ = _summarize_json(out)
    assert summ['temp_kind'] == 'soc-proxy'
    print('SENSORS box-shape kind=%s label=%s temp_mC=%s header=%s sidecar=%d summ_kind=%s' % (
        src['kind'], src['label'], first[5], lines[0], int(sc['kind'] == src['kind']), summ['temp_kind']))


def test_priority_and_two_cards(tmp_path):
    def kind(root, card_dev=None):
        return fs.temp_source(str(root), card_dev=card_dev)

    a = tmp_path / 'a'
    dev_a, _ = _card(a, 0, xe_hwmon='hwmon3')
    _hwmon(a, 5, 'coretemp', temp1_input=50000)
    _zone(a, 1, 'TCPU', 43050)
    ka = kind(a, str(dev_a))
    b = tmp_path / 'b'
    _hwmon(b, 5, 'coretemp', temp1_input=50000)
    _zone(b, 1, 'TCPU', 43050)
    kb = kind(b)
    c = tmp_path / 'c'
    _hwmon(c, 0, 'acpitz', temp1_input=27800)
    kc = kind(c)
    d = tmp_path / 'd'
    dev0, _ = _card(d, 0)
    dev1, _ = _card(d, 1, xe_hwmon='hwmon3')
    _zone(d, 1, 'TCPU', 43050)
    k0, k1 = kind(d, str(dev0)), kind(d, str(dev1))
    assert ka['kind'] == 'gpu' and ka['label'] == 'hwmon:xe'
    assert kb['kind'] == 'cpu-package'
    assert kc['kind'] == 'none' and kc['path'] is None and kc['reason']
    assert k0['kind'] == 'soc-proxy' and k1['kind'] == 'gpu'
    print('SENSORS priority xe=%s coretemp=%s none=%s card0=%s card1=%s' % (
        ka['kind'], kb['kind'], kc['kind'], k0['kind'], k1['kind']))


def test_none_writes_empty_temp_column(tmp_path):
    root = tmp_path / 'sys'
    _hwmon(root, 0, 'acpitz', temp1_input=27800)
    _dev, f0 = _card(root, 0)
    out = tmp_path / 'x_freq.csv'
    _sample(f0, out)
    lines = out.read_text().splitlines()
    assert lines[1].endswith(',')
    sc = json.loads(out.with_name(out.name + '.temp.json').read_text())
    assert sc['kind'] == 'none' and sc['reason']


def test_other_card_xe_hwmon_is_not_gpu(tmp_path):
    root = tmp_path / 'sys'
    _dev1, _ = _card(root, 1, xe_hwmon='hwmon3')
    assert fs.temp_source(str(root))['kind'] == 'none'


def _task(tmp_path, name, temp_mc, now, sidecar=None):
    d = tmp_path / name / 'runs' / 'box'
    rows = ''.join('%.4f,1800,1850,0,0,%s,,\n' % (now - 1 - (4 - i) * 0.5, temp_mc) for i in range(5))
    _w(d / 'prefill_freq.csv', HEADER + '\n' + rows)
    if sidecar is not None:
        _w(d / 'prefill_freq.csv.temp.json', sidecar)
    return tmp_path / name


def test_freq_live_temp_fields(tmp_path):
    now = time.time()
    side = json.dumps({'kind': 'soc-proxy', 'label': 'thermal:TCPU', 'path': 'p', 'note': 'n'})
    live = perf_live.freq_live(_task(tmp_path, 'ok', 43050, now, side), now)
    noside = perf_live.freq_live(_task(tmp_path, 'nos', '', now), now)
    unk = perf_live.freq_live(_task(tmp_path, 'unk', 43050, now), now)
    bad = perf_live.freq_live(_task(tmp_path, 'bad', '', now, '{not json'), now)
    stale = perf_live.freq_live(_task(tmp_path, 'ok2', 43050, now, side), live['t_last'] + 120)
    assert live['state'] == 'live' and live['temp_kind'] == 'soc-proxy' and live['temp_label'] == 'thermal:TCPU'
    assert live['temp_note'] == 'n' and 'temp_reason' not in live
    assert noside['temp_c'] is None and '.temp.json' in noside['temp_reason']
    assert unk['temp_kind'] == 'unknown' and isinstance(unk['temp_c'], float)
    assert 'sidecar unreadable' in bad['temp_reason'] and bad['temp_kind'] == 'unknown'
    assert stale['state'] == 'stale' and stale['temp_kind'] == 'soc-proxy' and isinstance(stale['temp_c'], float)
    print('SENSORS live temp_c=%s temp_kind=%s temp_label=%s noside_reason=%d noside_kind=%s badside_reason=%d '
          'stale_kind=%s' % (live['temp_c'], live['temp_kind'], live['temp_label'],
                             int('.temp.json' in noside['temp_reason']), unk['temp_kind'],
                             int('sidecar unreadable' in bad['temp_reason']), stale['temp_kind']))


def _probe(task, **kw):
    pr = dict(box='sas-box', probed_at=time.time() - 30, perf_event_paranoid=4, pmus=['xe_0000_00_02.0', 'cpu'],
              xe_events=['engine-active-ticks', 'gt-c6-residency', 'gt-actual-frequency'], bw_events=[],
              tools_absent=['xpu-smi', 'vtune-lite', 'intel_gpu_top'], tools_found=[])
    pr.update(kw)
    _w(task / 'runs' / 'box' / 'bw-probe.json', json.dumps(pr))
    return task


def _gb_keys(d):
    n = sum(1 for k in d if 'gb' in str(k).lower())
    p = d.get('probe')
    return n + (_gb_keys(p) if isinstance(p, dict) else 0)


def test_hw_live_probe(tmp_path):
    now = time.time()
    t1 = _probe(tmp_path / 't1')
    t2 = _probe(tmp_path / 't2', bw_events=['cas_count_read'])
    t3 = _probe(tmp_path / 't3', pmus=['xe_0000_00_02.0', 'uncore_imc_free_running_0'])
    (tmp_path / 't0' / 'runs').mkdir(parents=True)
    h1, h2, h3 = (perf_live.hw_live(t, now) for t in (t1, t2, t3))
    h0 = perf_live.hw_live(tmp_path / 't0', now)
    assert h1['state'] == 'absent' and 'sas-box' in h1['reason'] and 'perf_event_paranoid=4' in h1['reason']
    assert 'no uncore_imc PMU' in h1['reason'] and h1['source'].endswith('bw-probe.json') and h1['age_s'] >= 30
    assert h0['reason'] == 'no capture writes live memory bandwidth' and 'source' not in h0
    assert h2['state'] == 'absent' and 'cas_count_read' in h2['reason'] and 'not sampled by this monitor' in h2['reason']
    assert 'no uncore_imc PMU' not in h3['reason']
    assert perf_live.bandwidth_live({}, t1, now)['hw_live']['source'].endswith('bw-probe.json')
    print('SENSORS hwbw probe=%d state=%s reason_has_box=%d reason_has_paranoid=%d noprobe_generic=%d number=%d '
          'nonempty_state=%s nonempty_number=%d nonempty_names=%d imc_derived=%d' % (
              int('source' in h1), h1['state'], int('sas-box' in h1['reason']),
              int('perf_event_paranoid=4' in h1['reason']),
              int(h0['reason'] == 'no capture writes live memory bandwidth'), _gb_keys(h1), h2['state'],
              _gb_keys(h2), int('cas_count_read' in h2['reason'] and 'not sampled by this monitor' in h2['reason']),
              int('no uncore_imc PMU' not in h3['reason'])))
