# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Live profiling panel data for the perf section (plan C-LIVE): pure functions over files, stdlib only.

WP2a: the GPU frequency half. `freq_live` reads the newest freq CSV written by
`skills/optimization/kernel_optimizer/tools/freq_sampler/freq_sampler.py` (header `t,act,cur,<reasons>,temp_mC`,
`t` = box epoch) and returns a value object with latest act/cur MHz, a short history, throttle names, temperature,
and a `live|stale|absent` state. Machine, bandwidth and the build_live hook come in WP2b.
"""
import json
import os
import statistics
import time
from pathlib import Path

_TAIL_BYTES = 64 * 1024
_MAX_HISTORY = 60
_MAX_DEPTH = 4
_MIN_STALE_S = 30.0


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _find_csvs(task_dir):
    out = []
    for sub in ('runs', 'scratch'):
        root = os.path.join(str(task_dir), sub)
        if not os.path.isdir(root):
            continue
        base_depth = root.rstrip(os.sep).count(os.sep)
        for dp, dns, fns in os.walk(root):
            if dp.count(os.sep) - base_depth >= _MAX_DEPTH:
                dns[:] = []
            for fn in fns:
                low = fn.lower()
                if low.endswith('.csv') and 'freq' in low:
                    p = os.path.join(dp, fn)
                    try:
                        out.append((os.path.getmtime(p), p))
                    except OSError:
                        pass
    out.sort(reverse=True)
    return [p for _, p in out]


def _read_skew(csv_path):
    try:
        with open(os.path.join(os.path.dirname(csv_path), 'clock.json'), 'r', encoding='utf-8') as f:
            d = json.load(f)
        s = _num(d.get('skew_s')) if isinstance(d, dict) else None
        return s
    except Exception:
        return None


def _read_csv_tail(path):
    """Return (header list, [row field lists]) from the first line and the last 64 KiB."""
    with open(path, 'rb') as f:
        header = f.readline().decode('utf-8', 'replace').strip().split(',')
        f.seek(0, os.SEEK_END)
        size = f.tell()
        start = max(0, size - _TAIL_BYTES)
        f.seek(start)
        data = f.read().decode('utf-8', 'replace')
    lines = data.split('\n')
    if start > 0:
        lines = lines[1:]  # first line of the window is partial
    elif lines:
        lines = lines[1:]  # the header
    return header, [ln.strip().split(',') for ln in lines if ln.strip()]


def _parse_rows(header, rows):
    n = len(header)
    out = []
    for r in rows:
        if len(r) != n:
            continue  # partial row (growing file / scp copy)
        t, act, cur = _num(r[0]), _num(r[1]), _num(r[2])
        if t is None or act is None or cur is None:
            continue
        out.append((t, act, cur, r))
    return out


def _resample(hist):
    if len(hist) <= _MAX_HISTORY:
        return hist
    step = (len(hist) - 1) / (_MAX_HISTORY - 1)
    return [hist[round(i * step)] for i in range(_MAX_HISTORY)]


def _add_temp(d, csv_path, temp_c):
    """Fill temp_kind/temp_label/temp_note/temp_reason from `<csv>.temp.json`; never changes state."""
    name = os.path.basename(csv_path) + '.temp.json'
    side = None
    unreadable = False
    try:
        with open(csv_path + '.temp.json', 'r', encoding='utf-8') as f:
            side = json.loads(f.read())
        if not isinstance(side, dict):
            side, unreadable = None, True
    except FileNotFoundError:
        pass
    except Exception:
        unreadable = True
    if side is not None:
        d['temp_kind'] = side.get('kind')
        d['temp_label'] = side.get('label')
        d['temp_note'] = side.get('note')
        if temp_c is None:
            d['temp_reason'] = side.get('reason') or 'no temperature in the latest sample'
        return
    if temp_c is not None:
        d['temp_kind'] = 'unknown'
    elif unreadable:
        d['temp_reason'] = 'sidecar unreadable (%s)' % name
    else:
        d['temp_reason'] = 'sampler wrote no temperature (no %s: older sampler)' % name
    if unreadable:
        d['temp_kind'] = 'unknown'


def freq_live(task_dir, now=None, skew_s=None):
    """Value object for the live freq panel; never raises."""
    now = time.time() if now is None else float(now)
    csvs = _find_csvs(task_dir)
    if not csvs:
        return dict(state='absent', reason='no freq CSV under runs/ or scratch/', source=None, age_s=None,
                    t_last=None)
    path = csvs[0]
    src = os.path.relpath(path, str(task_dir)).replace(os.sep, '/')
    try:
        header, raw = _read_csv_tail(path)
        rows = _parse_rows(header, raw)
    except Exception as e:
        return dict(state='absent', reason='freq CSV unreadable (%s)' % type(e).__name__, source=src, age_s=None,
                    t_last=None)
    if len(header) < 4 or header[:3] != ['t', 'act', 'cur']:
        return dict(state='absent', reason='freq CSV header not t,act,cur,...', source=src, age_s=None,
                    t_last=None)
    if not rows:
        return dict(state='absent', reason='freq CSV has no complete sample row', source=src, age_s=None,
                    t_last=None)
    note = None
    if skew_s is None:
        skew_s = _read_skew(path)
    if skew_s is None:
        skew_s = 0.0
        note = 'no clock.json, box clock assumed'
    t_raw, act, cur, last = rows[-1]
    ts = [r[0] for r in rows]
    diffs = [b - a for a, b in zip(ts, ts[1:]) if b > a]
    dt_s = statistics.median(diffs) if diffs else None
    t_last = t_raw + skew_s
    age = now - t_last
    thr = max(_MIN_STALE_S, 5 * (dt_s or 0.0))
    ti = header.index('temp_mC') if 'temp_mC' in header else None   # cpu_temp_mC, cpu_pkg_thr may follow it
    names = header[3:ti] if ti is not None else header[3:]
    throttle = [nm for nm, v in zip(names, last[3:3 + len(names)]) if v.strip() == '1']
    temp = _num(last[ti]) if ti is not None and ti < len(last) else None
    hist = _resample([[round(r[0] + skew_s, 3), r[1]] for r in rows])
    d = dict(act_mhz=act, cur_mhz=cur, history=hist, throttle=throttle,
             temp_c=round(temp / 1000.0, 1) if temp is not None else None,
             dt_s=round(dt_s, 4) if dt_s is not None else None, source=src, age_s=round(age, 1),
             t_last=round(t_last, 3), skew_s=skew_s, state='live')
    _add_temp(d, path, d['temp_c'])
    if act == 0:
        d['idle'] = True
        d['label'] = 'idle (RC6)'
    if note:
        d['note'] = note
    if age > thr:
        d['state'] = 'stale'
        d['reason'] = 'last sample %.0f s old (limit %.0f s)' % (age, thr)
    return d


def _find_liveness(task_dir):
    return _find_newest(task_dir, 'machine-liveness.json')


def _find_newest(task_dir, name):
    """Newest <task>/runs/**/<name> (depth <= 4), else None."""
    root = os.path.join(str(task_dir), 'runs')
    best = None
    if not os.path.isdir(root):
        return None
    base_depth = root.rstrip(os.sep).count(os.sep)
    for dp, dns, fns in os.walk(root):
        if dp.count(os.sep) - base_depth >= _MAX_DEPTH:
            dns[:] = []
        if name in fns:
            p = os.path.join(dp, name)
            try:
                m = os.path.getmtime(p)
            except OSError:
                continue
            if best is None or m > best[0]:
                best = (m, p)
    return best[1] if best else None


def machine_live(machine, now=None):
    """Value object from a `read_machine_liveness` result (optionally carrying `source`); never raises."""
    if not isinstance(machine, dict) or not isinstance(machine.get('machines'), dict) or not machine['machines']:
        return dict(state='absent', reason='no machine-liveness data', source=None)
    ms = machine['machines']
    name = 'gpu' if 'gpu' in ms else next(iter(ms))
    e = ms[name] if isinstance(ms[name], dict) else {}
    gpus = [g for g in (e.get('gpus') or []) if isinstance(g, dict)]
    g = next((x for x in gpus if x.get('dut')), gpus[0] if gpus else {})
    mem = [dict(name=x.get('name'), pool=x.get('pool'), used=x.get('used'), total=x.get('total'),
                reason=x.get('reason')) for x in (e.get('gpu_mem') or []) if isinstance(x, dict)]
    stale = bool(e.get('stale'))
    d = dict(state='stale' if stale else 'live', machine=name, source=machine.get('source'),
             age_s=round(e['age_s'], 1) if isinstance(e.get('age_s'), (int, float)) else None,
             interval_s=machine.get('interval_s'), gpu_busy_pct=_num(g.get('busy_pct')),
             gpu_name=g.get('name'), gpu_mem=mem, gpu_mem_reason=e.get('gpu_mem_reason') or None,
             cpu_busy_pct=_num(e.get('cpu_busy_pct')))
    if stale:
        iv = machine.get('interval_s')
        d['reason'] = 'last sample %s s old (limit %.0f s)' % (
            '%.0f' % e['age_s'] if isinstance(e.get('age_s'), (int, float)) else '?', 3 * iv if iv else 90.0)
    return d


def _ck(v):
    try:
        return None if v is None else str(int(float(v)))
    except (TypeError, ValueError):
        return None if v is None else str(v)


def bandwidth_live(sec, task_dir=None, now=None):
    """Derived decode bandwidth: decode tok/s x (weight bytes + kv bytes at the decode metric ctx) per token."""
    hw = hw_live(task_dir, now)
    basis = sec.get('basis') or {}
    wb = _num(basis.get('weight_bytes'))
    ph = (sec.get('phases') or {}).get('decode') or {}
    dec = _num(ph.get('measured_tok_s'))
    if not wb or not dec:
        return dict(state='absent', reason='no decode tok/s or weight bytes per token', hw_live=hw)
    mctx = ph.get('measured_ctx')
    dm = next((m for m in sec.get('metrics') or [] if isinstance(m, dict) and m.get('phase') == 'decode'
               and mctx is not None and _ck(m.get('ctx')) == mctx
               and _num(m.get('kv_bytes')) is not None), None)
    kv = _num(dm.get('kv_bytes')) if dm else None
    gbps = dec * (wb + (kv or 0)) / 1e9
    peak = _num(basis.get('bandwidth_gbps'))
    if kv is not None:
        label, formula = 'weights + kv (ctx %s)' % mctx, 'decode_tps x (weight_bytes + kv_bytes[ctx]) / 1e9'
    else:
        label, formula = 'weights only', 'decode_tps x weight_bytes / 1e9'
    return dict(state='derived', decode_gbps=round(gbps, 2), label=label, peak_gbps=peak,
                pct_of_peak=round(gbps / peak * 100, 1) if peak else None, formula=formula,
                source=ph.get('measured_source'), hw_live=hw)


def hw_live(task_dir=None, now=None):
    """Hardware bandwidth counter status from the newest runs/**/bw-probe.json; never a number."""
    generic = dict(state='absent', reason='no capture writes live memory bandwidth')
    if not task_dir:
        return generic
    now = time.time() if now is None else float(now)
    p = _find_newest(task_dir, 'bw-probe.json')
    if not p:
        return generic
    try:
        with open(p, 'r', encoding='utf-8') as f:
            pr = json.load(f)
        if not isinstance(pr, dict):
            return generic
    except Exception:
        return generic
    box = pr.get('box') or 'the box'
    pmus = [x for x in (pr.get('pmus') or []) if isinstance(x, str)]
    bw = [x for x in (pr.get('bw_events') or []) if isinstance(x, str)]
    absent = [x for x in (pr.get('tools_absent') or []) if isinstance(x, str)]
    if bw:
        reason = 'bandwidth counter %s listed on %s, not sampled by this monitor' % (', '.join(bw), box)
    else:
        imc = (', uncore_imc PMU has no bandwidth event' if any(x.startswith('uncore_imc') for x in pmus)
               else ', no uncore_imc PMU')
        reason = 'no memory-bandwidth counter on %s: xe PMU events (%d) have none%s' % (
            box, len(pr.get('xe_events') or []), imc)
        if absent:
            reason += ', %s absent' % ', '.join(absent)
        reason += '; perf_event_paranoid=%s' % pr.get('perf_event_paranoid')
    at = _num(pr.get('probed_at'))
    if at is None:
        try:
            at = os.path.getmtime(p)
        except OSError:
            at = now
    return dict(state='absent', reason=reason,
                source=os.path.relpath(p, str(task_dir)).replace(os.sep, '/'),
                age_s=round(now - at, 1), probe=pr)


def hot_bw(sec):
    """Hotspot rows (header first) of the round table whose header names BW; [] when none."""
    rows = ((sec.get('hotspots') or {}).get('rows')) or []
    if rows and any(isinstance(c, str) and 'bw' in c.lower() for c in rows[0]):
        return rows
    return []


def build_live(task_dir, sec, machine=None, now=None):
    """Assemble sec['live']; `snapshot_at` is `now` (C-LIVE). Source order for the machine: task file, then `machine`."""
    now = time.time() if now is None else float(now)
    mach = None
    try:
        p = _find_liveness(task_dir) if task_dir else None
        if p:
            import collect
            r = collect.read_machine_liveness(Path(p), now)
            if r:
                r['source'] = os.path.relpath(p, str(task_dir)).replace(os.sep, '/')
                mach = r
    except Exception:
        mach = None
    if mach is None:
        mach = machine
    return dict(snapshot_at=now,
                freq=freq_live(task_dir, now) if task_dir else dict(state='absent', reason='no task dir',
                                                                    source=None, age_s=None),
                machine=machine_live(mach, now), bandwidth=bandwidth_live(sec, task_dir, now), hot_bw=hot_bw(sec))
