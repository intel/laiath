# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Perf section and flow lane in real Chrome at 1600 px, with layout checks and mutation controls (V03, V05 early cover; R5 D19 D20).

`test_perfshots_e2e` runs six shots (`penalty`, `phases`, `live-fresh`, `live-stale`, `flow-lane`, `flow-lane-maxnote`).
Each shot is: perf_fixtures task + freq CSV -> `server.State.collect_once` snapshot -> `perf_layout.check` (dom_probe, seeded
Chrome profile, width 1600) -> asserts -> `PERFSHOT <name> ... hover=0 hscroll=0 clip=0 overlap=0 spill=0 svg_overlap=0`
-> PNG through the chrome-headless-shot skill (`shot.py`; this file never starts Chrome itself) -> `SHOT <name> bytes= path=`.
PNGs go to env `PERF_SHOTS_OUT` (default: the pytest tmp dir). The end prints `PERFSHOTS-DONE 6`.
`test_perfshots_controls` proves the checker sees four injected faults (`PERFSHOT-CONTROL <name> <fact>=1`).

Gate: the epicshots gate verbatim (Chrome installed, `LAIATH_HEADLESS_SHOT` naming the skill), same two `SKIP:` prints.

Bounds: six shots (one `shot.py`, `subprocess.run(..., timeout=120)`, and one `dom_probe` each) and five controls
(one `dom_probe` each, own 90 s timeout and two attempts); no loop spawns anything else.
"""
import copy
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import harness_sim as hs  # noqa: E402
import llm_backend  # noqa: E402
import perf_fixtures  # noqa: E402
import perf_layout  # noqa: E402
import server  # noqa: E402
from test_harness_monitor_epicshots import SHOT_PY  # noqa: E402

RENDER = HERE.parent / 'scripts' / 'render_static.py'
FACTS = perf_layout.FACTS
TAIL = 'hover=0 hscroll=0 clip=0 overlap=0 spill=0 svg_overlap=0'
LONG_NOTE = 'round 3 of 5 prefill plateau'  # > 18 chars: the page cuts it at 18 plus an ellipsis


def _mkdir(p):
    p.mkdir(parents=True, exist_ok=True)
    return p


def _check(cond, what):
    if not cond:
        print('FAIL ' + what, flush=True)
        pytest.fail(what)


def _gate():
    if not hs.CHROME.exists():
        print('SKIP: Chrome not installed', flush=True)
        pytest.skip('SKIP: Chrome not installed')
    if not SHOT_PY.is_file():
        print('SKIP: chrome-headless-shot skill missing', flush=True)
        pytest.skip('SKIP: chrome-headless-shot skill missing')


def _freq_csv(child, age_s):
    """120 rows at dt 0.5 s ending `age_s` seconds ago, header as freq_sampler.py writes it."""
    d = child / 'runs' / 'box'
    d.mkdir(parents=True, exist_ok=True)
    t_end = time.time() - age_s
    rows = ['t,act,cur,status,reason_pl1,reason_thermal,temp_mC']
    for i in range(120):
        t = t_end - (119 - i) * 0.5
        act = 1800 + (i % 7) * 40
        rows.append(f'{t:.4f},{act},2400,{1 if i % 40 > 30 else 0},{1 if i % 40 > 30 else 0},0,{61000 + i * 20}')
    (d / 'prefill_freq.csv').write_text('\n'.join(rows) + '\n', encoding='utf-8')


def _collect(root, name, age_s):
    """perf_fixtures epic + freq CSV -> collect once -> (snapshot path, snapshot dict)."""
    base = root / name
    child = perf_fixtures.build(base / 'tree')
    _freq_csv(child, age_s)
    out = base / 'out'
    out.mkdir(parents=True, exist_ok=True)
    llm_backend._PREV.clear()
    state = server.State(server.parse_args(['--out', str(out), '--port', '0', '--host', '127.0.0.1',
                                            '--task-dir', str(child), '--home', str(base / 'home'),
                                            '--laiath', str(base / 'laiath'),
                                            # --task-dir binds only in local mode (collect._live_layout): an empty projects dir selects it
                                            '--projects-dir', str(_mkdir(base / 'projects'))]))
    state.collect_once()
    path = out / 'snapshot.json'
    return path, json.loads(path.read_text(encoding='utf-8'))


def _collect_trust(root, name, kind):
    """perf_fixtures.trust_tree(kind) (the only way a trust tree is built) + freq CSV -> collect once -> snapshot path."""
    base = root / name
    child = perf_fixtures.trust_tree(base / 'tree', kind)
    if kind != 'noderived-untrusted':
        perf_fixtures.build_runs(child)
        _freq_csv(child, 0.0)
    out = base / 'out'
    out.mkdir(parents=True, exist_ok=True)
    llm_backend._PREV.clear()
    state = server.State(server.parse_args(['--out', str(out), '--port', '0', '--host', '127.0.0.1',
                                            '--task-dir', str(child), '--home', str(base / 'home'),
                                            '--laiath', str(base / 'laiath'),
                                            '--projects-dir', str(_mkdir(base / 'projects'))]))
    state.collect_once()
    return out / 'snapshot.json'


FRAME_CAP = 8000  # page-top frame height limit of _shot (px)


def _render(snap_path, static):
    r = subprocess.run([sys.executable, str(RENDER), '--snapshot', str(snap_path), '--out', str(static)],
                       capture_output=True, text=True, timeout=120)
    _check(r.returncode == 0, f'render_static exit {r.returncode}: {r.stderr.strip()[-200:]}')


def _shot(name, url, out_root, bottom):
    """Page-top shot at 1600 px, tall enough for `bottom` (document coordinate): H = ceil(bottom) + 40, at most
    FRAME_CAP. The cap was 4000; the perf section with a tuning run's KO panel measures about 5300 (multi-round
    fixture, before the attempt tree) and about 5500 with it, so 8000 keeps the whole section in one frame."""
    bottom = int(math.ceil(bottom))
    _check(bottom + 40 <= FRAME_CAP, f'{name}: bottom {bottom} + 40 exceeds the {FRAME_CAP} px frame cap')
    height = max(700, bottom + 40)
    png = out_root / f'{name}.png'
    r = subprocess.run([sys.executable, str(SHOT_PY), url, str(png), '--size', f'{perf_layout.W},{height}'],
                       capture_output=True, text=True, timeout=120)
    _check(r.returncode == 0, f'{name}: shot.py exit {r.returncode}: {r.stderr.strip()[-200:]}')
    size = png.stat().st_size if png.is_file() else 0
    _check(size > 10000, f'{name}: shot {png} only {size} bytes')
    print(f'SHOT {name} bytes={size} path={png.as_posix()} frame_h={height} bottom={bottom}', flush=True)


def _clean(name, r):
    _check(r['shown'] == 1, f'{name}: #s-perf not shown')
    _check(all(r[k] == 0 for k in FACTS), f'{name}: ' + ' '.join(f'{k}={r[k]}' for k in FACTS))


def _one_shot(name, snap_path, work, out_root, flow=False, notcap=None, snap=None):
    r = perf_layout.check(snap if snap is not None else snap_path, work / name / 'probe', name)
    _clean(name, r)
    if notcap is not None:
        _check(r['notcap'] == notcap, f'{name}: notcap={r["notcap"]}, want {notcap} (`not captured (` text of #perf-live)')
    if flow:
        _check(r['lane'] == 6, f'{name}: lane={r["lane"]}, want 6 g[data-id^=perf_] nodes')
    _check(r['sperf_bottom'] > r['sperf_top'] >= 0, f'{name}: #s-perf rect {r["sperf_top"]}..{r["sperf_bottom"]}')
    print(f'PERFSHOT {name} shown=1 notcap={r["notcap"]} lane={r["lane"]} {TAIL} sperf_top={r["sperf_top"]} '
          f'sperf_bottom={r["sperf_bottom"]} flow_top={r["flow_top"]} flow_bottom={r["flow_bottom"]}', flush=True)
    static = work / name / 'static' / 'index.html'
    use = work / name / 'snap.json'
    use.parent.mkdir(parents=True, exist_ok=True)
    use.write_text(json.dumps(snap) if snap is not None else Path(snap_path).read_text(encoding='utf-8'), encoding='utf-8')
    _render(use, static)
    bottom = max(r['sperf_bottom'], r['flow_bottom'] if flow else -1)
    _shot(name, static.resolve().as_uri(), out_root, bottom)
    return r


def _maxnote(snap):
    s = copy.deepcopy(snap)
    nodes = [n for n in s['flow']['nodes'] if str(n.get('id', '')).startswith('perf_')]
    _check(len(nodes) == 6, f'maxnote: {len(nodes)} perf_ nodes in the snapshot flow')
    for n in nodes:
        n['note'] = LONG_NOTE
    return s


def test_perfshots_e2e(tmp_path):
    print('')
    _gate()
    out_root = Path(os.environ.get('PERF_SHOTS_OUT') or (tmp_path / 'shots'))
    out_root.mkdir(parents=True, exist_ok=True)
    work = tmp_path / 'work'
    done = 0

    fresh_path, fresh = _collect(work, 'fresh', 0.0)
    _check(fresh['perf']['present'], 'fresh: perf section not present')
    _one_shot('penalty', fresh_path, work, out_root)
    done += 1
    _one_shot('phases', fresh_path, work, out_root)
    done += 1
    _one_shot('live-fresh', fresh_path, work, out_root)
    done += 1

    stale_path, _ = _collect(work, 'stale', 600.0)
    _one_shot('live-stale', stale_path, work, out_root, notcap=1)
    done += 1

    _one_shot('flow-lane', fresh_path, work, out_root, flow=True)
    done += 1
    _one_shot('flow-lane-maxnote', fresh_path, work, out_root, flow=True, snap=_maxnote(fresh))
    done += 1

    _check(done == 6, f'{done} shots done')
    print(f'PERFSHOTS-DONE {done}', flush=True)


def _control(name, fact, snap_path, work, css='', js='', also=None):
    r = perf_layout.check(snap_path, work / name / 'probe', name, css=css, js=js)
    _check(r['shown'] == 1, f'control {name}: #s-perf not shown')
    facts = [fact] + [k for k in (also or ()) if k != fact]
    hit = next((k for k in facts if r[k] >= 1), None)
    print(f'PERFSHOT-CONTROL {name} {(hit or fact)}={min(r[hit or fact], 1)} '
          + ' '.join(f'{k}={r[k]}' for k in FACTS), flush=True)
    _check(hit is not None, f'control {name}: {fact} not reported, ' + ' '.join(f'{k}={r[k]}' for k in FACTS))


def test_perfshots_controls(tmp_path):
    print('')
    _gate()
    work = tmp_path / 'work'
    fresh_path, _ = _collect(work, 'fresh', 0.0)

    clean = perf_layout.check(fresh_path, work / 'clean' / 'probe', 'clean')
    _clean('clean', clean)
    print(f'PERFSHOT-CLEAN controls-baseline {TAIL}', flush=True)

    _control('overwide-table', 'hscroll', fresh_path, work, css='#perf-penalty table{min-width:3000px}', also=('hover',))
    # a value 4x the card width, nowrap, card width fixed: text leaves the card with overflow visible
    spill_js = ("document.querySelectorAll('#perf-live .card').forEach(function(c){c.style.width='120px';c.style.minWidth='0';"
                "c.style.maxWidth='120px';var v=c.querySelector('.cv');if(v)v.appendChild(document.createTextNode("
                "'WWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWWW'));});")
    _control('card-spill', 'spill', fresh_path, work, css='#perf-live .card .cv{white-space:nowrap}', js=spill_js)
    _control('cross-overlap', 'overlap', fresh_path, work, css='#perf-live{margin-top:-400px}')
    # the page sets the node font size inline (index.html), so the rule needs !important to take effect
    _control('svg-note', 'svg_overlap', fresh_path, work, css='g[data-id^=perf_] text{font-size:40px !important}')
    print('PERFSHOT-CONTROLS-DONE 4', flush=True)


DERIVED_PLACES = ('banner', 'basis', 'penalty_pre', 'penalty_dec', 'phase_pre', 'phase_dec', 'roof_pre', 'roof_dec', 'live')
NODERIVED_PLACES = ('banner', 'absent')


def _trust_shot(name, snap_path, work, out_root, places, exp_places, bad, warn):
    r = _one_shot(name, snap_path, work, out_root)
    t = r['trust']
    n = bad + warn
    _check(perf_layout.places_str(t, places) == exp_places, f'{name}: places {perf_layout.places_str(t, places)} want {exp_places}')
    _check((t['bad'], t['warn']) == (bad, warn), f'{name}: bad={t["bad"]} warn={t["warn"]} want {bad}/{warn}')
    for k in ('outline_ok', 'badge_ok', 'reason_vis'):
        _check(t[k] == n, f'{name}: {k}={t[k]} want {n}')
    _check(t['legend'] == 2, f'{name}: legend={t["legend"]} want 2')
    print(f'PERFSHOT-TRUST {name} {perf_layout.places_str(t, places)} bad={t["bad"]} warn={t["warn"]} '
          f'outline_ok={t["outline_ok"]} badge_ok={t["badge_ok"]} reason_vis={t["reason_vis"]} legend={t["legend"]} '
          f'hover=0 hscroll=0 clip=0 overlap=0 spill=0 svg_overlap=0', flush=True)
    print(perf_layout.trust_line(name, t), flush=True)
    return t


def test_perfshots_trust(tmp_path):
    print('')
    _gate()
    out_root = Path(os.environ.get('PERF_SHOTS_OUT') or (tmp_path / 'shots'))
    out_root.mkdir(parents=True, exist_ok=True)
    work = tmp_path / 'work'
    done = 0
    derived = _collect_trust(work, 'trust-derived', 'remeasured-untrusted')
    _trust_shot('trust-derived', derived, work, out_root, DERIVED_PLACES,
                'banner=1/1 basis=1/1 penalty_pre=4/0 penalty_dec=0/4 phase_pre=2/0 phase_dec=0/2 roof_pre=2/0 roof_dec=0/2 live=0/1',
                10, 11)
    done += 1
    nod = _collect_trust(work, 'trust-noderived', 'noderived-untrusted')
    _trust_shot('trust-noderived', nod, work, out_root, NODERIVED_PLACES, 'banner=1/1 absent=1/1', 2, 2)
    done += 1

    # control 1: the outline rule removed must drop outline_ok below bad+warn
    r = perf_layout.check(derived, work / 'ctl-outline' / 'probe', 'ctl-outline', css='.pf-tr-bad{outline:none!important}')
    o = r['trust']['outline_ok']
    print(f'PERFSHOT-TRUST-CONTROL css-outline-none outline_ok={o} detected={int(o < 21)}', flush=True)
    _check(o < 21, f'control css-outline-none: outline_ok={o} still 21')
    # control 2: the reason hidden must drop reason_vis to 0
    r = perf_layout.check(derived, work / 'ctl-reason' / 'probe', 'ctl-reason', css='.pf-trr{display:none}')
    v = r['trust']['reason_vis']
    print(f'PERFSHOT-TRUST-CONTROL css-reason-hidden reason_vis={v} detected={int(v == 0)}', flush=True)
    _check(v == 0, f'control css-reason-hidden: reason_vis={v}')
    print(f'PERFSHOTS-TRUST-DONE {done} controls=2', flush=True)


def test_perflayout_trust_line():
    lit = 'PERFLAYOUT-TRUST during bad=2 warn=2 outline_ok=4 badge_ok=4 reason_vis=4 legend=2'
    t = {'bad': 2, 'warn': 2, 'outline_ok': 4, 'badge_ok': 4, 'reason_vis': 4, 'legend': 2, 'places': {}}
    assert perf_layout.trust_line('during', t) == lit
    assert perf_layout.trust_line('x', None) == 'PERFLAYOUT-TRUST x bad=0 warn=0 outline_ok=0 badge_ok=0 reason_vis=0 legend=0'
