# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Per-round roofline curve of the perf page in real Chrome at 1600 px (V01).

`test_curveshots_e2e` runs three shots (`curve-full`, `curve-none`, `curve-one`). Each shot is: `perf_fixtures.build_curve`
task + freq CSV -> `server.State.collect_once` snapshot -> `perf_layout.check` (dom_probe, width 1600) -> six layout facts 0
and `cv_overlap` 0 -> state asserts -> `CVSHOT <name> ...` -> PNG from the page top through both curve panels (`cv_bottom`) through the chrome-headless-shot skill (`shot.py`; this file
never starts Chrome itself) -> `SHOT <name> bytes= path=`. PNGs go to env `PERF_SHOTS_OUT` (default: the pytest tmp dir).
The end prints `CVSHOTS-DONE 3`.
`test_curveshots_control` proves the checker sees an injected text overlap (`CVSHOT-CONTROL text cv_overlap=1`).

Gate: the epicshots gate verbatim (Chrome installed, `LAIATH_HEADLESS_SHOT` naming the skill), same two `SKIP:` prints.

Bounds: three shots (one `shot.py`, `subprocess.run(..., timeout=120)`, and one `dom_probe` each) and one control (one
`dom_probe`, own 90 s timeout and two attempts); no loop spawns anything else.
"""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import llm_backend  # noqa: E402
import perf_fixtures  # noqa: E402
import perf_layout  # noqa: E402
import server  # noqa: E402
from test_harness_monitor_perfshots import _check, _clean, _freq_csv, _gate, _mkdir, _render, _shot  # noqa: E402



def _collect_curve(root, name):
    """perf_fixtures.build_curve(name) + freq CSV -> collect once -> (snapshot path, snapshot dict)."""
    base = root / name
    child = perf_fixtures.build_curve(base / 'tree', name)
    _freq_csv(child, 0.0)
    out = base / 'out'
    out.mkdir(parents=True, exist_ok=True)
    llm_backend._PREV.clear()
    state = server.State(server.parse_args(['--out', str(out), '--port', '0', '--host', '127.0.0.1',
                                            '--task-dir', str(child), '--home', str(base / 'home'),
                                            '--laiath', str(base / 'laiath'),
                                            '--projects-dir', str(_mkdir(base / 'projects'))]))
    state.collect_once()
    path = out / 'snapshot.json'
    return path, json.loads(path.read_text(encoding='utf-8'))


def _trip(c):
    return f'{c["lines"]}/{c["pts"]}/{c["base"]}/{c["tgt"]}/{c["xt"]}'


def _cv_shot(name, work, out_root):
    path, snap = _collect_curve(work, name)
    r = perf_layout.check(path, work / name / 'probe', name)
    _clean(name, r)
    _check(r['cv_overlap'] == 0, f'{name}: cv_overlap={r["cv_overlap"]}')
    pre, dec = r['cv']['prefill'], r['cv']['decode']
    _check(r['sperf_bottom'] > r['sperf_top'] >= 0, f'{name}: #s-perf rect {r["sperf_top"]}..{r["sperf_bottom"]}')
    _check(r['sperf_top'] < r['cv_bottom'] <= r['sperf_bottom'], f'{name}: curve bottom {r["cv_bottom"]} outside #s-perf')
    return path, snap, r, pre, dec


def _emit(name, work, out_root, path, r, pre, dec, axis, legend, drop, met):
    print(f'CVSHOT {name} pre={_trip(pre)} dec={_trip(dec)} axis={axis} legend={legend} '
          f'empty={pre["empty"]}{dec["empty"]} drop={drop} met={met} hover=0 hscroll=0 clip=0 overlap=0 spill=0 '
          f'svg_overlap=0 cv_overlap=0', flush=True)
    static = work / name / 'static' / 'index.html'
    _render(path, static)
    _shot(name, static.resolve().as_uri(), out_root, r['cv_bottom'])  # page top through both curve panels


def test_curveshots_e2e(tmp_path):
    print('')
    _gate()
    out_root = Path(os.environ.get('PERF_SHOTS_OUT') or (tmp_path / 'shots'))
    out_root.mkdir(parents=True, exist_ok=True)
    work = tmp_path / 'work'
    done = 0

    name = 'curve-full'
    path, _, r, pre, dec = _cv_shot(name, work, out_root)
    _check(_trip(pre) == '2/5/2/1/6' and _trip(dec) == '2/5/2/1/6', f'{name}: pre={_trip(pre)} dec={_trip(dec)}')
    _check(pre['axis'] + dec['axis'] == 4 and pre['legend'] + dec['legend'] == 4,
           f'{name}: axis={pre["axis"]}+{dec["axis"]} legend={pre["legend"]}+{dec["legend"]}')
    _check(pre['empty'] == 0 and dec['empty'] == 0, f'{name}: empty={pre["empty"]}{dec["empty"]}')
    # every round measures only the point it tuned: all five round points filled (kept), none hollow (drop)
    _check(pre['kept'] == 5 and dec['kept'] == 5 and pre['drop'] + dec['drop'] == 0 and dec['met'] == 1,
           f'{name}: kept={pre["kept"]}/{dec["kept"]} drop={pre["drop"]}+{dec["drop"]} met={dec["met"]}')
    _check(pre['yt'] == 5 and dec['yt'] == 5, f'{name}: yt={pre["yt"]}/{dec["yt"]}')
    _check(pre['carry'] == 4 and dec['carry'] == 4 and pre['pend'] + dec['pend'] == 0,
           f'{name}: carry={pre["carry"]}/{dec["carry"]} pend={pre["pend"]}/{dec["pend"]}')
    _emit(name, work, out_root, path, r, pre, dec, pre['axis'] + dec['axis'], pre['legend'] + dec['legend'],
          pre['drop'] + dec['drop'], dec['met'])
    done += 1

    name = 'curve-none'
    path, _, r, pre, dec = _cv_shot(name, work, out_root)
    _check(_trip(pre) == '0/0/0/0/0' and _trip(dec) == '0/0/0/0/0', f'{name}: pre={_trip(pre)} dec={_trip(dec)}')
    _check(pre['empty'] == 1 and dec['empty'] == 1, f'{name}: empty={pre["empty"]}{dec["empty"]}')
    _check(pre['legend'] + dec['legend'] == 0, f'{name}: legend={pre["legend"]}+{dec["legend"]}')
    _check(pre['text'] == 'no rounds yet', f'{name}: #perf-curve-prefill text {pre["text"]!r}')
    _emit(name, work, out_root, path, r, pre, dec, pre['axis'] + dec['axis'], 0,
          pre['drop'] + dec['drop'], dec['met'])
    done += 1

    name = 'curve-one'
    path, _, r, pre, dec = _cv_shot(name, work, out_root)
    _check(_trip(pre) == '1/1/1/1/6' and _trip(dec) == '0/0/0/0/0', f'{name}: pre={_trip(pre)} dec={_trip(dec)}')
    _check(pre['empty'] == 0 and dec['empty'] == 1, f'{name}: empty={pre["empty"]}{dec["empty"]}')
    _check(pre['carry'] + dec['carry'] + pre['pend'] + dec['pend'] == 0,
           f'{name}: carry={pre["carry"]}/{dec["carry"]} pend={pre["pend"]}/{dec["pend"]}')
    _check(pre['legend'] + dec['legend'] == 1, f'{name}: legend={pre["legend"]}+{dec["legend"]}')
    _emit(name, work, out_root, path, r, pre, dec, pre['axis'] + dec['axis'], pre['legend'] + dec['legend'],
          pre['drop'] + dec['drop'], dec['met'])
    done += 1

    _check(done == 3, f'{done} shots done')
    print(f'CVSHOTS-DONE {done}', flush=True)


def test_curveshots_control(tmp_path):
    print('')
    _gate()
    work = tmp_path / 'work'
    path, _ = _collect_curve(work, 'curve-full')
    r = perf_layout.check(path, work / 'text' / 'probe', 'text', css='.pf-curve svg text{font-size:40px !important}')
    _check(r['shown'] == 1, 'control text: #s-perf not shown')
    print(f'CVSHOT-CONTROL text cv_overlap={min(r["cv_overlap"], 1)}', flush=True)
    _check(r['cv_overlap'] == 1, 'control text: cv_overlap not reported')
