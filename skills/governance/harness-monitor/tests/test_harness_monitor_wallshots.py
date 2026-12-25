# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP-HARNESS-STAB-3e: wall marks (red dotted hollow rings) on the perf curves in real Chrome, ten shots.

Each of the five `perf_fixtures.WALL_STATES` -> `perf_fixtures.build_wall_curve` -> `server.State.collect_once` snapshot ->
`render_static.py` page -> per chart (`prefill`, `decode`) a copy of the page with a tail script (`perf_layout._page_edit`)
that opens the `details` ancestors of `#perf-curve-<ph>` and scrolls it into view -> PNG through the chrome-headless-shot
skill (`shot.py`; this file never starts Chrome itself) -> `SHOT wall-<state>-<ph> bytes=<n> path=<png>`.
PNGs land in env `WALL_SHOTS_OUT` (default: the pytest tmp dir). Opt-in: env `LAIATH_HEADLESS_SHOT` (the skill dir);
unset -> the shot tests skip.
`wall_page` is also used by test_harness_monitor_wall.py (page mark counts through node).

`test_wall_ring_is_dotted` shoots an isolation copy of the power page (only the rings painted) and a solid-ring
control, and compares the angular coverage of each ring.
Bounds: six `render_static.py` and twelve `shot.py` runs (each `subprocess.run(..., timeout=120)`); no loop spawns
anything else.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import llm_backend  # noqa: E402
import perf_fixtures  # noqa: E402
import perf_layout  # noqa: E402
import server  # noqa: E402

RENDER = HERE.parent / 'scripts' / 'render_static.py'
SHOT_PY = (Path(os.environ['LAIATH_HEADLESS_SHOT']).expanduser() / 'shot.py' if os.environ.get('LAIATH_HEADLESS_SHOT')
           else Path('LAIATH_HEADLESS_SHOT-unset') / 'shot.py')  # opt-in: unset -> missing -> tests skip
PHASES = ('prefill', 'decode')
# a retry loop: the page may render the perf section after the first run of this script
# HOOK-CHANGE-TRIAGE 2026-12-20 headless `--screenshot` paints only the background once the page is scrolled
# (scrollIntoView, scrollTo or a URL #hash all gave a 9769-byte blank PNG; the unscrolled page gave 186 KB), so the
# chart is moved to the top with a negative body margin below the sticky header#hdr instead of a scroll.
# verdict: TEST-WRONG
_OPEN_JS = ("function go(){var e=document.getElementById('perf-curve-%s');if(!e)return false;var a=e;"
            "while(a){if(a.tagName==='DETAILS')a.open=true;a=a.parentElement;}"
            "var h=document.getElementById('hdr'),off=h?h.getBoundingClientRect().height:0;"
            "var y=e.getBoundingClientRect().top+window.scrollY-off-8;"
            "document.body.style.marginTop=(-Math.max(0,y))+'px';return true;}"
            "if(!go()){var n=0,t=setInterval(function(){if(go()||++n>20)clearInterval(t);},100);}")


def wall_page(root, state, mutate=None):
    """Static page of the `build_wall_curve` fixture of `state` -> page path. `mutate(snapshot_dict)` edits the snapshot
    before it is rendered (positive controls)."""
    base = Path(root) / state
    child = perf_fixtures.build_wall_curve(base / 'tree', state)
    out = base / 'out'
    out.mkdir(parents=True, exist_ok=True)
    (base / 'projects').mkdir(parents=True, exist_ok=True)
    llm_backend._PREV.clear()
    st = server.State(server.parse_args(['--out', str(out), '--port', '0', '--host', '127.0.0.1',
                                         '--task-dir', str(child), '--home', str(base / 'home'),
                                         '--laiath', str(base / 'laiath'), '--projects-dir', str(base / 'projects')]))
    st.collect_once()
    snap_path = out / 'snapshot.json'
    if mutate:
        s = json.loads(snap_path.read_text(encoding='utf-8'))
        mutate(s)
        snap_path.write_text(json.dumps(s), encoding='utf-8')
    page = base / 'final.html'
    r = subprocess.run([sys.executable, str(RENDER), '--snapshot', str(snap_path), '--out', str(page)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f'render_static exit {r.returncode}: {r.stderr.strip()[-200:]}'
    return page


def _out_dir(tmp_path):
    d = Path(os.environ['WALL_SHOTS_OUT']) if os.environ.get('WALL_SHOTS_OUT') else tmp_path / 'shots'
    d.mkdir(parents=True, exist_ok=True)
    return d


@pytest.mark.parametrize('state', perf_fixtures.WALL_STATES)
def test_wall_shots(tmp_path, state):
    if not SHOT_PY.is_file():
        pytest.skip('SKIP: LAIATH_HEADLESS_SHOT not set (headless screenshot helper missing)')
    page = wall_page(tmp_path, state)
    html = page.read_text(encoding='utf-8')
    assert 'red dotted ring' in html, 'legend text missing from the page'
    out = _out_dir(tmp_path)
    for ph in PHASES:
        shot_page = page.with_name(f'shot-{ph}.html')
        shot_page.write_text(perf_layout._page_edit(js=_OPEN_JS % ph)(html), encoding='utf-8')
        url = shot_page.resolve().as_uri()  # no #hash: a hash scroll blanks the headless shot (see _OPEN_JS)
        name = f'wall-{state}-{ph}'
        png = out / f'{name}.png'
        r = subprocess.run([sys.executable, str(SHOT_PY), url, str(png), '--size', '1600,1400'],
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, f'{name}: shot.py exit {r.returncode}: {r.stderr.strip()[-200:]}'
        size = png.stat().st_size if png.is_file() else 0
        assert size > 10000, f'{name}: shot {png} only {size} bytes'
        print(f'SHOT {name} bytes={size} path={png.as_posix()}', flush=True)


def test_wall_table_open_shot(tmp_path):
    """STAB-3h: one shot of the power page's prefill chart with the collapsed `why filtered points are invalid` table
    forced open, so the table layout is checked by eye (`wall-power-table-open.png`). One shot.py run."""
    if not SHOT_PY.is_file():
        pytest.skip('SKIP: LAIATH_HEADLESS_SHOT not set (headless screenshot helper missing)')
    page = wall_page(tmp_path, 'power')
    html = page.read_text(encoding='utf-8')
    assert 'pf-cv-wall-tbl' in html, 'table class missing from the page'
    out = _out_dir(tmp_path)
    # the table is a child of the chart's `.pf-curve` box, so it is opened after the chart's ancestors; retried like _OPEN_JS
    js = _OPEN_JS % 'prefill' + (";(function(){var n=0,t=setInterval(function(){var e=document.getElementById('perf-curve-prefill'),"
                                 "d=e&&e.querySelector('details.pf-cv-wall-tbl');if(d){d.open=true;clearInterval(t);}else if(++n>20)clearInterval(t);},100);})();")
    sp = page.with_name('shot-table-open.html')
    sp.write_text(perf_layout._page_edit(js=js)(html), encoding='utf-8')
    png = out / 'wall-power-table-open.png'
    r = subprocess.run([sys.executable, str(SHOT_PY), sp.resolve().as_uri(), str(png), '--size', '1600,1400'],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, f'table-open: shot.py exit {r.returncode}: {r.stderr.strip()[-200:]}'
    size = png.stat().st_size if png.is_file() else 0
    assert size > 10000, f'table-open: shot {png} only {size} bytes'
    print(f'SHOT wall-power-table-open bytes={size} path={png.as_posix()}', flush=True)


# HOOK-CHANGE-TRIAGE 2026-12-20 the old check took the first strict-red pixel of the full shot, which is the orange
# `warnings:` header text (y 141-149), and sampled a circle around glyph strokes (0.1875); the ring dots themselves
# are antialiased dim red (~166,65,63) and mostly failed the strict predicate. The check now shoots an isolation copy
# of the page (only `.pf-cv-wall` visible) plus a solid-ring control and measures angular coverage per ring:
# measured dotted 0.54-0.63 (14-16 px), solid 1.0 (43-44 px), five rings each for the power fixture.
# verdict: TEST-WRONG
_ISO_CSS = 'body *{visibility:hidden!important} .pf-cv-wall{visibility:visible!important}'
_SOLID_CSS = ' .pf-cv-wall{stroke-dasharray:none!important}'


def _is_ring_px(p):
    """Ring stroke #e5534b or its antialiased blend on the dark page (g and b stay close; orange text has g >> b)."""
    return p[0] >= 120 and p[0] - p[1] >= 50 and p[0] - p[2] >= 50 and abs(p[1] - p[2]) < 40


def ring_coverages(png, bins=24):
    """Angular coverage (occupied fraction of `bins` angle bins around each ring centre) of every ring in `png`, a
    shot of the isolation page where only the wall rings are painted. A ring is a cluster of ring pixels (3 px bridge,
    so the dots of one ring join) with a square 6-16 px bbox and an empty centre. [] = no ring drawn."""
    import math
    from PIL import Image
    im = Image.open(png).convert('RGB')
    w, h = im.size
    px = im.load()
    red = {(x, y) for y in range(h) for x in range(w) if _is_ring_px(px[x, y])}
    seen, out = set(), []
    for p in sorted(red, key=lambda t: (t[1], t[0])):
        if p in seen:
            continue
        stack, comp = [p], []
        seen.add(p)
        while stack:
            x, y = stack.pop()
            comp.append((x, y))
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    q = (x + dx, y + dy)
                    if q in red and q not in seen:
                        seen.add(q)
                        stack.append(q)
        xs, ys = [c[0] for c in comp], [c[1] for c in comp]
        bw, bh = max(xs) - min(xs) + 1, max(ys) - min(ys) + 1
        cx, cy = (max(xs) + min(xs)) / 2.0, (max(ys) + min(ys)) / 2.0
        if not (6 <= bw <= 16 and 6 <= bh <= 16 and abs(bw - bh) <= 3) or (round(cx), round(cy)) in red:
            continue
        occ = {int((math.atan2(y - cy, x - cx) + math.pi) / (2 * math.pi) * bins) % bins for x, y in comp}
        out.append(len(occ) / bins)
    return out


def test_wall_ring_is_dotted(tmp_path):
    """Two shot.py runs of the power fixture: the isolation page (dotted rings as drawn) and a solid-ring control.
    Every dotted ring must cover 0.2-0.85 of its angle bins, every control ring >= 0.9, same ring count >= 1."""
    if not SHOT_PY.is_file():
        pytest.skip('SKIP: LAIATH_HEADLESS_SHOT not set (headless screenshot helper missing)')
    try:
        import PIL  # noqa: F401
    except ImportError:
        print('SKIP: PIL not importable, dotted ring check not run', flush=True)
        pytest.skip('SKIP: PIL not importable')
    out = _out_dir(tmp_path)
    page = wall_page(tmp_path, 'power')
    html = page.read_text(encoding='utf-8')
    cov = {}
    for name, css in (('dotted', _ISO_CSS), ('solid', _ISO_CSS + _SOLID_CSS)):
        sp = page.with_name(f'iso-{name}.html')
        sp.write_text(perf_layout._page_edit(css=css, js=_OPEN_JS % 'prefill')(html), encoding='utf-8')
        png = out / f'wall-iso-{name}.png'
        r = subprocess.run([sys.executable, str(SHOT_PY), sp.resolve().as_uri(), str(png), '--size', '1600,1400'],
                           capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, f'iso-{name}: shot.py exit {r.returncode}: {r.stderr.strip()[-200:]}'
        cov[name] = ring_coverages(png)
    print('RING-COVERAGE ' + ' '.join(f'{k}={[round(f, 2) for f in v]}' for k, v in cov.items()), flush=True)
    assert cov['dotted'], f'no wall ring drawn on the isolation page: {cov}'
    assert len(cov['solid']) == len(cov['dotted']), f'ring count differs between dotted and solid control: {cov}'
    assert all(f >= 0.9 for f in cov['solid']), f'solid control does not read as solid, metric not valid here: {cov}'
    for f in cov['dotted']:
        assert 0.2 < f < 0.85, f'ring coverage {f:.2f} is not dotted (solid control: {cov["solid"]})'
