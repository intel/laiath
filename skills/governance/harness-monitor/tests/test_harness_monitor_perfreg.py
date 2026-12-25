# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP3 / V12: collect-time regression on a generated fixed fixture (cold vs warm round, bounded: no spawns)."""
import importlib.util
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
sys.path.insert(0, str(HM))
import collect  # noqa: E402
import server  # noqa: E402

spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)

MAIN_LINES = 20000   # ~20 MB main transcript
SUB_LINES = 1000     # per subagent (10 of them)
APPENDED = 25
PAD = 'x' * 900


def _pad(path, start, n, t0):
    recs = []
    for i in range(n):
        t = t0 + i * 0.01
        recs.append(mf._asst(t, f'pad_{start}_{i}', [{'type': 'text', 'text': PAD + str(i)}]) if i % 2
                    else mf._user(t, PAD + str(i)))
    with open(path, 'a', encoding='utf-8', newline='') as f:
        f.write(mf._jl(recs))


def _round(args):
    t = time.time()
    collect.build_snapshot(collect.load_ctx(args))
    return (time.time() - t) * 1000.0


def test_collect_regression(tmp_path):
    now = time.time()
    paths = mf.build(tmp_path, 'debugging', now)
    main = Path(paths['main'])
    subs = sorted((main.parent / mf.SID / 'subagents').glob('*.jsonl'))
    assert subs
    t0 = now - 3000.0
    _pad(main, 'm', MAIN_LINES, t0)
    for i in range(10):
        _pad(subs[i % len(subs)], f's{i}', SUB_LINES, t0 + 1000)
    args = server.parse_args(['--home', str(tmp_path / 'home'), '--laiath', str(tmp_path / 'laiath'),
                              '--artifacts', str(tmp_path / 'artifacts'), '--out', str(tmp_path / 'out'),
                              '--issue', '123', '--build', '9', '--run-url', 'http://j/9', '--env', 'ptl-linux',
                              '--model', 'm', '--timeout-h', '2', '--cost-limit', '50',
                              '--path-map', f'/work/laiath={tmp_path / "laiath"},/work/home={tmp_path / "home"}'])
    hra = collect.hra_lib
    hra._FOLD.clear()
    before = hra.FOLD_STATS['lines']
    cold = _round(args)
    cold_lines = hra.FOLD_STATS['lines'] - before
    assert cold_lines >= MAIN_LINES
    _pad(main, 'late', APPENDED, now - 100.0)
    before = hra.FOLD_STATS['lines']
    base = {k: v['lines'] for k, v in hra.FOLD_STATS['by_key'].items()}
    warm = _round(args)
    delta = hra.FOLD_STATS['lines'] - before
    print(f'cold_ms={cold:.0f} warm_ms={warm:.0f} cold_lines={cold_lines} warm_lines={delta}')
    # each reader key parses at most the appended lines; none re-reads the 20 MB
    per_key = {k: v['lines'] - base.get(k, 0) for k, v in hra.FOLD_STATS['by_key'].items()}
    assert max(per_key.values()) == APPENDED and all(0 <= v <= APPENDED for v in per_key.values()), per_key
    assert delta == sum(per_key.values()) and 0 < delta <= 2 * APPENDED, (delta, per_key)
    # warm (~170 ms) is mostly fixed snapshot cost, ~0.22 x cold: best of 3 warm rounds so one scheduler stall under
    # full-suite load does not flip the ratio (the line counts above already prove no re-read)
    warm = min(warm, _round(args), _round(args))
    assert warm <= 0.25 * cold, (cold, warm)
