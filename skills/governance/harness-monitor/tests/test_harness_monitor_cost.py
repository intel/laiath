# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Cost source rule: telemetry when scoped requests exist, else transcript usage x price table, else null."""
import importlib.util
import json
import sys
import time
from argparse import Namespace
from collections import defaultdict
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
sys.path.insert(0, str(HM))
import collect  # noqa: E402
import local_monitor as lm  # noqa: E402
import pricing  # noqa: E402

spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)

import shutil  # noqa: E402

pytestmark = pytest.mark.parametrize('local', [True, False], ids=['local', 'ci'])


def _args(root, local):
    if local:
        repo = root / 'laiath'
        return Namespace(home=str(root / 'home'), laiath=str(repo),
                         projects_dir=str(root / 'home' / '.claude' / 'projects' / lm.project_slug(repo)),
                         task_dir=root / 'laiath' / '.laiath' / 'tasks' / mf.TASK, artifacts=None, dump=None, work=None, now=None, path_map=None, env='local')
    return Namespace(home=str(root / 'home'), laiath=str(root / 'laiath'), artifacts=str(root / 'artifacts'),
                     dump=None, work=None, now=None, env='ptl-linux',
                     path_map=f'/work/laiath={root / "laiath"},/work/home={root / "home"}')


def _build(tmp_path, local):
    root = tmp_path / 'fx'
    mf.build(root, 'debugging', time.time())
    if local:
        shutil.copytree(root / 'home' / '.claude' / 'projects' / mf.PROJ,
                        root / 'home' / '.claude' / 'projects' / lm.project_slug(root / 'laiath'))
        tdir = root / 'laiath' / '.laiath' / 'tasks' / mf.TASK  # local mode reads <task_dir>/subtasks.json
        tdir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(root / 'home' / '.claude' / 'harness_resolve' / 'subtasks_123.json', tdir / 'subtasks.json')
    return root


def _ctx(root, local):
    return collect.load_ctx(_args(root, local))


def _events(root):
    return root / 'home' / '.claude' / 'telemetry_local' / 'events.ndjson'


def _transcripts(root, local):
    proj = lm.project_slug(root / 'laiath') if local else mf.PROJ
    return sorted((root / 'home' / '.claude' / 'projects' / proj).rglob('*.jsonl'))


def _est_by_file(root, local, skip_model=None):
    """{file stem: est cost}, computed straight from the jsonl (unique mids, per-field max)."""
    out = defaultdict(float)
    for f in _transcripts(root, local):
        mids = {}
        for ln in f.read_text(encoding='utf-8').splitlines():
            m = json.loads(ln).get('message') or {}
            u = m.get('usage')
            if not (m.get('id') and u):
                continue
            row = (m.get('model'), u.get('input_tokens') or 0, u.get('output_tokens') or 0,
                   u.get('cache_read_input_tokens') or 0, u.get('cache_creation_input_tokens') or 0)
            old = mids.get(m['id'])
            mids[m['id']] = row if old is None else (row[0],) + tuple(max(a, b) for a, b in zip(old[1:], row[1:]))
        for model, i, o, cr, cc in mids.values():
            if model == skip_model:
                continue
            out[f.stem] += pricing.est_cost(model, i, o, cr, cc, 0)
    return out


def test_estimate_when_events_missing(tmp_path, local):
    root = _build(tmp_path, local)
    _events(root).unlink()
    ctx = _ctx(root, local)
    h = collect.header(ctx)
    exp = round(sum(_est_by_file(root, local).values()), 4)
    assert h['cost_source'] == 'estimate' and exp > 0
    assert h['cost_usd'] == h['cost_usd_incl_aux'] == pytest.approx(exp, abs=1e-4)
    assert h['cost_unpriced'] == []
    assert 'cost: telemetry absent; estimated from transcript usage x price table' in ctx.warnings


def test_estimate_when_events_empty(tmp_path, local):
    root = _build(tmp_path, local)
    _events(root).write_text('', encoding='utf-8')
    h = collect.header(_ctx(root, local))
    assert h['cost_source'] == 'estimate' and h['cost_usd'] > 0


def test_estimate_when_events_out_of_scope(tmp_path, local):
    if not local:
        pytest.skip('local time-window scoping only')
    root = _build(tmp_path, local)
    ev = _events(root)
    rows = [json.loads(ln) for ln in ev.read_text(encoding='utf-8').splitlines()]
    for r in rows:
        r['attributes']['event.timestamp'] = '2000-01-01T00:00:00.000Z'
        if r['event'] == 'api_request':
            r['attributes']['prompt.id'] = 'old'
    ev.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    h = collect.header(_ctx(root, local))
    assert h['cost_source'] == 'estimate' and h['cost_usd'] > 0


def test_telemetry_when_events_present(tmp_path, local):
    root = _build(tmp_path, local)
    ctx = _ctx(root, local)
    h = collect.header(ctx)
    rows = [json.loads(ln)['attributes'] for ln in _events(root).read_text(encoding='utf-8').splitlines()
            if json.loads(ln)['event'] == 'api_request']
    assert h['cost_source'] == 'telemetry' and h['cost_unpriced'] == []
    assert h['cost_usd'] == round(sum(a['cost_usd'] for a in rows if a['query_source'] not in collect.AUX_SOURCES), 4)
    assert h['cost_usd_incl_aux'] == round(sum(a['cost_usd'] for a in rows), 4)
    assert not any('estimated' in w for w in ctx.warnings)


def test_unpriced_model_excluded(tmp_path, local):
    root = _build(tmp_path, local)
    _events(root).unlink()
    sub = next(f for f in _transcripts(root, local) if f.stem.startswith('agent-'))
    sub.write_text(sub.read_text(encoding='utf-8').replace('claude-opus', 'claude-fable-5-1'), encoding='utf-8')
    ctx = _ctx(root, local)
    h = collect.header(ctx)
    assert h['cost_source'] == 'estimate' and h['cost_unpriced'] == ['claude-fable-5-1']
    assert h['cost_usd'] == pytest.approx(sum(_est_by_file(root, local, 'claude-fable-5-1').values()), abs=1e-4)
    assert any('unpriced: claude-fable-5-1' in w for w in ctx.warnings)


def test_subtask_cost_uses_estimate(tmp_path, local):
    root = _build(tmp_path, local)
    _events(root).unlink()
    ctx = _ctx(root, local)
    assert collect.header(ctx)['cost_source'] == 'estimate'
    est = _est_by_file(root, local)
    rows = collect.subtask_rows(ctx)['rows']
    priced = [r for r in rows if r['cost_usd'] is not None]
    assert priced
    expected = {round(v, 4) for k, v in est.items() if k.startswith('agent-')}
    for r in priced:
        assert r['cost_usd'] in expected or r['cost_usd'] == round(sum(
            v for k, v in est.items() if k.startswith('agent-') and round(v, 4) in expected), 4)


def test_no_main_transcript_cost_null(tmp_path, local):
    root = _build(tmp_path, local)
    for f in (root / 'home' / '.claude' / 'projects').rglob('*.jsonl'):
        f.unlink()
    _events(root).unlink()
    ctx = _ctx(root, local)
    h = collect.header(ctx)
    assert h['cost_source'] is None and h['cost_usd'] is None and h['cost_usd_incl_aux'] is None
