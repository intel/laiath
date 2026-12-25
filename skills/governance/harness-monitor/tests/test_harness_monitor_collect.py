# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""L02/L05: harness-monitor collector core (header, path map, transcript helpers, read-only guard)."""
import builtins
import importlib.util
import io
import os
import re
import sys
from argparse import Namespace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NOW = 1_800_000_000.0
HM = ROOT / 'scripts'

sys.path.insert(0, str(HM))
import collect  # noqa: E402

spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)


def _args(root, **kw):
    d = dict(home=root / 'home', laiath=root / 'laiath', artifacts=root / 'artifacts', dump=None, work=None,
             path_map=f'/work/laiath={root / "laiath"},/work/home={root / "home"}', now=NOW, issue=123, build=9,
             run_url='http://j/9', env='ptl-linux', model='m', timeout_h='2', cost_limit='50')
    d.update(kw)
    return Namespace(**d)


def _ctx(tmp_path, scenario='debugging'):
    mf.build(tmp_path, scenario, NOW)
    return collect.load_ctx(_args(tmp_path))


def test_header_cost_matches_billed(tmp_path):
    ctx = _ctx(tmp_path)
    ev = []
    import json
    for ln in (tmp_path / 'home/.claude/telemetry_local/events.ndjson').read_text(encoding='utf-8').splitlines():
        d = json.loads(ln)
        if d['event'] == 'api_request':
            ev.append(d['attributes'])
    real = round(sum(a['cost_usd'] for a in ev if a['query_source'] not in collect.AUX_SOURCES), 4)
    allc = round(sum(a['cost_usd'] for a in ev), 4)
    h = collect.header(ctx)
    assert h['cost_usd'] == real > 0
    assert h['cost_usd_incl_aux'] == allc and allc > real
    assert h['compactions'] == 0
    assert h['cases_total'] == 6 and h['cases_pass'] == 4 and h['gate_clear'] is False
    assert h['head_commit'] == 'abc124' and h['pending_records'] == 2
    assert h['resolve_state'] == 'running' and h['task'] == mf.TASK
    assert [a['type'] for a in h['current_agents']] == ['debug']
    assert h['last_activity_age_s'] == 0
    assert h['stop_reason'] is None
    fin = collect.header(_ctx(tmp_path / 'f', 'finished'))
    assert fin['resolve_state'] == 'ended' and fin['stop_reason'] == 'completed'
    assert fin['gate_clear'] is True and fin['current_agents'] == []


def _set_subagent_model(root, aid, model):
    """Rewrite the assistant records of one written subagent transcript to `model` (main keeps its id)."""
    import json
    p = root / 'home' / '.claude' / 'projects' / mf.PROJ / mf.SID / 'subagents' / f'agent-{aid}.jsonl'
    st = p.stat()
    out = []
    for ln in p.read_text(encoding='utf-8').splitlines():
        r = json.loads(ln)
        if r.get('type') == 'assistant':
            r['message']['model'] = model
        out.append(json.dumps(r, sort_keys=True) + '\n')
    p.write_text(''.join(out), encoding='utf-8', newline='')
    os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))  # keep the "running" mtime


def test_current_agents_carry_model(tmp_path):
    mf.build(tmp_path, 'debugging', NOW)
    _set_subagent_model(tmp_path, 'adbg2', 'local-coder')
    h = collect.header(collect.load_ctx(_args(tmp_path)))
    assert h['main_model'] == 'claude-opus'
    rows = h['current_agents']
    assert [(r['type'], r['model']) for r in rows] == [('debug', 'local-coder')]
    assert set(rows[0]) == {'type', 'model', 'desc', 'running_s'}


def test_current_agents_model_hybrid_run_config(tmp_path):
    import json
    mf.build(tmp_path, 'debugging', NOW)
    _set_subagent_model(tmp_path, 'adbg2', 'Qwen3.8-27B')
    art = tmp_path / 'artifacts'
    art.mkdir(parents=True, exist_ok=True)
    (art / 'run_config.json').write_text(json.dumps(
        {'schema': 'harness-run-config/v1', 'auto_compact_window': 96000, 'model': 'sonnet',
         'llm_backend': 'hybrid', 'local_model': 'qwen3.8-27b', 'local_agents': ['debug']}), encoding='utf-8')
    ctx = collect.load_ctx(_args(tmp_path))
    assert (collect._run_config(ctx) or {}).get('llm_backend') == 'hybrid'
    snap = collect.build_snapshot(ctx)
    h = snap['header']
    assert h['main_model'] == 'claude-opus'
    assert [(r['type'], r['model']) for r in h['current_agents']] == [('debug', 'Qwen3.8-27B')]


def test_path_map_container_and_windows():
    pm = '/work/laiath=C:/tmp/fx/laiath,/work/home=C:\\tmp\\fx\\home'
    assert collect.map_path('/work/laiath/.laiath/x', pm) == Path('C:/tmp/fx/laiath/.laiath/x')
    assert collect.map_path('/work/home/.claude/p.jsonl', pm) == Path('C:\\tmp\\fx\\home/.claude/p.jsonl')
    assert collect.map_path('\\work\\laiath\\a', pm) == Path('C:/tmp/fx/laiath/a')
    assert collect.map_path('/work/laiath', pm) == Path('C:/tmp/fx/laiath')
    assert collect.map_path('/work/laiathX/a', pm) == Path('/work/laiathX/a')
    assert collect.map_path('/other/a', pm) == Path('/other/a')
    assert collect.map_path('/work/x', None) == Path('/work/x')


def _tree(root):
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in sorted(Path(root).rglob('*')) if p.is_file()}


def test_collector_is_read_only(tmp_path, monkeypatch):
    mf.build(tmp_path, 'debugging', NOW)
    before = _tree(tmp_path)
    real_open = builtins.open

    def guard(file, mode='r', *a, **k):
        if any(c in str(mode) for c in 'wax+'):
            raise AssertionError(f'write open: {file} {mode}')
        return real_open(file, mode, *a, **k)

    monkeypatch.setattr(builtins, 'open', guard)
    monkeypatch.setattr(io, 'open', guard)
    ctx = collect.load_ctx(_args(tmp_path))
    snap = collect.build_snapshot(ctx)
    monkeypatch.undo()
    assert snap['schema'] == 'harness-monitor/v1' and not snap['warnings']
    assert _tree(tmp_path) == before


def test_missing_sources_give_empty_sections(tmp_path):
    (tmp_path / 'home').mkdir()
    ctx = collect.load_ctx(_args(tmp_path))
    snap = collect.build_snapshot(ctx)
    for k in ('header', 'flow', 'subtasks', 'validation', 'problems', 'debug_graph'):
        assert k in snap, k
    h = snap['header']
    assert h['resolve_state'] == 'waiting' and h['current_agents'] == [] and h['cases_total'] == 0
    assert h['cost_usd'] is None and h['cost_source'] is None and h['task'] is None and h['gate_clear'] is None
    assert snap['subtasks'] == dict(present=False, rows=[])
    assert snap['validation']['committed'] == dict(present=False, rows=[])
    assert snap['problems'] == [] and snap['debug_graph']['present'] is False
    assert all(n['state'] in ('idle', 'skipped') for n in snap['flow']['nodes'] if n['group'] != 'external')
    # a failing section builder is caught and reported
    old = collect.SECTIONS
    collect.SECTIONS = [('header', lambda c: 1 / 0)]
    try:
        s2 = collect.build_snapshot(ctx)
    finally:
        collect.SECTIONS = old
    assert s2['header']['resolve_state'] == 'waiting' and any('header' in w for w in s2['warnings'])


def test_transcript_helpers(tmp_path):
    ctx = _ctx(tmp_path)
    run = ctx.run
    main = run.agents['MAIN']
    assert collect.is_main(main) and not collect.is_main(run.agents['adbg2'])
    assert collect.agent_path(ctx, 'MAIN') == Path(ctx.layout['main_jsonl'])
    assert collect.agent_path(ctx, 'nope') is None
    p = collect.agent_path(ctx, 'aimpl1')
    assert p.name == 'agent-aimpl1.jsonl'
    assert collect.first_prompt(p) == 'SUBTASK: t3\nWP-BRIEF: .laiath/tasks/09-99-demo/wp/WP1.md'
    assert collect.first_prompt(None) == '' and collect.first_prompt(tmp_path / 'missing') == ''
    assert collect.first_prompt(collect.agent_path(ctx, 'adbg1')) == 'debug C02 failure'
    assert collect.handback(run.agents['adbg1']).startswith('Observed: wrong output')
    assert collect.handback(run.agents['adbg2']) is None
    assert collect.handback(main) is None
    running = [a for a, ag in run.agents.items()
               if collect.agent_running(ag, collect.agent_path(ctx, a), ctx.now)]
    assert 'adbg2' in running and 'adbg1' not in running
    # stale transcript (no handback, old mtime) is not running
    import os
    pp = collect.agent_path(ctx, 'adbg2')
    os.utime(pp, (NOW - 700, NOW - 700))
    assert not collect.agent_running(run.agents['adbg2'], pp, NOW)
    assert not collect.agent_running(run.agents['adbg2'], None, NOW)


def test_dump_without_work_uses_default_temp_dir():
    dump = Path(os.environ.get('LAIATH_HARNESS_DUMP') or '.laiath/tmp/no-real-dump-set')
    if not dump.is_dir() or sys.version_info < (3, 12):
        pytest.skip('real dump absent or py<3.12')
    ctx = collect.load_ctx(Namespace(dump=str(dump), work=None, home=None, laiath=None, artifacts=None,
                                     path_map=None, now=NOW, issue=1, build=7, run_url=None, env='e', model='m',
                                     timeout_h='10', cost_limit='100'))
    assert not any('no transcripts' in w for w in ctx.warnings)
    assert collect.header(ctx)['cost_usd'] > 0


def test_dump_without_transcripts_warns(tmp_path):
    ctx = collect.load_ctx(Namespace(dump=str(tmp_path), work=str(tmp_path / 'w'), home=None, laiath=None,
                                     artifacts=None, path_map=None, now=NOW))
    assert any('no transcripts' in w for w in ctx.warnings)


def test_local_mode_task_warning(tmp_path):
    mf.build(tmp_path, 'debugging', NOW)
    pd = tmp_path / 'proj'
    pd.mkdir()
    ctx = collect.load_ctx(_args(tmp_path, projects_dir=str(pd), task_dir=str(tmp_path / 'laiath')))
    assert any('--task only selects' in w for w in ctx.warnings)


def test_default_work_tracks_archive_identity(tmp_path):
    import os
    art = tmp_path / 'artifacts'
    art.mkdir()
    assert collect.default_work(tmp_path) == collect.default_work(tmp_path)
    tar = art / 'resolve_session_full.tar.gz'
    tar.write_bytes(b'aaa')
    w1 = collect.default_work(tmp_path)
    assert w1 == collect.default_work(tmp_path)
    tar.write_bytes(b'bbbbbb')
    os.utime(tar, ns=(1_000_000_000, 2_000_000_000))
    assert collect.default_work(tmp_path) != w1


def test_extract_failure_keeps_main_jsonl(tmp_path, monkeypatch):
    (tmp_path / 'resolve_session.jsonl').write_text('{}', encoding='utf-8')
    (tmp_path / 'resolve_meta.json').write_text('{}', encoding='utf-8')
    real = collect.hra_lib.find_layout

    def fake(dump, work, extract=True):
        if extract:
            raise RuntimeError('boom')
        return real(dump, work, extract=False)
    monkeypatch.setattr(collect.hra_lib, 'find_layout', fake)
    ctx = collect.load_ctx(Namespace(dump=str(tmp_path), work=None, home=None, laiath=None, artifacts=None,
                                     path_map=None, now=NOW))
    assert ctx.layout.get('main_jsonl')
    assert any(w.startswith('layout:') for w in ctx.warnings)


def _dump_ns(dump, **kw):
    d = dict(dump=str(dump), work=None, home=None, laiath=None, artifacts=None, path_map=None, now=NOW)
    d.update(kw)
    return Namespace(**d)


def test_default_work_old_identities_are_cleaned(tmp_path, monkeypatch):
    import os
    monkeypatch.setenv('LAIATH_TMP_ROOT', str(tmp_path / 'tmp'))
    tmpd = tmp_path / 'tmp' / 'harness-monitor'
    tmpd.mkdir(parents=True)
    dump = tmp_path / 'dump'
    dump.mkdir()
    (dump / 'resolve_session.jsonl').write_text('{}', encoding='utf-8')
    (dump / 'resolve_meta.json').write_text('{}', encoding='utf-8')
    import tarfile
    tar = dump / 'resolve_session_full.tar.gz'
    src = tmp_path / 'member.txt'
    src.write_text('x')
    with tarfile.open(tar, 'w:gz') as tf:
        tf.add(src, arcname='member.txt')
    os.utime(tar, ns=(1_000_000_000, 1_000_000_000))
    collect.load_ctx(_dump_ns(dump))
    first = collect.default_work(dump)
    assert (Path(first) / '.hm_dump').read_text(encoding='utf-8') == str(dump.resolve())
    other = tmpd / 'harness_monitor_work_other'
    other.mkdir()
    (other / '.hm_dump').write_text('/some/other/dump', encoding='utf-8')
    bad = tmpd / 'harness_monitor_work_bad'
    bad.mkdir()
    (bad / '.hm_dump').write_bytes(bytes([255]))
    bare = tmpd / 'harness_monitor_work_bare'
    bare.mkdir()
    os.utime(tar, ns=(2_000_000_000, 2_000_000_000))
    stale_partial = Path(first + '.partial-zz')
    stale_partial.mkdir()
    ctx2 = collect.load_ctx(_dump_ns(dump))
    assert not any(w.startswith('layout:') for w in ctx2.warnings)
    second = collect.default_work(dump)
    assert second != first
    left = {p.name for p in tmpd.glob('harness_monitor_work_*')}
    assert left == {Path(second).name, other.name, bare.name, bad.name}
    # explicit --work: nothing created or removed
    before = {p.name for p in tmpd.iterdir()}
    explicit = tmp_path / 'ew'
    collect.load_ctx(_dump_ns(dump, work=str(explicit)))
    assert {p.name for p in tmpd.iterdir()} == before
    assert not (explicit / '.hm_dump').exists()
