# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""The running case shows `running` in ONE validation table: the one its record lands in (build 75: V04 read `running`
in both "Validation - committed" and "Validation - uncommitted"). validation_status.py run records into
validation-pending.jsonl when `_pending_reasons` is non-empty (code edited in the case's scope, or an unpromoted
driver / testset edit), else into validation-runs.jsonl / validation-status.json."""
import json
import os
import shutil
from datetime import datetime, timezone
import sys
from argparse import Namespace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
sys.path.insert(0, str(HERE))
import collect  # noqa: E402
from test_harness_monitor_vpies import VS_SRC, NOW, env, _write, _rec  # noqa: E402,F401  (env = fixture)

INDEX = HERE.parent / 'scripts' / 'static' / 'index.html'


def _status(td, *ids):
    ents = [dict(id=i, title='t' + i, tier='smoke', state='fresh', last_outcome='PASS', fresh_pass_count=1,
                 passes_needed=1, last_run_at='2026-10-15T00:00:00+00:00') for i in ids]
    (td / 'validation-status.json').write_text(json.dumps(dict(taxonomy=dict(x=dict(y=ents)))), encoding='utf-8')


def _marker(td, case, **kw):
    (td / '.validation-running.json').write_text(json.dumps(dict(
        case=case, started_at=datetime.fromtimestamp(NOW - 60, timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'), pid=os.getpid(), cmd='echo', **kw)), encoding='utf-8')


def _val(repo, td):
    collect._VALID_CACHE.clear()
    collect._DEST_CACHE.clear()
    ctx = collect.Ctx(args=Namespace(laiath=repo), layout={}, run=Namespace(agents={}), task_dir=td, now=NOW,
                      path_map=[], mode='local')
    ctx.cache['flow'] = dict(flow=dict(nodes=[]), counters={})
    return collect.validation_rows(ctx)


def _running(v, table):
    return [r['id'] for r in v[table]['rows'] if r['running']] if v[table]['present'] else []


needs_vs = pytest.mark.skipif(not VS_SRC.is_file() or shutil.which('git') is None, reason='needs git + validation_status.py')


@needs_vs
def test_clean_tree_run_is_committed_only(env):
    repo, td = env
    _status(td, 'C01', 'C02')
    _marker(td, 'C01')
    v = _val(repo, td)
    assert v['running_case'] == 'C01' and v['running_in'] == 'committed'
    assert _running(v, 'committed') == ['C01'] and _running(v, 'pending') == []


@needs_vs
def test_fix_verify_run_on_edited_scope_is_uncommitted_only(env):
    """First fix-verify run after a promote: no pending record yet, the scope is edited -> uncommitted table only."""
    repo, td = env
    _status(td, 'C01', 'C02')
    _marker(td, 'C01')
    (repo / 'src' / 'a.txt').write_text('fix\n', encoding='utf-8')
    v = _val(repo, td)
    assert v['running_in'] == 'pending'
    assert _running(v, 'committed') == []
    assert v['pending']['present'] and v['pending']['rows'][0]['id'] == 'C01' and _running(v, 'pending') == ['C01']
    assert {r['id']: r['status'] for r in v['committed']['rows']}['C01'] == 'pass'  # committed row keeps its result


@needs_vs
def test_later_fix_verify_with_pending_record_is_uncommitted(env):
    """A later fix-verify run with a pending record on the tree: still uncommitted (never both tables)."""
    repo, td = env
    _status(td, 'C01', 'C02')
    (repo / 'src' / 'a.txt').write_text('fix\n', encoding='utf-8')
    _write(td, 'validation-pending.jsonl', [_rec(repo, td, pending_reason=['code'])])
    _marker(td, 'C01')
    v = _val(repo, td)
    assert _running(v, 'committed') == [] and _running(v, 'pending') == ['C01']


def test_child_failure_falls_back_to_pending_record(tmp_path, monkeypatch):
    """No validation_status.py in the monitored repo: a case with a pending record runs in the uncommitted table."""
    td = tmp_path / 'laiath' / '.laiath' / 'tasks' / 't1'
    td.mkdir(parents=True)
    _status(td, 'C01', 'C02')
    _marker(td, 'C01')
    v = _val(tmp_path / 'laiath', td)
    assert v['running_in'] == 'committed' and _running(v, 'committed') == ['C01'] and _running(v, 'pending') == []
    _write(td, 'validation-pending.jsonl', [dict(case='C01', outcome='FAIL', timestamp='2026-10-15T00:00:09+00:00')])
    v = _val(tmp_path / 'laiath', td)
    assert v['running_in'] == 'pending' and _running(v, 'committed') == [] and _running(v, 'pending') == ['C01']


def test_at_base_marker_is_committed(tmp_path, monkeypatch):
    td = tmp_path / 'laiath' / '.laiath' / 'tasks' / 't1'
    td.mkdir(parents=True)
    _status(td, 'C01')
    _write(td, 'validation-pending.jsonl', [dict(case='C01', outcome='FAIL', timestamp='2026-10-15T00:00:09+00:00')])
    _marker(td, 'C01', at_base=True)
    monkeypatch.setattr(collect, '_vs_child', 
                        lambda ctx, td, tag, *x: pytest.fail('at_base needs no tree check') if x else [])
    v = _val(tmp_path / 'laiath', td)
    assert v['running_in'] == 'committed' and _running(v, 'pending') == []


def test_resort_keeps_running_in_its_table(tmp_path, monkeypatch):
    """build_snapshot's in-debug re-sort puts the running case on top only where it runs."""
    rows = lambda *ids_running: [dict(id=i, running=r, last_run_at=n) for n, (i, r) in enumerate(ids_running)]
    v = dict(running_case='C01', running_in='pending', committed=dict(rows=rows(('C01', False), ('C02', False))),
             pending=dict(rows=rows(('C01', True), ('C03', False))))
    for k in ('committed', 'pending'):
        v[k]['rows'] = collect._newest_first(v[k]['rows'], debug={'C09': 1}, running=next(
            (r['id'] for r in v[k]['rows'] if r.get('running')), None))
    assert [r['id'] for r in v['committed']['rows']] == ['C02', 'C01']
    assert [r['id'] for r in v['pending']['rows']] == ['C01', 'C03']
    src = (HERE.parent / 'scripts' / 'collect.py').read_text(encoding='utf-8')
    assert "running=v['running_case']" not in src


def test_page_marks_running_from_the_row_flag_only():
    t = INDEX.read_text(encoding='utf-8')
    assert 'function isRun(r){return !!r.running;}' in t
    assert 'r.id===runCase' not in t
