# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Validation tables mark a case running on a secondary box (`.validation-running.<box>.json`), not only the primary one.
Collector-only (bare ctx); the working-tree child (`_vs_child`) is stubbed so no process starts."""
import json
import os
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402


def _ctx(td):
    return types.SimpleNamespace(task_dir=td, now=time.time(), mode='local', args=types.SimpleNamespace(laiath=None),
                                 run=None, layout={}, cache={}, warnings=[])


def _w(p, d):
    p.write_text(json.dumps(d), encoding='utf-8')


def _task(td, ids=('T05', 'T06')):
    entries = [{'id': i, 'title': i, 'state': 'fresh', 'last_outcome': 'PASS'} for i in ids]
    _w(td / 'validation-status.json', {'taxonomy': {'e2e': {'x': entries}}})


def _marker(td, box, case):
    name = collect._marker_name(box, 'running')
    now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    _w(td / name, {'pid': os.getpid(), 'case': case, 'started_at': now, 'box': box or 'primary'})


def _rows(out):
    return {r['id']: r for k in ('committed', 'pending') for r in out[k]['rows']}


def test_secondary_box_case_is_running(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, '_vs_child', lambda *a, **k: [])
    _task(tmp_path)
    _marker(tmp_path, 'box2', 'T05')
    _w(tmp_path / collect._marker_name('box2', 'job'), {'pid': os.getpid(), 'case': 'T05', 'exit_code': None})
    out = collect.validation_rows(_ctx(tmp_path))
    assert out['running_case'] == 'T05' and out['running_in'] == 'committed'
    rows = out['committed']['rows']
    assert rows[0]['id'] == 'T05' and rows[0]['running'] is True and rows[0]['running_box'] == 'box2'
    other = _rows(out)['T06']
    assert other['running'] is False and other['running_box'] is None


def test_both_boxes_running_different_cases(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, '_vs_child', lambda *a, **k: [])
    _task(tmp_path)
    _marker(tmp_path, None, 'T06')
    _marker(tmp_path, 'box2', 'T05')
    out = collect.validation_rows(_ctx(tmp_path))
    rows = _rows(out)
    assert rows['T06']['running'] and rows['T06']['running_box'] == 'primary'
    assert rows['T05']['running'] and rows['T05']['running_box'] == 'box2'
    assert {r['id'] for r in out['committed']['rows'][:2]} == {'T05', 'T06'}


def test_secondary_case_follows_run_dest(tmp_path, monkeypatch):
    # an uncommitted-edit run (child reports reasons) lands in the pending table, with the box tag
    monkeypatch.setattr(collect, '_vs_child', lambda ctx, td, tag, *a: ['code'] if tag == 'HMREASONS ' else [])
    collect._DEST_CACHE.clear()
    _task(tmp_path)
    _marker(tmp_path, 'box2', 'T05')
    out = collect.validation_rows(_ctx(tmp_path))
    assert out['running_in'] == 'pending'
    prow = {r['id']: r for r in out['pending']['rows']}['T05']
    assert prow['running'] is True and prow['running_box'] == 'box2'
    assert not any(r['running'] for r in out['committed']['rows'])


def test_running_row_box_comes_from_marker_not_last_record(tmp_path, monkeypatch):
    # the box roles swapped: V07c's last record ran on 143.24 as box2; 143.24 is now the primary running it
    monkeypatch.setattr(collect, '_vs_child', lambda *a, **k: [])
    old = {'exec': 'ops@192.0.2.10', 'bdf': '0000:00:02.0', 'name': 'box2'}
    prev = {'exec': 'ops@192.0.2.12', 'bdf': '0000:00:02.0', 'name': 'primary'}
    entries = [{'id': 'V07c', 'title': 'V07c', 'state': 'stale', 'last_outcome': 'PASS', 'box': old},
               {'id': 'T06', 'title': 'T06', 'state': 'fresh', 'last_outcome': 'PASS', 'box': old},
               {'id': 'T09', 'title': 'T09', 'state': 'fresh', 'last_outcome': 'PASS', 'box': prev}]
    _w(tmp_path / 'validation-status.json', {'taxonomy': {'e2e': {'x': entries}}})
    now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    _w(tmp_path / collect._marker_name(None, 'running'),
       {'pid': os.getpid(), 'case': 'V07c', 'started_at': now, 'box': '00:02.0@192.0.2.10 (primary)'})
    rows = _rows(collect.validation_rows(_ctx(tmp_path)))
    assert rows['V07c']['running'] and rows['V07c']['box'] == '00:02.0@192.0.2.10 (primary)'
    # finished rows keep the label of their own record, old primary box included
    assert rows['T06']['box'] == '00:02.0@192.0.2.10 (box2)'
    assert rows['T09']['box'] == '00:02.0@192.0.2.12 (primary)'


def test_box_column_uses_row_running_box():
    html = (Path(__file__).resolve().parent.parent / 'scripts' / 'static' / 'index.html').read_text(encoding='utf-8')
    line = [l for l in html.splitlines() if "{h:'box'" in l]
    assert len(line) == 1
    assert "r.running_box&&r.running_box!=='primary'" in line[0]
    assert "window.LIVE_BOX" in line[0] and "(running)" in line[0]
