# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A row's window starts at the child task's real start, not the previous row's finished; gap sessions are unbound."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
sys.path.insert(0, str(HERE))
import epic_view  # noqa: E402
from test_harness_monitor_epic_sessions import T, NOW, _entries, _build, _s, _sids  # noqa: E402


def _child(tmp_path, task, ts):
    d = tmp_path / task
    d.mkdir(parents=True, exist_ok=True)
    (d / 'entries.jsonl').write_text(json.dumps({'v': 1, 'op': 'add', 'ts': ts}) + '\n', encoding='utf-8')


def test_gap_session_is_unbound_row_starts_at_child_start(tmp_path):
    es = _entries()
    es[2]['task'] = 'tk2'
    _child(tmp_path, 'tk2', T + 1200)  # own work starts 10:20, previous row finished 10:10
    out = _build(tmp_path, [_s('gap', T + 720), _s('own', T + 1260)], entries=es)
    r = out['rows']
    assert r[2]['window'] == {'start': T + 1200, 'end': T + 1800}
    assert _sids(r[2]) == ['own']
    assert out['unbound']['sessions'] == 1  # 'gap' charged to neither row
    # positive control: without the child record the old rule charges the gap session to the row
    out2 = _build(tmp_path / 'none', [_s('gap', T + 720), _s('own', T + 1260)], entries=es)
    assert _sids(out2['rows'][2]) == ['gap', 'own']


def test_child_start_snaps_back_to_running_session(tmp_path):
    es = _entries()
    es[2]['task'] = 'tk2'
    _child(tmp_path, 'tk2', T + 1200)
    out = _build(tmp_path, [_s('run', T + 840, last=T + 1500)], entries=es)
    assert T + 839 < out['rows'][2]['window']['start'] < T + 840
    assert _sids(out['rows'][2]) == ['run'] and out['unbound']['sessions'] == 0


def test_open_row_real_start_and_fallback(tmp_path):
    es = _entries()
    es[3]['task'] = 'tk3'
    _child(tmp_path, 'tk3', T + 2400)
    out = _build(tmp_path, [_s('old', T + 1900), _s('new', T + 2500)], entries=es)
    assert out['rows'][3]['window'] == {'start': T + 2400, 'end': NOW}
    assert _sids(out['rows'][3]) == ['new'] and out['unbound']['sessions'] == 1
    assert out['rows'][0]['window'] == {'start': T, 'end': T + 600}  # no bookkeeping: previous finished
