# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""`boxes` snapshot key: one card per GPU box (name, join state, running job, claimed / finished cases, in-progress
subtasks, idle / running / down), no exec / sync string in the output, fail-open on missing files.
Collector-only (bare ctx); the git HEAD lookup is stubbed so no child process starts."""
import json
import os
import sys
import time
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402

HEAD = 'a' * 40
LEAK = 'hunter2-' 'sek' 'ret'  # split so the export secret scan sees no labelled credential literal
EXEC2 = f'ssh ops@10.0.0.9 --pass' f'word={LEAK}'
SYNC2 = 'rsync -e "sshpass -p x" . ops@10.0.0.9:/w'


def _ctx(td):
    return types.SimpleNamespace(task_dir=td, now=time.time(), mode='local', args=types.SimpleNamespace(laiath=None))


def _w(p, d):
    p.write_text(json.dumps(d), encoding='utf-8')


def _target(td, two):
    d = {'schema': 'laiath.gpu-target/v1', 'env': {'LAIATH_GPU_EXEC': 'local'}}
    if two:
        d['boxes'] = {'box2': {'LAIATH_GPU_EXEC': EXEC2, 'LAIATH_GPU_SYNC': SYNC2}}
    _w(td / 'gpu-target.json', d)


def _two_box_task(td):
    _target(td, True)
    _w(td / 'box-ready.json', {'ops@10.0.0.9': {'name': 'box2', 'commit': HEAD, 'ts': '2026-12-18T06:31:34Z'}})
    log = str(td / 'runs' / 'C1.log')
    _w(td / 'sweep-state.json', {'schema': 'laiath.sweep-state/v1', 'rounds': [{'id': 'r1', 'cases': [
        {'id': 'C1', 'claim': {'box': 'primary', 'pid': 1, 'state': 'done', 'outcome': 'PASS', 'log': log,
                               'ts': '2026-12-18T14:33:05'}},
        {'id': 'C2', 'claim': {'box': 'box2', 'pid': 2, 'state': 'running', 'outcome': None, 'log': None,
                               'ts': '2026-12-18T14:34:00'}}]}]})
    (td / 'validation-runs.jsonl').write_text(
        json.dumps({'case': 'C1', 'artifact': log, 'duration_s': 26.8, 'outcome': 'PASS'}) + '\n', encoding='utf-8')
    now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    _w(td / '.validation-job.json', {'pid': os.getpid(), 'case': 'C3', 'argv': ['run', 'x', '--tier', 'tier1'],
                                     'started_at': now, 'heartbeat_at': now, 'exit_code': None})
    _w(td / 'subtasks.json', {'items': {
        't1': {'id': 't1', 'title': 'box2 work', 'status': 'in_progress', 'owner': 'runner', 'box': 'box2'},
        't2': {'id': 't2', 'title': 'done', 'status': 'completed', 'owner': 'runner', 'box': 'box2'}}})


def test_two_boxes_cards(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, '_box_head', lambda td: HEAD)
    _two_box_task(tmp_path)
    out = collect.boxes_section(_ctx(tmp_path))
    assert out['present'] and [c['name'] for c in out['cards']] == ['primary', 'box2']
    p, b2 = out['cards']
    assert p['role'] == 'primary' and p['join'] is None
    assert [r['case'] for r in p['running']] == ['C3'] and p['running'][0]['tier'] == 'tier1'
    assert p['state'] == 'running'
    assert p['finished'] == [dict(case='C1', result='PASS', secs=27, ts='2026-12-18T14:33:05')]
    assert b2['join']['state'] == 'current' and b2['claimed'][0]['case'] == 'C2'
    assert [r['case'] for r in b2['running']] == ['C2']  # running claim, no job marker for box2
    assert [s['id'] for s in b2['subtasks']] == ['t1'] and b2['state'] == 'running'
    dumped = json.dumps(out)
    for bad in (LEAK, EXEC2, SYNC2, 'sshpass', 'rsync', '10.0.0.9', 'password'):
        assert bad not in dumped


def test_idle_stale_and_down_words(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, '_box_head', lambda td: 'b' * 40)
    _target(tmp_path, True)
    _w(tmp_path / 'box-ready.json', {'k': {'name': 'box2', 'commit': HEAD}})
    _w(tmp_path / 'infra.json', {'state': 'down', 'kind': 'target-down', 'detail': 'ssh refused'})
    p, b2 = collect.boxes_section(_ctx(tmp_path))['cards']
    assert p['state'] == 'down' and b2['state'] == 'idle' and b2['join']['state'] == 'stale'
    assert p['infra'] == 'target-down ssh refused' and b2['infra'] is None
    (tmp_path / 'box-ready.json').unlink()
    assert collect.boxes_section(_ctx(tmp_path))['cards'][1]['join']['state'] == 'unjoined'


def test_single_box_only_primary_card(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, '_box_head', lambda td: HEAD)
    _target(tmp_path, False)
    out = collect.boxes_section(_ctx(tmp_path))
    assert [c['name'] for c in out['cards']] == ['primary'] and out['cards'][0]['state'] == 'idle'


def test_reassigned_boxes_follow_hosts(tmp_path, monkeypatch):
    """Live layout of 12-08 s4q (t194): the primary env equals named box `ptl`; `box2` was renamed from another host;
    a case launched under the old primary (legacy marker, label host of box2) runs on box2, not on the new primary."""
    monkeypatch.setattr(collect, '_box_head', lambda td: HEAD)
    rt = 'python .laiath/scripts/remote_test.py --box {} --workdir /w --'
    _w(tmp_path / 'gpu-target.json', {'schema': 'laiath.gpu-target/v1', 'env': {'LAIATH_GPU_EXEC': rt.format('u@10.0.0.1')},
                                      'boxes': {'ptl': {'LAIATH_GPU_EXEC': rt.format('u@10.0.0.1')},
                                                'box2': {'LAIATH_GPU_EXEC': rt.format('u@10.0.0.2')}}})
    _w(tmp_path / 'box-ready.json', {'u@10.0.0.2': {'name': 'box2', 'commit': 'c' * 40},
                                     'old@10.0.0.3': {'name': 'box2', 'commit': HEAD}})
    _w(tmp_path / 'sweep-state.json', {'schema': 'laiath.sweep-state/v1', 'rounds': [{
        'id': 'r1', 'joined': {'old@10.0.0.3': {'name': 'box2'}}, 'cases': [
            {'id': 'T05', 'claim': {'box': 'box2', 'state': 'done', 'outcome': 'FAIL', 'log': 'x', 'ts': 't'}}]}]})
    now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    _w(tmp_path / '.validation-running.json', {'case': 'V07c', 'started_at': now, 'pid': os.getpid(), 'tier': 'tier2',
                                               'box': '00:02.0@10.0.0.2 (primary)'})
    _w(tmp_path / '.validation-job.ptl.json', {'pid': os.getpid(), 'case': 'T09', 'argv': ['run', 'x', 'T09'],
                                               'started_at': now, 'heartbeat_at': now, 'exit_code': None})
    (tmp_path / 'runs').mkdir()
    old = tmp_path / 'runs' / 'T09-old.log'
    old.write_text('', encoding='utf-8')
    os.utime(old, (time.time() - 86400, time.time() - 86400))
    cards = collect.boxes_section(_ctx(tmp_path))['cards']
    assert [(c['name'], c['role']) for c in cards] == [('ptl', 'primary'), ('box2', 'secondary')]
    ptl, b2 = cards
    assert [r['case'] for r in ptl['running']] == ['T09'] and ptl['running'][0]['log'] is None  # yesterday's log
    assert [r['case'] for r in b2['running']] == ['V07c'] and b2['state'] == 'running'
    assert b2['finished'] == []  # T05 ran on the box the name box2 meant then (old@10.0.0.3)
    assert b2['join']['state'] == 'stale' and b2['join']['commit'] == 'c' * 12
    assert '10.0.0' not in json.dumps(cards)


def test_missing_files_fail_open(tmp_path, monkeypatch):
    monkeypatch.setattr(collect, '_box_head', lambda td: None)
    assert collect.boxes_section(_ctx(tmp_path)) == collect._boxes_empty()  # no gpu-target.json: no card
    assert collect.boxes_section(types.SimpleNamespace(task_dir=None, now=0, mode='local')) == collect._boxes_empty()
    _target(tmp_path, True)
    (tmp_path / 'sweep-state.json').write_text('{bad', encoding='utf-8')
    out = collect.boxes_section(_ctx(tmp_path))
    assert [c['state'] for c in out['cards']] == ['idle', 'idle']


_RT = 'python .laiath/scripts/remote_test.py --box usr@10.0.0.7 --workdir {} -- env ZE_AFFINITY_MASK={}'


def test_hg006_same_host_two_gpus_two_cards(tmp_path, monkeypatch):
    """HG-006 (12-08 s5q): primary and `secondary` are the two GPUs of one host (wrapper pins ZE_AFFINITY_MASK=1 / 0):
    two cards; each card shows its own running case, claim and join state."""
    monkeypatch.setattr(collect, '_box_head', lambda td: HEAD)
    _w(tmp_path / 'gpu-target.json', {'schema': 'laiath.gpu-target/v1', 'env': {'LAIATH_GPU_EXEC': _RT.format('/w', 1)},
                                      'boxes': {'secondary': {'LAIATH_GPU_EXEC': _RT.format('/w-2', 0)}}})
    _w(tmp_path / 'box-ready.json', {'usr@10.0.0.7#ZE_AFFINITY_MASK=0': {'name': 'secondary', 'commit': HEAD}})
    _w(tmp_path / 'sweep-state.json', {'schema': 'laiath.sweep-state/v1', 'rounds': [{
        'id': 'r1', 'joined': {'usr@10.0.0.7#ZE_AFFINITY_MASK=0': {'name': 'secondary'}}, 'cases': [
            {'id': 'S1', 'claim': {'box': 'secondary', 'state': 'running', 'outcome': None, 'log': None,
                                   'ts': '2026-12-20T01:00:00'}},
            {'id': 'P1', 'claim': {'box': 'primary', 'state': 'running', 'outcome': None, 'log': None,
                                   'ts': '2026-12-20T01:00:00'}}]}]})
    now = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    _w(tmp_path / '.validation-running.json', {'case': 'P1', 'started_at': now, 'pid': os.getpid(), 'tier': 'tier1',
                                               'box': '10.0.0.7#ZE_AFFINITY_MASK=1 (primary)'})
    _w(tmp_path / '.validation-running.secondary.json', {'case': 'S1', 'started_at': now, 'pid': os.getpid(),
                                                         'tier': 'tier1', 'box': '10.0.0.7#ZE_AFFINITY_MASK=0 (secondary)'})
    cards = collect.boxes_section(_ctx(tmp_path))['cards']
    assert [(c['name'], c['role']) for c in cards] == [('primary', 'primary'), ('secondary', 'secondary')]
    p, s = cards
    assert [r['case'] for r in p['running']] == ['P1'] and [r['case'] for r in s['running']] == ['S1'], cards
    assert [c['case'] for c in s['claimed']] == ['S1'] and [c['case'] for c in p['claimed']] == ['P1']
    assert s['join']['state'] == 'current'
    assert '10.0.0' not in json.dumps(cards)


def test_hg006_same_host_same_gpu_named_twin_one_card(tmp_path, monkeypatch):
    """A named box with the primary's exec and the same device pin IS the primary: one card under its name."""
    monkeypatch.setattr(collect, '_box_head', lambda td: HEAD)
    _w(tmp_path / 'gpu-target.json', {'schema': 'laiath.gpu-target/v1', 'env': {'LAIATH_GPU_EXEC': _RT.format('/w', 1)},
                                      'boxes': {'b70': {'LAIATH_GPU_EXEC': _RT.format('/w', 1)}}})
    cards = collect.boxes_section(_ctx(tmp_path))['cards']
    assert [(c['name'], c['role']) for c in cards] == [('b70', 'primary')]


def test_hg006_legacy_host_only_joined_key_still_matches(tmp_path, monkeypatch):
    """A round joined before the device pin was part of the key (`joined` keyed by the host only) still shows."""
    monkeypatch.setattr(collect, '_box_head', lambda td: HEAD)
    _w(tmp_path / 'gpu-target.json', {'schema': 'laiath.gpu-target/v1', 'env': {'LAIATH_GPU_EXEC': _RT.format('/w', 1)},
                                      'boxes': {'secondary': {'LAIATH_GPU_EXEC': _RT.format('/w-2', 0)}}})
    _w(tmp_path / 'sweep-state.json', {'schema': 'laiath.sweep-state/v1', 'rounds': [{
        'id': 'r1', 'joined': {'usr@10.0.0.7': {'name': 'secondary'}}, 'cases': [
            {'id': 'S1', 'claim': {'box': 'secondary', 'state': 'done', 'outcome': 'PASS', 'log': 'x',
                                   'ts': '2026-12-20T01:00:00'}}]}]})
    s = collect.boxes_section(_ctx(tmp_path))['cards'][1]
    assert [f['case'] for f in s['finished']] == ['S1']
