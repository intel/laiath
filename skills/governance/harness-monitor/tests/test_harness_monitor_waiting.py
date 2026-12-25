# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""HG-005: the monitor WAITING indicator (header `waiting`, flow `waiting`) from open escalations and host-ready fails."""
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import harness_sim as hs  # noqa: E402
import server  # noqa: E402

mf = hs.mf
INDEX = HERE.parent / 'scripts' / 'static' / 'index.html'


def _ctx(sim, *extra):
    sim.flush()
    return collect.load_ctx(server.parse_args(['--out', str(sim.root / 'o'), '--once', *sim.args(*extra)]))


def _local_ctx(sim):
    """Local mode (--projects-dir) with the bound task's ledger at <task_dir>/subtasks.json, so task_scoped has a cut."""
    sim.flush()
    mf._wjson(sim.td / 'subtasks.json', dict(schema='laiath.subtasks/v1', next_id=len(sim.items) + 1, items=sim.items))
    return _ctx(sim, '--projects-dir', str(sim.root / 'home' / '.claude' / 'projects' / mf.PROJ))


def _ledger(sim, rows):
    p = sim.root / 'laiath' / '.laiath' / '.option-pipeline' / 'ledger.jsonl'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


def _row(did, session=None, headless=None, supersedes=None, **dec):
    d = dict(id=did, subject='May I use the GPU box?', escalated_to_user=True, user_only_reason='resource-access')
    d.update(dec)
    r = dict(v=1, ts=mf._iso(time.time()), session_id=session or mf.SID, decision=d)
    if headless is not None:
        r['headless'] = headless
    if supersedes:
        r['supersedes'] = supersedes
    return r


def _host(sim, fails=('model-dir',), exec_='ssh', checked_at=None, detail='x'):
    d = dict(
        schema='laiath.host-ready/v1', target=dict(os='linux', exec=exec_, ref='ops@box', source='user'),
        items=[dict(id=i, status='fail', detail=detail) for i in fails] + [dict(id='cargo', status='ok')])
    if checked_at is not None:
        d['checked_at'] = mf._iso(checked_at)
    mf._wjson(sim.td / 'host-ready.json', d)


def _waiting(sim):
    ctx = _ctx(sim)
    return collect.header(ctx)['waiting'], collect.flow_section(ctx)['waiting']


def test_open_escalation(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)  # gives the flow a position, so the waiting node is set
    _ledger(sim, [_row('d-gpu')])
    h, f = _waiting(sim)
    assert h[0]['kind'] == 'escalation' and h[0]['ref'] == 'd-gpu'
    assert h[0]['text'].startswith('user answer: May I use')
    assert f['node'] and f['reasons'] == h


def test_resolved_later_row(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    _ledger(sim, [_row('d-gpu'), _row('d-gpu', resolved_by='user')])
    assert _waiting(sim) == ([], None)


def test_superseded(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    _ledger(sim, [_row('d-gpu'), _row('d-gpu2', supersedes=['d-gpu'], escalated_to_user=False)])
    assert _waiting(sim) == ([], None)


def test_headless_authorization_not_waiting(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    _ledger(sim, [_row('d-auth', headless=True, user_only_reason='authorization')])
    assert _waiting(sim) == ([], None)


def test_other_session_ignored(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    _ledger(sim, [_row('d-gpu', session='99999999-8888-7777-6666-555555555555')])
    assert _waiting(sim) == ([], None)


def test_other_task_escalation_ignored(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    sim.subtask(1)  # the bound task's first ledger item at start+10 sets the task cut
    row = _row('d-gpu')
    row['ts'] = mf._iso(sim.start - 100)  # same session, but before the bound task began
    _ledger(sim, [row])
    ctx = _local_ctx(sim)
    assert ctx.mode == 'local' and abs(collect.task_scoped(ctx) - (sim.start + 10)) < 1
    assert [w for w in collect.header(ctx)['waiting'] if w['kind'] == 'escalation'] == []
    row['ts'] = mf._iso(sim.start + 100)  # control: the same row after the cut shows
    _ledger(sim, [row])
    ctx = _local_ctx(sim)
    assert [w['ref'] for w in collect.header(ctx)['waiting'] if w['kind'] == 'escalation'] == ['d-gpu']


def test_host_ready_fail(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    _host(sim, fails=('cargo-fetch',), detail='error: failed to download `yaml_serde v0.10.7`')
    h, f = _waiting(sim)
    assert [(r['kind'], r['ref']) for r in h] == [('host', 'cargo-fetch')]
    assert h[0]['text'] == 'box ops@box: cargo-fetch failed: error: failed to download yaml_serde v0.10.7'
    assert f['reasons'] == h


def test_host_stale_after_box_answer(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    _host(sim, checked_at=time.time() - 600)
    _ledger(sim, [_row('d-box', resolved_by='user')])
    assert _waiting(sim) == ([], None)


def test_host_kept_when_probe_newer(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    _host(sim, checked_at=time.time() + 600)
    _ledger(sim, [_row('d-box', resolved_by='user')])
    h, _f = _waiting(sim)
    assert [r['ref'] for r in h] == ['model-dir']


def test_host_kept_for_other_answer_kind(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    _host(sim, checked_at=time.time() - 600)
    _ledger(sim, [_row('d-auth', resolved_by='user', user_only_reason='authorization')])
    h, _f = _waiting(sim)
    assert [r['ref'] for r in h] == ['model-dir']


def test_host_target_unnamed(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    _host(sim, fails=(), exec_='unnamed')
    h, _f = _waiting(sim)
    assert h == [dict(kind='host', ref='target', text='no target box named')]


def test_neither_source(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    assert _waiting(sim) == ([], None)


def test_waiting_hidden_while_subtask_open(tmp_path):
    for status in ('pending', 'in_progress'):
        sim = hs.Sim(tmp_path / status, elapsed=3000)
        hs._plan_phase(sim)
        _ledger(sim, [_row('d-gpu')])
        sim.subtask(1, status='completed')
        sim.subtask(2, status=status)
        assert _waiting(sim) == ([], None), status


def test_waiting_shown_when_subtasks_done(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)
    _ledger(sim, [_row('d-gpu')])
    sim.subtask(1, status='completed')
    sim.subtask(2, status='cancelled')
    h, f = _waiting(sim)
    assert h[0]['ref'] == 'd-gpu' and f['reasons'] == h


def test_static_header_fields_has_waiting():
    m = re.search(r'var HEADER_FIELDS=\[([^\]]*)\]', INDEX.read_text(encoding='utf-8'))
    assert m and "'waiting'" in m.group(1)
