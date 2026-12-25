# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

CHAIN = Path(__file__).resolve().parent / 'fixtures' / 'chain'
TEXT_KEYS = ('content', 'text', 'thinking', 'input')
SETS = ('positive_ca56', 'positive_ae8c', 'negative_resume', 'negative_clear',
        'negative_title_only', 'negative_other_cwd', 'missing_target')


def _recs(p):
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]


def test_chain_fixtures_sane():
    for name in SETS:
        d = CHAIN / name
        top = sorted(d.glob('*.jsonl'))
        assert top, name
        assert any(r.get('type') == 'continued-in' for p in top for r in _recs(p)), name
    files = list(CHAIN.rglob('*.jsonl')) + list(CHAIN.rglob('*.meta.json'))
    assert files
    for p in files:
        assert p.stat().st_size < 200_000, p
        recs = [json.loads(p.read_text(encoding='utf-8'))] if p.name.endswith('.meta.json') else _recs(p)
        for r in recs:
            for k in TEXT_KEYS:
                if k in r:
                    assert r[k] == 'x', (p, k)
    a, b = [(CHAIN / 'positive_ca56' / n / 'subagents' / 'agent-abbcd2bdd2f3ae7fe.jsonl').read_bytes()
            for n in ('845c820b-2915-49fd-ad94-117fe64f417c', 'ca56262d-6fdb-40b6-8d0b-1fc406f2fe56')]
    assert a == b
    other = _recs(CHAIN / 'negative_other_cwd' / 'ca56262d-6fdb-40b6-8d0b-1fc406f2fe56.jsonl')
    cwds = [r['cwd'] for r in other if 'cwd' in r]
    assert cwds and all(c == r'G:\other\proj' for c in cwds)


# ---- V04: session chain code ----
import os
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import collect  # noqa: E402

CW = r'C:\work\repo'


def _stage(tmp_path, name, order=None):
    """Copy a fixture set to tmp and give files increasing mtimes (later in `order` = newer)."""
    dst = tmp_path / name
    shutil.copytree(CHAIN / name, dst)
    files = sorted(dst.glob('*.jsonl'))
    if order:
        files = [dst / (s + '.jsonl') for s in order]
    t = 2_000_000_000
    for i, f in enumerate(files):
        os.utime(f, (t + i * 10, t + i * 10))
    return dst, files


def _wr(p, recs):
    p.write_text(''.join(json.dumps(r) + '\n' for r in recs), encoding='utf-8')


def _pair(tmp_path, *, cont=True, parent_ok=True, cwd_b=CW, b_exists=True, boundary=True):
    """Minimal synthesized a -> b; keyword args break exactly one condition."""
    d = tmp_path / 'pair'
    d.mkdir()
    a, b = d / 'aaaa.jsonl', d / 'bbbb.jsonl'
    recs = [{'type': 'user', 'uuid': 'u-a1', 'cwd': CW, 'timestamp': '2026-01-01T00:00:00Z'}]
    if cont:
        recs.append({'type': 'continued-in', 'sessionId': 'aaaa', 'continuedInSessionId': 'bbbb'})
    _wr(a, recs)
    brecs = [{'type': 'user', 'uuid': 'u-b1', 'cwd': cwd_b, 'timestamp': '2026-01-01T01:00:00Z'}]
    if boundary:
        brecs.insert(0, {'type': 'system', 'subtype': 'compact_boundary', 'uuid': 'u-b0', 'cwd': cwd_b,
                         'logicalParentUuid': 'u-a1' if parent_ok else 'u-b1', 'timestamp': '2026-01-01T01:00:00Z'})
    if b_exists:
        _wr(b, brecs)
    return a, b


def test_chain_positive_real(tmp_path):
    for name, a, b in (('positive_ca56', '845c820b-2915-49fd-ad94-117fe64f417c', 'ca56262d-6fdb-40b6-8d0b-1fc406f2fe56'),
                       ('positive_ae8c', 'ae8c47de-6132-4ed5-b6fd-febd1c36b48b', '8e60c1ab-c719-474b-ad62-3e48ef84117d')):
        d, _ = _stage(tmp_path, name, [a, b])
        assert collect.chain_link(d / (a + '.jsonl'), d / (b + '.jsonl'))
        assert [p.stem for p in collect.session_chain(d)] == [a, b]
        lay, _s = collect._live_layout(
            type('A', (), dict(projects_dir=str(d), home=None, laiath=None, artifacts=None, task_dir=None))(),
            collect.parse_path_map(''), [])
        assert [p.stem for p in lay['main_chain']] == [a, b] and lay['main_jsonl'].stem == b


def test_chain_multi_hop(tmp_path):
    a, b = '845c820b-2915-49fd-ad94-117fe64f417c', 'ca56262d-6fdb-40b6-8d0b-1fc406f2fe56'
    d, _ = _stage(tmp_path, 'positive_ca56', [a, b])
    bf = d / (b + '.jsonl')
    uid = next(r['uuid'] for r in _recs(bf) if r.get('uuid'))
    with open(bf, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps({'type': 'continued-in', 'sessionId': b, 'continuedInSessionId': 'cccc'}) + '\n')
    _wr(d / 'cccc.jsonl', [
        {'type': 'system', 'subtype': 'compact_boundary', 'uuid': 'u-c0', 'logicalParentUuid': uid, 'cwd': CW,
         'timestamp': '2026-10-18T00:00:00Z'}])
    os.utime(d / 'cccc.jsonl', (2_000_000_100,) * 2)
    os.utime(bf, (2_000_000_050,) * 2)
    os.utime(d / (a + '.jsonl'), (2_000_000_000,) * 2)
    assert [p.stem for p in collect.session_chain(d)] == [a, b, 'cccc']


def test_chain_head_when_predecessor_newer(tmp_path):
    a, b = '845c820b-2915-49fd-ad94-117fe64f417c', 'ca56262d-6fdb-40b6-8d0b-1fc406f2fe56'
    d, _ = _stage(tmp_path, 'positive_ca56', [b, a])  # predecessor `a` is the newest-mtime file
    assert [p.stem for p in collect.session_chain(d)] == [a, b]


def test_chain_link_table(tmp_path):
    a, b = _pair(tmp_path)
    assert collect.chain_link(a, b)
    for i, kw in enumerate((dict(cont=False), dict(parent_ok=False), dict(cwd_b=r'G:\other\proj'),
                            dict(b_exists=False), dict(boundary=False))):
        sub = tmp_path / f'v{i}'
        sub.mkdir()
        a, b = _pair(sub, **kw)
        assert not collect.chain_link(a, b), kw
    sub = tmp_path / 'case'
    sub.mkdir()
    a, b = _pair(sub, cwd_b='c:/work/repo')
    assert collect.chain_link(a, b)  # cwd compare is case-folded and slash-normalised


def test_chain_mtime_checked_before_facts(tmp_path, monkeypatch):
    a, b = _pair(tmp_path)
    old = a.parent / 'zzzz.jsonl'  # names b as its continuation, but is older than b's first timestamp
    _wr(old, [{'type': 'user', 'uuid': 'u-z1', 'cwd': CW, 'timestamp': '2025-01-01T00:00:00Z'},
              {'type': 'continued-in', 'sessionId': 'zzzz', 'continuedInSessionId': 'bbbb'}])
    os.utime(old, (1_000_000_000,) * 2)
    os.utime(a, (2_000_000_000,) * 2)
    os.utime(b, (2_000_000_010,) * 2)
    seen = []
    real = collect._chain_facts
    monkeypatch.setattr(collect, '_chain_facts', lambda p: seen.append(Path(p).stem) or real(p))
    assert [p.stem for p in collect.session_chain(a.parent)] == ['aaaa', 'bbbb']
    assert 'aaaa' in seen and 'zzzz' not in seen  # the cheap mtime test skips the old file's fold


def _single(tmp_path, name, newest):
    d, _ = _stage(tmp_path, name)
    os.utime(d / (newest + '.jsonl'), (2_100_000_000,) * 2)
    return collect.session_chain(d)


def test_chain_negative_clear(tmp_path):
    ch = _single(tmp_path, 'negative_clear', '381224c9-7417-4db5-b549-09bb803def7e')
    assert [p.stem[:8] for p in ch] == ['381224c9']


def test_chain_negative_resume(tmp_path):
    a, b = '6cd58f45-0c89-415d-a7f1-4c7ccb19dd99', '845c820b-2915-49fd-ad94-117fe64f417c'
    d, _ = _stage(tmp_path, 'negative_resume', [a, b])
    assert not collect.chain_link(d / (a + '.jsonl'), d / (b + '.jsonl'))
    assert [p.stem for p in collect.session_chain(d)] == [b]
    stamps = {r['timestamp'] for r in _recs(d / (a + '.jsonl'))
              if 'timestamp' in r and r.get('type') != 'continued-in'}
    assert stamps <= {r['timestamp'] for r in _recs(d / (b + '.jsonl')) if 'timestamp' in r}


def test_chain_negative_title_only(tmp_path):
    ch = _single(tmp_path, 'negative_title_only', '3542c715-ae03-4167-ba53-5fb341c4ecfc')
    assert [p.stem[:8] for p in ch] == ['3542c715']


def test_chain_negative_other_cwd(tmp_path):
    a, b = '845c820b-2915-49fd-ad94-117fe64f417c', 'ca56262d-6fdb-40b6-8d0b-1fc406f2fe56'
    d, _ = _stage(tmp_path, 'negative_other_cwd', [a, b])
    assert not collect.chain_link(d / (a + '.jsonl'), d / (b + '.jsonl'))
    assert [p.stem for p in collect.session_chain(d)] == [b]


# ---- V05: load_run over the chain ----
import importlib.util  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / 'harness-run-analysis' / 'scripts'))
import hra_lib  # noqa: E402

CAP = Path(__file__).resolve().parent / 'fixtures' / 'base_capture'
SA = ('845c820b-2915-49fd-ad94-117fe64f417c', 'ca56262d-6fdb-40b6-8d0b-1fc406f2fe56')


def _cap():
    spec = importlib.util.spec_from_file_location('base_capture_capture_v05', CAP / 'capture.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _asst(uid, mid, ts, tid=None, out=5):
    content = [{'type': 'tool_use', 'id': tid, 'name': 'Bash', 'input': {}}] if tid else [{'type': 'text', 'text': 'x'}]
    return {'type': 'assistant', 'uuid': uid, 'timestamp': ts,
            'message': {'id': mid, 'model': 'm', 'content': content,
                        'usage': {'input_tokens': 1, 'output_tokens': out}}}


def _two(tmp_path, a_recs, b_recs):
    d = tmp_path / 'ch'
    d.mkdir()
    a, b = d / 'aaaa.jsonl', d / 'bbbb.jsonl'
    _wr(a, a_recs)
    _wr(b, b_recs)
    return a, b


def test_load_run_single_unchanged(tmp_path):
    cap = _cap()
    hra_lib._FOLD.clear()
    want = json.loads((CAP / 'base_run.json').read_text(encoding='utf-8'))
    got = json.loads(cap.dump(cap.capture_run(tmp_path)))
    assert got == want
    assert sum(len(r['reqs']) for r in got.values()) >= 1 and any(r['events'] for r in got.values())
    for r in got.values():
        assert len(r['agents']) >= 2
        for a in r['agents'].values():
            assert {'segments', 'seq', 'usage', 'tools'} <= set(a)


def test_chain_uuid_dedup(tmp_path):
    a1 = _asst('u1', 'm1', '2026-01-01T00:00:01Z')
    a, b = _two(tmp_path, [a1, _asst('u2', 'm2', '2026-01-01T00:00:02Z')],
                [dict(a1), _asst('u3', 'm3', '2026-01-01T00:00:03Z'),
                 {'type': 'user', 'isCompactSummary': True, 'uuid': 'u4', 'timestamp': '2026-01-01T00:00:04Z',
                  'message': {'content': 'x'}}])
    hra_lib._FOLD.clear()
    run = hra_lib.load_run(dict(main_jsonl=b, main_chain=[a, b]))
    m = run.agents['MAIN']
    assert m._msg_ids == ['m1', 'm2', 'm3'] and m.tools['Bash'] == 0
    assert m.comp == 1 and len(m.usage) == 3
    assert m.t0 < m.t1 and run.t0 == m.t0
    # a record without uuid is never skipped; without main_chain only the newest file is read
    single = hra_lib.load_run(dict(main_jsonl=b))
    assert single.agents['MAIN']._msg_ids == ['m1', 'm3']


def test_chain_merges_subagents(tmp_path):
    a, b = SA
    d, _ = _stage(tmp_path, 'positive_ca56', [a, b])
    da, db = d / a / 'subagents', d / b / 'subagents'
    # a second agent only in the older dir
    shutil.copy(da / 'agent-abbcd2bdd2f3ae7fe.jsonl', da / 'agent-aonly.jsonl')
    shutil.copy(da / 'agent-abbcd2bdd2f3ae7fe.meta.json', da / 'agent-aonly.meta.json')
    hra_lib._FOLD.clear()
    run = hra_lib.load_run(dict(main_jsonl=d / (b + '.jsonl'), main_chain=[d / (a + '.jsonl'), d / (b + '.jsonl')],
                                subagent_dirs=[da, db]))
    assert sorted(k for k in run.agents if k != 'MAIN') == ['abbcd2bdd2f3ae7fe', 'aonly']
    one = hra_lib.load_run(dict(main_jsonl=d / (b + '.jsonl'), subagent_dir=db))
    assert run.agents['abbcd2bdd2f3ae7fe']._msg_ids == one.agents['abbcd2bdd2f3ae7fe']._msg_ids
    assert run.agents['abbcd2bdd2f3ae7fe'].segments == one.agents['abbcd2bdd2f3ae7fe'].segments  # read once
    assert run.agents['abbcd2bdd2f3ae7fe'].t1 == one.agents['abbcd2bdd2f3ae7fe'].t1
    assert run.agents['abbcd2bdd2f3ae7fe'].tools == one.agents['abbcd2bdd2f3ae7fe'].tools
    assert run.agents['abbcd2bdd2f3ae7fe'].t0 == one.agents['abbcd2bdd2f3ae7fe'].t0


def _ev(sid, pid, ts, cost, mid=None):
    a = {'event.timestamp': ts, 'prompt.id': pid, 'session.id': sid, 'cost_usd': cost}
    out = [{'event': 'api_request', 'attributes': a}]
    if mid:
        out.append({'event': 'api_response_body', 'attributes': {'event.timestamp': ts, 'prompt.id': pid,
                                                                  'message.id': mid}})
    return out


def test_chain_events_attributed(tmp_path):
    a, b = _two(tmp_path, [_asst('u1', 'm_old', '2026-01-01T00:00:01.000Z', tid='t_old')],
                [_asst('u2', 'm_new', '2026-01-01T00:00:05.000Z')])
    ev = tmp_path / 'events.jsonl'
    rows = (_ev('aaaa', 'p1', '2026-01-01T00:00:01.000Z', 0.5, 'm_old') +
            _ev('bbbb', 'p2', '2026-01-01T00:00:05.000Z', 0.25, 'm_new') +
            [{'event': 'tool_result', 'attributes': {'event.timestamp': '2026-01-01T00:00:02.000Z',
                                                     'tool_use_id': 't_old'}}])
    ev.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    hra_lib._FOLD.clear()
    run = hra_lib.load_run(dict(main_jsonl=b, main_chain=[a, b], events=ev))
    assert [r.agent for r in run.reqs] == ['MAIN', 'MAIN'] and run.unattributed == 0
    assert run.events['tool_result'][0]['agent'] == 'MAIN'
    old_only = hra_lib.load_run(dict(main_jsonl=b, events=ev))
    assert old_only.reqs[0].agent is None  # without the chain the older message id is unknown


def test_chain_cost_sums_sessions(tmp_path):
    a, b = _two(tmp_path, [], [])
    ev = tmp_path / 'events.jsonl'
    ids = ('aaaaaaaa-0000-0000-0000-000000000001', 'bbbbbbbb-0000-0000-0000-000000000002')
    rows = (_ev(ids[0], 'p1', '2026-01-01T00:00:01.000Z', 0.5) + _ev(ids[1], 'p2', '2026-01-01T00:00:05.000Z', 0.25) +
            _ev('cccccccc-0000-0000-0000-000000000003', 'p3', '2026-01-01T00:00:06.000Z', 9.0))
    ev.write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    pa, pb = tmp_path / (ids[0] + '.jsonl'), tmp_path / (ids[1] + '.jsonl')
    pa.write_text('', encoding='utf-8')
    pb.write_text('', encoding='utf-8')
    Ctx = type('C', (), {})
    ctx = Ctx()
    ctx.layout = dict(main_jsonl=pb, events=ev)
    assert collect._session_cost(ctx) == (0.25, 0.25)
    ctx.layout = dict(main_jsonl=pb, main_chain=[pa, pb], events=ev)
    assert collect._session_cost(ctx) == (0.75, 0.75)


# ---- V06: MAIN readers over every chained session ----
from argparse import Namespace  # noqa: E402

import flow_state  # noqa: E402
import main_work  # noqa: E402


def _umsg(uid, ts, text, **kw):
    return dict({'type': 'user', 'uuid': uid, 'timestamp': ts, 'cwd': CW, 'message': {'content': text}}, **kw)


def _chain_dir(tmp_path, a_extra=(), b_extra=()):
    """aaaa -> bbbb (real link), each with one end-user message; bbbb newest."""
    d = tmp_path / 'proj'
    d.mkdir()
    a = [_umsg('u-a1', '2026-01-01T00:00:00Z', 'first request'), *a_extra,
         {'type': 'continued-in', 'sessionId': 'aaaa', 'continuedInSessionId': 'bbbb'}]
    b = [{'type': 'system', 'subtype': 'compact_boundary', 'uuid': 'u-b0', 'cwd': CW,
          'logicalParentUuid': 'u-a1', 'timestamp': '2026-01-01T01:00:00Z'},
         _umsg('u-b1', '2026-01-01T01:00:05Z', 'second request'), *b_extra]
    _wr(d / 'aaaa.jsonl', a)
    _wr(d / 'bbbb.jsonl', b)
    os.utime(d / 'aaaa.jsonl', (2_000_000_000,) * 2)
    os.utime(d / 'bbbb.jsonl', (2_000_000_010,) * 2)
    return d


def _ctx(d, **kw):
    args = Namespace(projects_dir=str(d), home=None, laiath=None, artifacts=None, task_dir=None, dump=None, work=None,
                     path_map='', now=1_900_000_000.0, issue=None, build=None, run_url=None, env=None, model=None,
                     timeout_h=None, cost_limit=None, **kw)
    return collect.load_ctx(args)


def test_chain_reader_collect(tmp_path):
    """mark_notified folds every chained file; agent_path resolves a pre-compact subagent."""
    done = {'type': 'user', 'uuid': 'u-a2', 'timestamp': '2026-01-01T00:10:00Z',
            'message': {'content': [{'type': 'tool_result', 'tool_use_id': 't1',
                                     'content': 'result agentId: ax1 done'}]}}
    d = _chain_dir(tmp_path, a_extra=[done])
    sub = d / 'aaaa' / 'subagents'
    sub.mkdir(parents=True)
    (sub / 'agent-ax1.jsonl').write_text('', encoding='utf-8')
    hra_lib._FOLD.clear()
    ctx = _ctx(d)
    assert [p.stem for p in collect.main_paths(ctx)] == ['aaaa', 'bbbb']
    assert collect.agent_path(ctx, 'ax1') == sub / 'agent-ax1.jsonl'
    run = Namespace(agents={'ax1': Namespace(notified_at=None, desc='', t0=None)})
    collect.mark_notified(run, ctx.layout['main_chain'])
    assert run.agents['ax1'].notified_at is not None
    run2 = Namespace(agents={'ax1': Namespace(notified_at=None, desc='', t0=None)})
    collect.mark_notified(run2, ctx.layout['main_jsonl'])  # newest only: the older signal is invisible
    assert run2.agents['ax1'].notified_at is None


def test_chain_reader_main_work(tmp_path):
    d = _chain_dir(tmp_path)
    ctx = _ctx(d)
    ev = main_work.user_events(collect.main_paths(ctx))
    assert [k for _t, k in ev] == ['message', 'message']
    assert len(main_work.user_events(ctx.layout['main_jsonl'])) == 1
    assert main_work.session_cwd(collect.main_paths(ctx)) == CW


def test_chain_reader_flow_state(tmp_path):
    d = _chain_dir(tmp_path)
    ctx = _ctx(d)
    flow = json.loads((Path(collect.__file__).parent / 'flow.json').read_text(encoding='utf-8'))
    res = flow_state.compute(ctx, flow)
    user = next(n for n in res['flow']['nodes'] if n.get('user_events'))
    assert user['user_events']['messages'] == 2 and user['runs'] == 2


def test_chain_reader_problems(tmp_path):
    """problems reach a pre-compact subagent only through agent_path over subagent_dirs."""
    d = _chain_dir(tmp_path)
    sub = d / 'aaaa' / 'subagents'
    sub.mkdir(parents=True)
    (sub / 'agent-ap1.jsonl').write_text('', encoding='utf-8')
    ctx = _ctx(d)
    assert ctx.layout['subagent_dir'] is None  # newest session has no subagents dir
    assert collect.agent_path(ctx, 'ap1') == sub / 'agent-ap1.jsonl'
    assert collect.agent_path(ctx, 'nope') is None


def test_chain_reader_runner_work(tmp_path):
    d = _chain_dir(tmp_path)
    for s in ('aaaa', 'bbbb'):
        (d / s / 'subagents').mkdir(parents=True)
    (d / 'aaaa' / 'subagents' / 'agent-ar1.jsonl').write_text('', encoding='utf-8')
    (d / 'bbbb' / 'subagents' / 'agent-ar2.jsonl').write_text('', encoding='utf-8')
    ctx = _ctx(d)
    assert collect.agent_path(ctx, 'ar1').parent.parent.name == 'aaaa'
    assert collect.agent_path(ctx, 'ar2').parent.parent.name == 'bbbb'


def test_elapsed_over_chain(tmp_path):
    d = _chain_dir(tmp_path)
    hra_lib._FOLD.clear()
    ctx = _ctx(d)
    t_old = collect._its('2026-01-01T00:00:00Z')
    assert ctx.resolve_start == t_old and ctx.run.t0 == t_old


def _touch(files, t=2_000_000_000):
    for i, f in enumerate(files):
        os.utime(f, (t + i * 10, t + i * 10))


def test_chain_multiple_targets_one_missing(tmp_path):
    """RT-12: a continued-in naming a missing stem first does not hide the valid target."""
    a, b = _pair(tmp_path)
    with open(a, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps({'type': 'continued-in', 'sessionId': 'aaaa', 'continuedInSessionId': 'aaaa-missing'}) + '\n')
    _touch([a, b])
    assert [p.stem for p in collect.session_chain(tmp_path / 'pair')] == ['aaaa', 'bbbb']


def test_chain_two_predecessors_warns(tmp_path):
    """RT-12: two valid predecessors are ambiguous: the chain stops at the current file with one warning."""
    a, b = _pair(tmp_path)
    a2 = a.with_name('aaa2.jsonl')
    _wr(a2, [{'type': 'user', 'uuid': 'u-a1', 'cwd': CW, 'timestamp': '2026-01-01T00:00:00Z'},
             {'type': 'continued-in', 'sessionId': 'aaa2', 'continuedInSessionId': 'bbbb'}])
    _touch([a, a2, b])
    w = []
    assert [p.stem for p in collect.session_chain(tmp_path / 'pair', w)] == ['bbbb']
    assert len(w) == 1 and 'predecessors' in w[0]


def test_chain_mutual_terminates(tmp_path):
    """RT-15: A<->B continued-in records terminate (the seen set bounds both walks)."""
    a, b = _pair(tmp_path)
    with open(b, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps({'type': 'continued-in', 'sessionId': 'bbbb', 'continuedInSessionId': 'aaaa'}) + '\n')
    _touch([a, b])
    assert [p.stem for p in collect.session_chain(tmp_path / 'pair')] == ['aaaa', 'bbbb']


def test_chain_predecessor_vanishes_after_glob(tmp_path, monkeypatch):
    a, b = _pair(tmp_path)
    ghost = a.parent / 'gggg.jsonl'
    _wr(ghost, [{'type': 'user', 'uuid': 'u-g1', 'cwd': CW, 'timestamp': '2026-01-01T00:00:00Z'}])
    os.utime(a, (2_000_000_000,) * 2)
    os.utime(b, (2_000_000_010,) * 2)
    real = collect._mtime
    calls = {}

    def mt(f):
        if Path(f).name == 'gggg.jsonl':  # present for the glob filter, gone by the predecessor loop
            calls['n'] = calls.get('n', 0) + 1
            return real(f) if calls['n'] <= 2 else None  # glob filter, max key
        return real(f)
    monkeypatch.setattr(collect, '_mtime', mt)
    assert [p.stem for p in collect.session_chain(a.parent)] == ['aaaa', 'bbbb']
    assert calls['n'] >= 2


def test_events_skip_as_in_production(tmp_path, monkeypatch):
    """Collector-format CRLF lines: the skip predicates drop only lines no fold needs, results are unchanged."""
    sid = 'aaaaaaaa-0000-0000-0000-000000000001'
    t = '2026-01-01T00:00:01.000Z'
    kept = {'api_request': {'event.timestamp': t, 'prompt.id': 'p1', 'session.id': sid, 'cost_usd': 0.5},
            'api_response_body': {'event.timestamp': t, 'prompt.id': 'p1', 'message.id': 'm1'},
            'tool_decision': {'tool_use_id': 't1', 'session.id': sid},
            'tool_result': {'tool_use_id': 't1', 'session.id': sid},
            'subagent_completed': {'tool_use_id': 't1', 'session.id': sid}}
    other = {'api_request_body': {'session.id': sid, 'cost_usd': 99}, 'user_prompt': {'session.id': sid},
             'tool_use': {'session.id': sid}}
    rows = [{'received_at': '2026-01-01T00:00:00Z', 'event': e, 'attributes': a} for e, a in {**kept, **other}.items()]
    ev = tmp_path / 'events.jsonl'
    ev.write_bytes(''.join(json.dumps(r) + '\r\n' for r in rows).encode('utf-8'))
    pa = tmp_path / (sid + '.jsonl')
    pa.write_text('', encoding='utf-8')
    layout = dict(main_jsonl=pa, events=ev)
    ctx = type('C', (), {})()
    ctx.layout = layout

    def run(skip):
        monkeypatch.setattr(hra_lib, '_EVENTS_SKIP', skip[0])
        monkeypatch.setattr(collect, '_COST_SKIP', skip[1])
        hra_lib._FOLD.clear()
        r = hra_lib.load_run(layout)
        return ({k: [dict(x) for x in v] for k, v in r.events.items()}, [x.cost for x in r.reqs],
                collect._session_cost(ctx))
    prod = (hra_lib._EVENTS_SKIP, collect._COST_SKIP)
    with_skip = run(prod)
    assert with_skip == run((None, None))
    ev_, costs, cost = with_skip
    assert sorted(ev_) == ['subagent_completed', 'tool_decision', 'tool_result'] and costs == [0.5]
    assert cost == (0.5, 0.5)
    # the production predicates keep exactly the wanted names and drop the others (CRLF tail included)
    raw = [x.encode() for x in (json.dumps(r) + '\r\n' for r in rows)]
    assert [bool(prod[0](x.strip())) for x in raw] == [e in other for e in {**kept, **other}]
    assert [bool(prod[1](x.strip())) for x in raw] == [e != 'api_request' for e in {**kept, **other}]
