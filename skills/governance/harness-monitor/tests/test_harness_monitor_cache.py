# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Cache / fold tests for the harness monitor (WP0 part: the base capture is non-trivial)."""
import importlib.util
import json
from pathlib import Path

CAP = Path(__file__).resolve().parent / 'fixtures' / 'base_capture'


def _capture_module():
    spec = importlib.util.spec_from_file_location('base_capture_capture', CAP / 'capture.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_base_capture_nontrivial(tmp_path):
    run = json.loads((CAP / 'base_run.json').read_text(encoding='utf-8'))
    text = json.loads((CAP / 'base_text.json').read_text(encoding='utf-8'))
    assert run
    for name, r in run.items():
        assert len(r['agents']) >= 2, name
        assert r['t0'] and r['t_end'], name
    assert sum(len(r['reqs']) for r in run.values()) >= 1
    assert any(r['events'] for r in run.values())
    assert any(a['segments'] and a['seq'] for r in run.values() for a in r['agents'].values())
    assert any(v['last_text'] for v in text.values())
    assert any(t for v in text.values() for _p, t in v['text_before'])
    cap = _capture_module()
    # regenerating from the code under test must reproduce the committed json byte for byte
    assert cap.dump(cap.capture_run(tmp_path)).encode('utf-8') == (CAP / 'base_run.json').read_bytes()
    assert cap.dump(cap.capture_text(tmp_path)).encode('utf-8') == (CAP / 'base_text.json').read_bytes()


# ---------------------------------------------------------------- C-FOLD (WP1)

def _hra():
    return _capture_module().hra_lib


def _rec(i, text='x'):
    return json.dumps({'type': 'user', 'timestamp': '2027-01-15T07:00:%02d.000Z' % i, 'n': i, 'text': text}) + '\n'


def _fold_n(hra, p, key):
    return hra.fold_lines([p], key, lambda: [], lambda st, rec, i: st.append(rec['n']))


def test_fold_load_run_equal(tmp_path):
    cap = _capture_module()
    hra = cap.hra_lib
    hra._FOLD.clear()
    want = (CAP / 'base_run.json').read_bytes()
    assert cap.dump(cap.capture_run(tmp_path / 'a')).encode('utf-8') == want
    lines = hra.FOLD_STATS['lines']
    assert lines > 0
    # second call over the same files: served from the fold, identical result, nothing parsed again
    assert cap.dump(cap.capture_run(tmp_path / 'a')).encode('utf-8') == want
    assert hra.FOLD_STATS['by_key']['agent']['refolds'] == 0
    # after an append: warm result equals a cold fold of the grown files
    lay = cap.layouts(tmp_path / 'a')['make_fixture_debugging']
    cap.dump(cap.serialize_run(hra.load_run(lay)))
    with open(lay['main_jsonl'], 'a', encoding='utf-8', newline=chr(10)) as fh:
        fh.write(json.dumps({'type': 'user', 'timestamp': '2027-01-15T09:00:00.000Z',
                             'message': {'content': 'late'}}) + chr(10))
    warm = cap.dump(cap.serialize_run(hra.load_run(lay)))
    assert hra.FOLD_STATS['by_key']['agent']['refolds'] == 0
    hra._FOLD.clear()
    assert warm == cap.dump(cap.serialize_run(hra.load_run(lay)))


def test_fold_unchanged_no_parse(tmp_path):
    hra = _hra()
    p = tmp_path / 'u.jsonl'
    p.write_text(_rec(1) + _rec(2), encoding='utf-8', newline='\n')
    assert _fold_n(hra, p, 'k_unch') == [1, 2]
    n = hra.FOLD_STATS['by_key']['k_unch']['lines']
    assert _fold_n(hra, p, 'k_unch') == [1, 2]
    assert hra.FOLD_STATS['by_key']['k_unch']['lines'] == n == 2


def test_fold_parses_only_appended(tmp_path):
    hra = _hra()
    p = tmp_path / 'a.jsonl'
    p.write_text(_rec(1) + _rec(2), encoding='utf-8', newline='\n')
    _fold_n(hra, p, 'k_app')
    with open(p, 'a', encoding='utf-8', newline='\n') as fh:
        fh.write(_rec(3))
    assert _fold_n(hra, p, 'k_app') == [1, 2, 3]
    assert hra.FOLD_STATS['by_key']['k_app'] == {'lines': 3, 'refolds': 0}


def test_fold_partial_line_deferred(tmp_path):
    hra = _hra()
    p = tmp_path / 'p.jsonl'
    whole = _rec(2)
    p.write_text(_rec(1) + whole[:20], encoding='utf-8', newline='\n')
    assert _fold_n(hra, p, 'k_part') == [1]
    with open(p, 'a', encoding='utf-8', newline='\n') as fh:
        fh.write(whole[20:])
    assert _fold_n(hra, p, 'k_part') == [1, 2]
    assert hra.FOLD_STATS['by_key']['k_part'] == {'lines': 2, 'refolds': 0}


def test_fold_partial_last_line_no_newline(tmp_path):
    hra = _hra()
    p = tmp_path / 'n.jsonl'
    p.write_text(_rec(1) + _rec(2).rstrip('\n'), encoding='utf-8', newline='\n')  # complete JSON, no newline yet
    assert _fold_n(hra, p, 'k_nonl') == [1]
    with open(p, 'a', encoding='utf-8', newline='\n') as fh:
        fh.write('\n' + _rec(3))
    assert _fold_n(hra, p, 'k_nonl') == [1, 2, 3]
    assert hra.FOLD_STATS['by_key']['k_nonl'] == {'lines': 3, 'refolds': 0}


def test_fold_capped_at_checked_size(tmp_path, monkeypatch):
    hra = _hra()
    p = tmp_path / 'c.jsonl'
    p.write_text(_rec(1) + _rec(2), encoding='utf-8', newline='\n')
    st = hra._fold_stat(p)
    with open(p, 'a', encoding='utf-8', newline='\n') as fh:  # grows after the stat check
        fh.write(_rec(3) + _rec(4))
    cut = (st[0] + len(_rec(3)) // 2, st[1])  # the checked size ends mid-line of record 3
    real = hra._fold_stat
    monkeypatch.setattr(hra, '_fold_stat', lambda q: st if Path(q) == p else real(q))
    assert _fold_n(hra, p, 'k_cap') == [1, 2]
    monkeypatch.setattr(hra, '_fold_stat', lambda q: cut if Path(q) == p else real(q))
    assert _fold_n(hra, p, 'k_cap') == [1, 2]
    monkeypatch.setattr(hra, '_fold_stat', real)
    assert _fold_n(hra, p, 'k_cap') == [1, 2, 3, 4]
    assert hra.FOLD_STATS['by_key']['k_cap'] == {'lines': 4, 'refolds': 0}


def _ev(event, n):
    return json.dumps({'received_at': '2027-01-15T07:00:00Z', 'event': event, 'n': n}) + '\n'


def test_event_skip_predicate():
    skip = _hra().event_skip(('api_request', 'tool_result'))
    assert skip(_ev('tool_decision', 1).strip().encode())
    assert not skip(_ev('api_request', 1).strip().encode())
    assert not skip(_ev('tool_result', 1).strip().encode())
    # no collector prefix (other key order / spacing): never skipped, parsed fully
    assert not skip(json.dumps({'event': 'tool_decision', 'received_at': 'x'}).encode())
    assert not skip(b'{"received_at":"x","event":"tool_decision"}')
    assert not skip(b'not json')


def test_fold_skip_before_parse(tmp_path):
    hra = _hra()
    p = tmp_path / 'e.ndjson'
    other = json.dumps({'event': 'other', 'n': 4}) + '\n'  # unprefixed: reaches step, which sees it
    p.write_text(_ev('api_request', 1) + _ev('other', 2) + '{"received_at": "x", "event": "other", broken\n' +
                 _ev('tool_result', 3) + other, encoding='utf-8', newline='\n')
    skip = hra.event_skip(('api_request', 'tool_result'))
    got = hra.fold_lines([p], 'k_skip', lambda: [], lambda st, rec, i: st.append(rec['n']), skip=skip)
    assert got == [1, 3, 4]
    assert hra.FOLD_STATS['by_key']['k_skip']['lines'] == 3  # skipped lines are not parsed
    assert hra.fold_lines([p], 'k_noskip', lambda: [], lambda st, rec, i: st.append(rec['n'])) == [1, 2, 3, 4]


def test_fold_rewrite_refolds(tmp_path):
    hra = _hra()
    p = tmp_path / 'r.jsonl'
    p.write_text(_rec(1, 'aaaa') + _rec(2, 'bbbb'), encoding='utf-8', newline='\n')
    assert _fold_n(hra, p, 'k_rw') == [1, 2]
    # same-or-larger size but different prefix: not a pure append
    p.write_text(_rec(7, 'cccc') + _rec(8, 'dddd') + _rec(9), encoding='utf-8', newline='\n')
    assert _fold_n(hra, p, 'k_rw') == [7, 8, 9]
    assert hra.FOLD_STATS['by_key']['k_rw']['refolds'] == 1
    assert _fold_n(hra, p, 'k_rw_fresh') == [7, 8, 9]
    # truncation
    p.write_text(_rec(5), encoding='utf-8', newline='\n')
    assert _fold_n(hra, p, 'k_rw') == [5]
    assert hra.FOLD_STATS['by_key']['k_rw']['refolds'] == 2


# ---------------------------------------------------------------- C-TEXT and reader folds (WP2)

def _base_text():
    return json.loads((CAP / 'base_text.json').read_text(encoding='utf-8'))


def test_text_before_identical(tmp_path):
    cap = _capture_module()
    cap.hra_lib._FOLD.clear()
    want = _base_text()
    got = cap.capture_text(tmp_path)
    assert got.keys() == want.keys()
    n = 0
    for name, v in want.items():
        assert got[name]['text_before'] == v['text_before'], name
        n += sum(1 for _t, txt in v['text_before'] if txt)
    assert n >= 1


def test_last_text_identical(tmp_path):
    cap = _capture_module()
    cap.hra_lib._FOLD.clear()
    want = _base_text()
    for name, p in cap.transcripts(tmp_path).items():
        assert cap.collect.last_text(p) == want[name]['last_text'], name
    # the texts.jsonl edge file: whitespace-trimmed text, a no-timestamp record, a trailing tool_use-only record
    assert want['texts.jsonl']['last_text'] != ''
    assert want['texts.jsonl']['last_text'] == want['texts.jsonl']['last_text'].strip()


def test_text_before_one_scan(tmp_path):
    cap = _capture_module()
    hra, collect = cap.hra_lib, cap.collect
    hra._FOLD.clear()
    stats = hra.FOLD_STATS['by_key']
    stats.pop('texts', None)
    p = CAP / 'texts.jsonl'
    n_lines = sum(1 for ln in p.read_text(encoding='utf-8').splitlines() if ln.strip())
    for t in (1.0, 1e12, 1e12):
        collect.text_before(p, t)
    collect.last_text(p)
    assert stats['texts']['lines'] == n_lines
    collect.text_before(p, 1e12)
    collect.last_text(p)
    assert stats['texts']['lines'] == n_lines  # round 2: nothing parsed again


def test_reader_main_scans_once(tmp_path):
    cap = _capture_module()
    hra, collect = cap.hra_lib, cap.collect
    import main_work
    from types import SimpleNamespace
    hra._FOLD.clear()
    main = tmp_path / '1234.jsonl'
    recs = [{'type': 'user', 'timestamp': '2027-01-15T07:00:01.000Z', 'cwd': 'C:/w', 'sessionId': 'sess-x',
             'message': {'content': 'go'}},
            {'type': 'user', 'timestamp': '2027-01-15T07:00:09.000Z',
             'message': {'content': [{'type': 'tool_result', 'content': 'agentId: a1\nresult'}]}}]
    main.write_text(''.join(json.dumps(r) + '\n' for r in recs), encoding='utf-8', newline='\n')

    def round_():
        run = SimpleNamespace(agents={'a1': SimpleNamespace(desc='', t0=None, notified_at=None)})
        collect.mark_notified(run, main)
        ctx = SimpleNamespace(layout={'main_jsonl': main})
        return (run.agents['a1'].notified_at, collect._main_session_id(ctx), main_work.user_events(main),
                main_work.session_cwd(main))

    first = round_()
    assert first[0] is not None and first[1] == 'sess-x' and first[2] and first[3] == 'C:/w'
    stats = hra.FOLD_STATS['by_key']
    keys = ('notify', 'sid', 'userscan')
    before = {k: stats[k]['lines'] for k in keys}
    assert all(v > 0 for v in before.values())
    assert round_() == first
    assert {k: stats[k]['lines'] for k in keys} == before  # second round parsed 0 lines


def test_reader_testset_cached(tmp_path, monkeypatch):
    collect = _capture_module().collect
    collect._TESTSET_CACHE.clear()
    (tmp_path / 'validation-testset.yaml').write_text('cases:\n  - id: V1\n    title: t\n    tier: smoke\n',
                                                      encoding='utf-8')
    calls = []
    real = collect._parse_testset
    monkeypatch.setattr(collect, '_parse_testset', lambda p: calls.append(p) or real(p))
    for _ in range(5):
        assert list(collect._testset(tmp_path)) == ['V1']
    assert len(calls) == 1
    (tmp_path / 'validation-testset.yaml').write_text('cases:\n  - id: V1\n  - id: V2\n', encoding='utf-8')
    assert sorted(collect._testset(tmp_path)) == ['V1', 'V2']
    assert len(calls) == 2
