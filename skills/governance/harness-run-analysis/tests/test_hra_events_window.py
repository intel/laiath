# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Windowed cold fold of a large, never-trimmed telemetry events file (hra_lib.since_offset / fold_lines `since`).
The expected counts come from the synthetic line list each test writes, never from the fold under test."""
import datetime
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import hra_lib  # noqa: E402

T_NOW = datetime.datetime(2026, 12, 2, 12, 0, 0, tzinfo=datetime.timezone.utc).timestamp()
DAY = 86400.0
PAD = 'x' * 400  # makes each line ~0.5 KB so the old part spans many binary-search grains


def _iso(t):
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat()


def _req(t, cost, pid='p'):
    return {'received_at': _iso(t + 2), 'event': 'api_request',
            'attributes': {'event.timestamp': _iso(t).replace('+00:00', 'Z'), 'prompt.id': pid, 'cost_usd': cost,
                           'pad': PAD}}


def _write(p, recs):
    p.write_text(''.join(json.dumps(r) + '\n' for r in recs), encoding='utf-8')


def _old_new(n_old=2000, n_new=7):
    old = [(T_NOW - 30 * DAY + i * 60.0, 1.0) for i in range(n_old)]   # 30 days ago: out of every window
    new = [(T_NOW + i * 10.0, 0.01 * (i + 1)) for i in range(n_new)]    # the current session
    return old, new


def _fold(p, since, key):
    return hra_lib.fold_lines([p], key, hra_lib._events_init, hra_lib._events_step, skip=hra_lib._EVENTS_SKIP,
                              since=since)


def test_since_offset_skips_old_lines(tmp_path):
    old, new = _old_new()
    p = tmp_path / 'events.ndjson'
    _write(p, [_req(t, c) for t, c in old + new])
    size = p.stat().st_size
    assert size > 16 * hra_lib._SINCE_GRAIN
    off = hra_lib.since_offset(p, T_NOW, size)
    assert 0 < off < size
    with open(p, 'rb') as fh:
        fh.seek(off - 1)
        assert fh.read(1) == b'\n'  # a line start
        rest = fh.read().splitlines()
    assert len(rest) == len(new)  # exactly the lines received at or after since - margin
    cut = T_NOW - hra_lib.EVENTS_SINCE_MARGIN_S
    assert all(hra_lib._ts(json.loads(r)['received_at']) >= cut for r in rest)


def test_since_offset_zero_when_first_line_in_window_or_unstamped(tmp_path):
    _, new = _old_new()
    p = tmp_path / 'events.ndjson'
    _write(p, [_req(t, c) for t, c in new])
    assert hra_lib.since_offset(p, T_NOW, p.stat().st_size) == 0
    q = tmp_path / 'other.ndjson'
    q.write_text('{"event": "api_request"}\n' * 5000, encoding='utf-8')
    assert hra_lib.since_offset(q, T_NOW, q.stat().st_size) == 0
    assert hra_lib.since_offset(tmp_path / 'missing.ndjson', T_NOW, 10) == 0


def _bounded_since_offset(p, since):
    """Run since_offset in a daemon thread joined with a 10 s timeout; fail instead of hanging."""
    import threading
    out = []
    th = threading.Thread(target=lambda: out.append(hra_lib.since_offset(p, since, p.stat().st_size)), daemon=True)
    th.start()
    th.join(10)
    assert not th.is_alive(), 'since_offset did not terminate'
    return out[0]


def test_since_offset_two_lines_first_old_returns_second(tmp_path):
    p = tmp_path / 'events.ndjson'
    _write(p, [_req(T_NOW - 30 * DAY, 1.0), _req(T_NOW, 0.5)])
    first_len = len(p.read_bytes().split(b'\n', 1)[0]) + 1
    assert _bounded_since_offset(p, T_NOW) == first_len


def test_since_offset_all_old_small_file_terminates(tmp_path):
    p = tmp_path / 'events.ndjson'
    _write(p, [_req(T_NOW - 30 * DAY + i * 60.0, 1.0) for i in range(100)])
    assert p.stat().st_size < 2 * hra_lib._SINCE_GRAIN
    off = _bounded_since_offset(p, T_NOW)
    assert 0 <= off < p.stat().st_size


def test_fold_with_since_counts_only_window_and_refolds_for_earlier(tmp_path):
    old, new = _old_new()
    p = tmp_path / 'events.ndjson'
    _write(p, [_req(t, c) for t, c in old + new])
    st = _fold(p, T_NOW, 'win-a')
    assert round(sum(r.cost for r in st['reqs']), 6) == round(sum(c for _, c in new), 6)
    # append one more in-window line: incremental, still only the window
    with open(p, 'a', encoding='utf-8') as fh:
        fh.write(json.dumps(_req(T_NOW + 500, 0.5)) + '\n')
    st = _fold(p, T_NOW, 'win-a')
    assert round(sum(r.cost for r in st['reqs']), 6) == round(sum(c for _, c in new) + 0.5, 6)
    # an earlier `since` (and no `since`) refolds and sees the older lines
    st = _fold(p, None, 'win-a')
    assert len(st['reqs']) == len(old) + len(new) + 1
    # a later since than the entry was folded for keeps the superset entry (no refold)
    st = _fold(p, T_NOW + 100, 'win-a')
    assert len(st['reqs']) == len(old) + len(new) + 1


def test_load_run_window_only_with_events_window(tmp_path):
    old, new = _old_new()
    ev = tmp_path / 'events.ndjson'
    _write(ev, [_req(t, c) for t, c in old + new])
    main = tmp_path / 'main.jsonl'
    _write(main, [{'type': 'user', 'timestamp': _iso(T_NOW).replace('+00:00', 'Z'), 'uuid': 'u1',
                   'message': {'role': 'user', 'content': 'hi'}}])
    hra_lib._FOLD.clear()
    win = hra_lib.load_run({'main_jsonl': str(main), 'events': str(ev), 'events_window': True})
    assert len(win.reqs) == len(new)
    hra_lib._FOLD.clear()
    full = hra_lib.load_run({'main_jsonl': str(main), 'events': str(ev)})
    assert len(full.reqs) == len(old) + len(new)
