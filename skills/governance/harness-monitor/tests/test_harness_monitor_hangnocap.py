# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""R26 R32 R34 (V16, WP9a + WP9b): exec-run / moment / graph-raw-log captures reach live_evidence.capture_rows; a long
hang with no usable capture is flagged `hang-no-capture:<case>`, a failed / partial / unknown `kind=moment` dump is
`moment-missing:<case>`, a resumed debug is credited with its earlier segments' capture (display only). Synthetic task
dirs and harness_sim transcripts, no spawn."""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import live_evidence  # noqa: E402
import problems  # noqa: E402
import test_harness_monitor_capturemiss as cm  # noqa: E402  (agent / record fixtures of the capture-miss tests)
import test_harness_monitor_segments as sg  # noqa: E402  (resumed-turn fixtures)

TS = '20261030T010203Z'
T0 = 1_800_000_000.0  # signal time of the long-hang tests
REASON = 'attach-failed/no-cap-sys-ptrace:copies-no-sudo'


@pytest.fixture
def task(tmp_path):
    d = tmp_path / '.laiath' / 'tasks' / 'T1'
    (d / 'runs').mkdir(parents=True)
    return d


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv('LAIATH_MONITOR_NOCAP_MIN', raising=False)


def _iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat()


def _write_records(task, recs):
    (task / 'validation-runs.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in recs), encoding='utf-8')


def _timeout_rec(case, t=T0, **extra):
    rec = dict(case=case, outcome='INCONCLUSIVE', timestamp=_iso(t),
               inconclusive_reason='timeout-no-stuck-evidence:quiet-progressing')
    rec.update(extra)
    return rec


def _ctx(task, minutes_after):
    return SimpleNamespace(task_dir=task, now=T0 + minutes_after * 60, warnings=[], path_map=None,
                           args=SimpleNamespace(laiath=None))


def _flagged(task, minutes_after):
    ctx = _ctx(task, minutes_after)
    rows = problems._hang_nocap_problems(ctx)
    assert not ctx.warnings
    return {r['id']: r for r in rows}


def test_exec_log_capture_reaches_live_evidence(task):
    cap = (task / 'runs' / f'exp-tagx-{TS}-capture').as_posix()
    (task / 'runs' / f'exp-tagx-{TS}.log').write_text(
        'exp output\n'
        f'[validation_status] CAPTURE kind=hang status=ok dir={cap} summary=- reason=hang\n'
        f'[validation_status] CAPTURE kind=moment status=ok dir={cap}/moment reason=- signals=1 moments=2 sites=1\n'
        f'EXEC-DONE rc=0 log={task.as_posix()}/runs/exp-tagx-{TS}.log\n', encoding='utf-8')
    rows = live_evidence.capture_rows(task, True)
    by_kind = {r['kind']: r for r in rows}
    assert set(by_kind) == {'hang', 'moment'}
    for r in rows:
        assert r['source'] == 'exec' and r['type'] == 'capture' and r['case'] == 'tagx' and r['status'] == 'ok'
    assert by_kind['hang']['dir'] == cap
    assert by_kind['moment']['dir'] == cap + '/moment'


def test_graph_raw_log_capture_row(task, tmp_path):
    raw = tmp_path / 'exp-20-raw.txt'
    cap = (task / 'runs' / f'V10-{TS}-capture').as_posix()
    raw.write_text(f'LIVE-CAPTURE kind=hang status=ok dir={cap}/evidence-1 summary=- reason=hang pid=7\n', encoding='utf-8')
    pending = tmp_path / 'exp-21-raw.txt'
    pending.write_text('LIVE-CAPTURE kind=hang status=ok dir=- summary=- reason=- pid=8\n', encoding='utf-8')
    (task / 'debug-graph.json').write_text(json.dumps({'bug': 'b', 'experiments': [
        {'id': 'exp-20', 'status': 'done', 'raw_data_path': str(raw)},
        {'id': 'exp-21', 'status': 'pending', 'raw_data_path': str(pending)}]}), encoding='utf-8')
    rows = live_evidence.capture_rows(task, False)
    assert len(rows) == 1
    r = rows[0]
    assert r['source'] == 'graph' and r['type'] == 'capture' and r['status'] == 'ok'
    assert r['case'] == 'V10' and r['dir'] == cap + '/evidence-1'
    # an explicit graph list and a path rewrite are honoured
    rows = live_evidence.capture_rows(task, False, graph_paths=[task / 'debug-graph.json'],
                                      map_path=lambda p: Path(str(p).replace('exp-20-raw', 'missing')))
    assert rows == []


def test_long_hang_no_capture_flagged(task, monkeypatch):
    log = task / 'runs' / f'V11-{TS}.log'
    log.write_text('[validation_status] TIMEOUT after 2520s state=quiet-progressing moved=1; no stuck evidence; '
                   'process tree killed\n', encoding='utf-8')
    os.utime(log, (T0, T0))
    ok_cap = dict(kind='hang', status='ok', dir=(task / 'runs' / f'V12-{TS}-capture').as_posix(), reason='hang')
    _write_records(task, [
        _timeout_rec('V10'),
        _timeout_rec('V12', capture=[ok_cap]),
        _timeout_rec('V13'),
        dict(case='V13', outcome='PASS', timestamp=_iso(T0 + 600))])
    sig = task / 'runs' / f'V14-{TS}.log'  # a driver-judged timeout: the TIMEOUT-SIGNAL line is the only hang signal (D46)
    sig.write_text('[validation_status] TIMEOUT-SIGNAL source=exit rc=143\n', encoding='utf-8')
    os.utime(sig, (T0, T0))
    long = _flagged(task, 61)
    assert set(long) == {'hang-no-capture:V10', 'hang-no-capture:V11', 'hang-no-capture:V14'}
    r = long['hang-no-capture:V10']
    assert r['kind'] == 'hang-no-capture' and r['state'] == 'open' and r['cases'] == ['V10'] and r['started_at'] == T0
    assert _flagged(task, 59) == {}
    monkeypatch.setenv('LAIATH_MONITOR_NOCAP_MIN', '30')
    assert set(_flagged(task, 59)) == {'hang-no-capture:V10', 'hang-no-capture:V11', 'hang-no-capture:V14'}


def test_failed_only_capture_flagged_with_reason(task):
    d = (task / 'runs' / f'V10-{TS}-capture').as_posix()
    _write_records(task, [_timeout_rec('V10', capture=[
        dict(kind='hang', status='partial', dir=d, summary='-', reason=REASON),
        dict(kind='hang', status='failed', dir=d + '/x', summary='-', reason='budget')])])
    rows = _flagged(task, 90)
    assert list(rows) == ['hang-no-capture:V10']
    r = rows['hang-no-capture:V10']
    assert REASON in r['impact'] and REASON in r['title'] and 'budget' in r['impact']
    # the same case with one ok capture is not flagged
    _write_records(task, [_timeout_rec('V10', capture=[
        dict(kind='hang', status='partial', dir=d, summary='-', reason=REASON),
        dict(kind='hang', status='ok', dir=d + '/y', summary='-', reason='hang')])])
    assert _flagged(task, 90) == {}


def _moment_line(case_dir, status, reason):
    return (f'[validation_status] CAPTURE kind=moment status={status} dir={case_dir}/moment reason={reason} '
            'signals=1 moments=0 sites=cpu_expert.join\n')


def _moment_rows(task):
    ctx = _ctx(task, 5)
    rows = problems._moment_missing_problems(ctx)
    assert not ctx.warnings
    return {r['id']: r for r in rows}


def test_moment_failed_raises_moment_missing(task):
    reason = 'no-dump-after-signal:cpu_expert.join'
    d10 = (task / 'runs' / f'V10-{TS}-capture').as_posix()
    d11 = (task / 'runs' / f'V11-{TS}-capture').as_posix()
    (task / 'runs' / f'V10-{TS}.log').write_text('run output\n' + _moment_line(d10, 'failed', reason), encoding='utf-8')
    (task / 'runs' / f'V11-{TS}.log').write_text(_moment_line(d11, 'ok', '-'), encoding='utf-8')
    rows = _moment_rows(task)
    assert list(rows) == ['moment-missing:V10']
    r = rows['moment-missing:V10']
    assert r['kind'] == 'moment-missing' and r['state'] == 'open' and r['cases'] == ['V10']
    assert reason in r['impact'] and reason in r['title']
    # distinct from hang-no-capture: the run has no hang signal, so the hang detector lists nothing
    assert _flagged(task, 90) == {}
    # a later PASS of the case ends the problem
    _write_records(task, [dict(case='V10', outcome='PASS', timestamp=_iso(T0 + 10 ** 6))])
    assert _moment_rows(task) == {}


def test_moment_unknown_no_server_log_raises(task):
    (task / 'runs' / f'exp-tagx-{TS}.log').write_text(
        'exp output\n[validation_status] CAPTURE kind=moment status=unknown dir=- reason=no-server-log-declared '
        'signals=1 moments=0 sites=-\n', encoding='utf-8')
    rows = _moment_rows(task)
    assert list(rows) == ['moment-missing:tagx']
    r = rows['moment-missing:tagx']
    assert r['cases'] == ['tagx'] and 'no-server-log-declared' in r['impact'] and 'unknown' in r['impact']


def test_resumed_debug_earlier_segment_capture_credited(tmp_path):
    sim = cm._sim(tmp_path)
    cm._ok_capture(sim)
    base = int(sim.t)
    read_cap = ('Read', dict(file_path=cm._cap_dir(sim) + '/evidence-1/summary.json'))
    other = ('Read', dict(file_path='/work/laiath/src/other.rs'))
    aid = cm._debug(sim, [read_cap])  # segment 0 reads the handed capture
    sg._append(sim, aid, sg._turn(aid, 'b', base + 120, 'SUBTASK: t6\nV01 hangs again, find the root cause',
                                  calls=[other], say='second leg, no new capture', handback='Verdict: fixed'))
    cm._debug(sim, [read_cap])  # a second agent reads it too
    third = cm._debug(sim, [other])  # a third agent that never read it
    rows, ctx = cm._misses(sim, tmp_path)
    # the resumed agent's segment 1 reads nothing itself but is credited; the third agent is flagged although
    # the other two agents captured (no cross-agent credit, DA-22)
    assert [r['agent_id'] for r in rows] == [third]
    seg0, seg1 = collect.agent_segments(ctx, aid, ctx.run.agents[aid])
    assert (seg0.idx, seg1.idx) == (0, 1) and 'other.rs' in str(seg1.seq)
    recs = problems._capture_records(ctx.task_dir)
    assert problems._debug_misses(seg1, seg1.t0, recs, [], seg1.prompt) == ['V01']  # own calls only: a miss
    assert problems._debug_misses(seg1, seg1.t0, recs, [], seg1.prompt, list(seg0.seq)) == []
