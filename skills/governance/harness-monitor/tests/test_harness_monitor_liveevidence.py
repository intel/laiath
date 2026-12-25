# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""live_evidence.py (plan Part L K9, §21-§23): capture/STUCK rows from run records and logs, call rows of real
live-capture tool invocations, use rows and per-means cards, stack classes from a summary.json written by the real
proc_snapshot.write_summary. Pure file IO, spawns nothing."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
sys.path.insert(0, str(HERE.parents[2] / 'debug' / 'live_capture'))
import live_evidence  # noqa: E402
import proc_snapshot as ps  # noqa: E402

TS = '20261030T010203Z'


@pytest.fixture
def task(tmp_path):
    d = tmp_path / '.laiath' / 'tasks' / 'T1'
    (d / 'runs').mkdir(parents=True)
    return d


def _rel(task, *parts):
    return '.laiath/tasks/T1/' + '/'.join(parts)


def _write_records(task, recs, name='validation-runs.jsonl'):
    (task / name).write_text(''.join(json.dumps(r) + '\n' for r in recs), encoding='utf-8')


def _hang_summary(out, groups):
    ps.write_summary(str(out), 'hang', '2026-10-30T00:00:00Z', 'ok', '-', targets=[
        {'pid': 10, 'image': 'x', 'method': 'gdb', 'attach': 'ok', 'attach_reason': '-', 'threads': [],
         'groups': groups}])


def _cap_line(kind, status, d, summary='-', reason='-'):
    return '\n[validation_status] CAPTURE kind=%s status=%s dir=%s summary=%s reason=%s\n' % (
        kind, status, d, summary, reason)


class Unit:
    """Stub of hra_lib.Agent / collect.Segment: the fields live_evidence reads."""

    def __init__(self, typ='debug'):
        self.type, self.seq, self.tu, self.results, self.not_run = typ, [], {}, {}, set()

    def bash(self, cmd, text=None, err=False, t=100.0):
        tid = 'tu%d' % len(self.tu)
        self.tu[tid] = ('Bash', {'command': cmd})
        self.seq.append((t, 'Bash', {'command': cmd}, 'm%d' % len(self.seq)))
        if text is not None:
            self.results[tid] = (err, text)
        return self


def _unit(u, aid='a1', key=None, t_min=None):
    return (aid, key or aid, u, t_min)


def test_capture_rows_from_records(task):
    root = task / 'runs' / ('V07-%s-capture' % TS)
    _hang_summary(root, [{'count': 2, 'class': 'blocked', 'top': ['f'], 'tids': [1, 2]}])
    d = _rel(task, 'runs', 'V07-%s-capture' % TS)
    _write_records(task, [
        {'case': 'V07', 'outcome': 'FAIL', 'timestamp': '2026-10-30T01:02:03Z',
         'capture': [{'kind': 'hang', 'status': 'ok', 'dir': d, 'summary': d + '/summary.json', 'reason': '-'},
                     {'kind': 'crash', 'status': 'partial', 'dir': d, 'summary': '-', 'reason': 'gdb-missing'}]}])
    # a job-*.log copy of the first CAPTURE line gives no second row (record carries the dir)
    (task / 'runs' / 'job-1.log').write_text(_cap_line('hang', 'ok', d, d + '/summary.json'), encoding='utf-8')
    rows = live_evidence.capture_rows(task, True)
    caps = [r for r in rows if r['type'] == 'capture']
    assert len(rows) == 2 and len(caps) == 2
    assert {r['case'] for r in caps} == {'V07'}
    assert sorted(r['reason'] for r in caps) == ['-', 'gdb-missing']
    assert {r['kind'] for r in caps} == {'hang', 'crash'} and all(r['source'] == 'record' for r in caps)
    assert all(r['href'] == '/capture/V07-%s-capture/summary.json' % TS for r in caps)
    # a job-*.log copy of a CAPTURE line with a different capture dir: one row, case from the capture root
    d2 = _rel(task, 'runs', 'V09-rerun-%s-capture' % TS)
    (task / 'runs' / 'job-2.log').write_text(_cap_line('hang', 'ok', d2), encoding='utf-8')
    (task / 'runs' / 'job-2-1.log').write_text(_cap_line('hang', 'ok', d2), encoding='utf-8')
    rows = live_evidence.capture_rows(task, True)
    logrows = [r for r in rows if r['source'] == 'log']
    assert len(logrows) == 1 and logrows[0]['case'] == 'V09' and logrows[0]['dir'] == d2


def test_stuck_rows(task):
    d1 = _rel(task, 'runs', 'V05-%s-capture' % TS, 'evidence-1')
    d2 = _rel(task, 'runs', 'V05-%s-capture' % TS, 'evidence-2')
    _write_records(task, [{'case': 'V05', 'outcome': 'INCONCLUSIVE', 'timestamp': '2026-10-30T01:02:03Z',
                           'stuck': {'kind': 'spin', 'reason': 'cpu-spin', 'cpu': 1, 'gpuc': 0, 'gpud': 0,
                                     'series': '-', 'captures': [d1, d2]}}])
    d3 = _rel(task, 'runs', 'V06-%s-capture' % TS)
    (task / 'runs' / ('V06-%s.log' % TS)).write_text(
        '\n[validation_status] STUCK kind=gpu-hang reason=gpu-wait cpu=0 gpuc=1 gpud=1 series=- capture=%s\n' % d3,
        encoding='utf-8')
    (task / 'runs' / ('V08-%s.log' % TS)).write_text(
        '\n[validation_status] STUCK kind=spin reason=no-evidence cpu=1 gpuc=0 gpud=0 series=- capture=-\n',
        encoding='utf-8')
    rows = live_evidence.capture_rows(task, True)
    st = {r['case']: r for r in rows if r['type'] == 'stuck'}
    assert set(st) == {'V05', 'V06', 'V08'}
    assert st['V05']['source'] == 'record' and st['V05']['reason'] == 'cpu-spin' and st['V05']['dir'] == d2
    assert st['V06']['source'] == 'log' and st['V06']['reason'] == 'gpu-wait' and st['V06']['dir'] == d3
    assert st['V06']['kind'] == 'gpu-hang'
    assert st['V08']['dir'] == '-' and st['V08']['reason'] == 'no-evidence' and st['V08']['href'] is None
    # a STUCK record row carries no capture-entry rows
    assert all(r['type'] == 'stuck' for r in rows)


def test_stack_classes_from_real_summary(task):
    root = task / 'runs' / ('V07-%s-capture' % TS)
    _hang_summary(root, [{'count': 3, 'class': 'blocked', 'top': ['futex'], 'tids': [1, 2, 3]},
                         {'count': 1, 'class': 'spinning', 'top': ['f'], 'tids': [4]},
                         {'count': 2, 'class': 'gpu-wait', 'top': ['ze'], 'tids': [5, 6]},
                         {'count': 5, 'class': 'unknown', 'top': ['g'], 'tids': [7]},
                         {'count': 1, 'class': 'blocked', 'top': ['h'], 'tids': [8]}])
    d = _rel(task, 'runs', 'V07-%s-capture' % TS)
    _write_records(task, [{'case': 'V07', 'timestamp': '2026-10-30T01:02:03Z',
                           'capture': [{'kind': 'hang', 'status': 'ok', 'dir': d, 'summary': d + '/summary.json',
                                        'reason': '-'}]}])
    (row,) = live_evidence.capture_rows(task, True)
    assert row['classes'] == {'blocked': 4, 'spinning': 1, 'gpu-wait': 2, 'other': 5}
    names = {f['name'] for f in row['files']}
    assert {'summary.json', 'summary.md'} <= names
    assert all(f['href'] == '/capture/V07-%s-capture/%s' % (TS, f['name']) for f in row['files'])
    # unreadable summary -> empty classes, row kept
    (root / 'summary.json').write_text('{not json', encoding='utf-8')
    (row,) = live_evidence.capture_rows(task, True)
    assert row['classes'] == {}
    # static mode: no links
    (row,) = live_evidence.capture_rows(task, False)
    assert row['href'] is None and row['files'] == []


def test_log_only_capture_line(task):
    d_rec = _rel(task, 'runs', 'V01-%s-capture' % TS)
    d_log = _rel(task, 'runs', 'V02-%s-capture' % TS)
    _write_records(task, [{'case': 'V01', 'timestamp': '2026-10-30T01:02:03Z',
                           'capture': [{'kind': 'hang', 'status': 'ok', 'dir': d_rec, 'summary': '-',
                                        'reason': '-'}]}], name='validation-pending.jsonl')
    (task / 'runs' / ('V02-%s.log' % TS)).write_text(
        'noise\n' + _cap_line('hang', 'partial', d_log, '-', 'attach-denied') + _cap_line('hang', 'ok', d_rec),
        encoding='utf-8')
    (task / 'runs' / ('probe-%s.log' % TS)).write_text(_cap_line('hang', 'ok', 'x-capture'), encoding='utf-8')
    rows = live_evidence.capture_rows(task, True)
    assert len(rows) == 2
    log_rows = [r for r in rows if r['source'] == 'log']
    assert len(log_rows) == 1
    r = log_rows[0]
    assert r['case'] == 'V02' and r['status'] == 'partial' and r['reason'] == 'attach-denied' and r['dir'] == d_log
    assert [x for x in rows if x['source'] == 'record'][0]['dir'] == d_rec


def test_liveness_evidence_link(task):
    root = 'V07-%s-capture' % TS
    d = _rel(task, 'runs', root, 'evidence-1')
    _hang_summary(task / 'runs' / root / 'evidence-1', [{'count': 1, 'class': 'spinning', 'top': ['f'], 'tids': [1]}])
    _write_records(task, [{'case': 'V07', 'timestamp': '2026-10-30T01:02:03Z',
                           'capture': [{'kind': 'hang', 'status': 'ok', 'dir': d, 'summary': d + '/summary.json',
                                        'reason': '-'}],
                           'stuck': {'kind': 'spin', 'reason': 'cpu-spin', 'captures': [d]}}])
    rows = live_evidence.capture_rows(task, True)
    assert {r['type'] for r in rows} == {'capture', 'stuck'}
    want = '/capture/%s/evidence-1/summary.json' % root
    assert [r['href'] for r in rows] == [want, want]
    assert all(r['classes'] == {'spinning': 1} for r in rows)


def test_task_only(task, tmp_path):
    other = tmp_path / '.laiath' / 'tasks' / 'T2'
    (other / 'runs').mkdir(parents=True)
    od = _rel(other, 'runs', 'V01-%s-capture' % TS).replace('T1', 'T2')
    _write_records(other, [{'case': 'V01', 'timestamp': '2026-10-30T01:02:03Z',
                            'capture': [{'kind': 'hang', 'status': 'ok', 'dir': od, 'summary': '-', 'reason': '-'}]}])
    (other / 'runs' / 'V01-x.log').write_text(_cap_line('hang', 'ok', od), encoding='utf-8')
    assert live_evidence.capture_rows(task, True) == []
    # this task's records: dirs outside <task>/runs/ or with a first component not ending -capture get no link
    (task / 'runs' / 'V03-x').mkdir()
    (tmp_path / 'elsewhere-capture').mkdir()
    ents = [(od, 'other-task'), (_rel(task, 'runs', 'V03-x'), 'not-capture-root'),
            ('elsewhere-capture', 'outside-repo-runs'), (_rel(task, 'runs', 'V03-%s-capture' % TS), 'ok')]
    _write_records(task, [{'case': 'V03', 'timestamp': '2026-10-30T01:02:03Z',
                           'capture': [{'kind': 'hang', 'status': 'ok', 'dir': d, 'summary': '-', 'reason': why}
                                       for d, why in ents]}])
    (task / 'runs' / ('V03-%s-capture' % TS)).mkdir()
    (task / 'runs' / ('V03-%s-capture' % TS) / 'summary.json').write_text('{}', encoding='utf-8')
    rows = {r['reason']: r for r in live_evidence.capture_rows(task, True)}
    assert rows['other-task']['href'] is None and rows['not-capture-root']['href'] is None
    assert rows['outside-repo-runs']['href'] is None
    assert rows['ok']['href'] == '/capture/V03-%s-capture/summary.json' % TS
    assert live_evidence.section(None, [], True) == {'uses': [], 'cards': []}


def test_proc_snapshot_call_rows(task):
    u = Unit('debug')
    u.bash('python skills/debug/live_capture/proc_snapshot.py hang --tree 4242 --out C:/tmp/o 2>&1',
           'LIVE-CAPTURE kind=hang status=ok dir=C:/tmp/o summary=C:/tmp/o/summary.json reason=- pid=4242\n', t=101.0)
    u.bash('python skills\\debug\\live_capture\\proc_snapshot.py hang --case-tag V19-x',
           'Exit code 3\nLIVE-CAPTURE kind=hang status=partial dir=- summary=- reason=no-target\n', err=True, t=102.0)
    u.bash('cd x && python skills/debug/live_capture/proc_snapshot.py crash -- ./bin/app --flag 3 > log 2>&1',
           'LIVE-CAPTURE kind=crash status=ok dir=d summary=d/summary.json reason=-\n', t=103.0)
    u.bash('python skills/debug/live_capture/proc_snapshot.py probe --tree 7 --loc f',
           'Exit code 4\n', err=True, t=104.0)
    u.bash('python skills/debug/live_capture/proc_snapshot.py sample --tree 7',
           'LIVENESS-SAMPLE {"x": 1}\n', t=105.0)
    u.bash('python skills/debug/live_capture/proc_snapshot.py bogus', 'something\n', t=106.0)
    u.bash("cat <<'EOF'\nproc_snapshot.py hang\nEOF\nls", 'proc_snapshot.py hang\n', t=107.0)
    u.bash('echo no snapshot here', 'ok', t=108.0)
    rows = live_evidence.call_rows([_unit(u, 'a1', 'a1#2')], task)
    by_t = {r['t']: r for r in rows}
    assert sorted(by_t) == [101.0, 102.0, 103.0, 104.0, 105.0, 106.0]
    assert [r['t'] for r in rows] == sorted(by_t, reverse=True)
    r = by_t[101.0]
    assert (r['sub'], r['target'], r['status'], r['reason'], r['exit']) == ('hang', '4242', 'ok', '-', 0)
    assert r['aid'] == 'a1' and r['seg'] == '2' and r['type'] == 'debug'
    assert r['tool'] == 'proc_snapshot.py' and r['case'] is None and r['dir'] == 'C:/tmp/o'
    assert r['summary'] == 'C:/tmp/o/summary.json' and r['kind'] == 'hang' and r['out'] is None
    r = by_t[102.0]
    assert (r['sub'], r['target'], r['status'], r['reason'], r['exit']) == ('hang', 'V19-x', 'partial', 'no-target', 3)
    assert r['case'] == 'V19-x' and r['dir'] == '-' and not live_evidence.is_use(r)
    r = by_t[103.0]
    assert r['sub'] == 'crash' and r['target'] == './bin/app --flag 3' and r['status'] == 'ok'
    r = by_t[104.0]
    assert (r['sub'], r['status'], r['exit'], r['hits'], r['out'], r['reason']) == ('probe', 'no-line', 4, None,
                                                                                    None, None)
    assert by_t[105.0]['status'] == 'LIVENESS-SAMPLE' and by_t[105.0]['sub'] == 'sample'
    assert by_t[106.0]['status'] == 'no-line' and by_t[106.0]['exit'] == 0
    # a probe refusal line has no hits/out
    u2 = Unit('debug').bash('python proc_snapshot.py probe --tree 7',
                            'Exit code 4\nLIVE-CAPTURE kind=probe status=refused reason=not-own-process\n', err=True)
    (r,) = live_evidence.call_rows([_unit(u2)], task)
    assert r['status'] == 'refused' and r['reason'] == 'not-own-process' and r['exit'] == 4
    assert r['hits'] is None and r['out'] is None and r['detached'] is None
    # a denied call never ran: no row; an unanswered call is pending
    u3 = Unit('runner').bash('python proc_snapshot.py hang --tree 1', 'denied', err=True)
    u3.not_run.add('tu0')
    u3.bash('python proc_snapshot.py hang --tree 2')
    rows = live_evidence.call_rows([_unit(u3)], task)
    assert len(rows) == 1 and rows[0]['status'] == 'pending' and rows[0]['target'] == '2' and rows[0]['exit'] is None


def test_probe_row_hits_detach(task):
    out = task / 'runs' / 'probe-out'
    ps.write_summary(str(out), 'probe', '2026-10-30T00:00:00Z', 'ok', '-',
                     targets=[{'pid': 4242, 'image': 'x', 'method': 'probe'}],
                     extra={'hits': 3, 'end': 'hit-limit', 'detached': True, 'debugger_outlived': False})
    out2 = task / 'runs' / 'probe-out2'
    ps.write_summary(str(out2), 'probe', '2026-10-30T00:00:00Z', 'partial', 'debugger-outlived',
                     targets=[{'pid': 4243, 'image': 'x', 'method': 'probe'}],
                     extra={'hits': 1, 'end': 'duration', 'detached': False, 'debugger_outlived': True})
    u = Unit('debug')
    u.bash('python skills/debug/live_capture/proc_snapshot.py probe --tree 4242 --out %s' % out,
           'LIVE-CAPTURE kind=probe status=ok pid=4242 hits=3 end=hit-limit out=%s\n' % out, t=1.0)
    u.bash('python skills/debug/live_capture/proc_snapshot.py probe --tree 4243 --out %s' % out2,
           'Exit code 3\nLIVE-CAPTURE kind=probe status=partial pid=4243 hits=1 end=duration out=%s '
           'reason=debugger-outlived\n' % out2, err=True, t=2.0)
    u.bash('python skills/debug/live_capture/proc_snapshot.py probe --tree 5 --out /nonexistent/o',
           'Exit code 3\nLIVE-CAPTURE kind=probe status=partial pid=5 hits=2 end=duration out=/nonexistent/o '
           'reason=debugger-outlived\n', err=True, t=3.0)
    u.bash('python skills/debug/live_capture/proc_snapshot.py probe --tree 6 --out /nonexistent/p',
           'LIVE-CAPTURE kind=probe status=ok pid=6 hits=0 end=target-exit out=/nonexistent/p\n', t=4.0)
    u.bash('python skills/debug/live_capture/proc_snapshot.py probe --tree 8 --out /nonexistent/q',
           'LIVE-CAPTURE kind=probe status=ok pid=8 hits=5 end=hit-limit out=/nonexistent/q\n', t=5.0)
    by_t = {r['t']: r for r in live_evidence.call_rows([_unit(u)], task)}
    assert (by_t[1.0]['hits'], by_t[1.0]['end'], by_t[1.0]['detached']) == (3, 'hit-limit', True)
    assert by_t[1.0]['out'] == str(out)
    assert (by_t[2.0]['hits'], by_t[2.0]['detached']) == (1, False)  # summary says detached False
    assert (by_t[3.0]['hits'], by_t[3.0]['detached']) == (2, False)  # no summary: reason debugger-outlived
    assert (by_t[4.0]['hits'], by_t[4.0]['end'], by_t[4.0]['detached']) == (0, 'target-exit', None)
    assert by_t[5.0]['detached'] is True  # no summary, status ok, not target-exit


def test_task_only_calls(task):
    cut = 1000.0
    cap = 'LIVE-CAPTURE kind=hang status=ok dir=%s summary=- reason=-\n'
    main = Unit('main')
    main.bash('python skills/debug/live_capture/proc_snapshot.py hang --tree 1', cap % 'd1', t=cut - 5)
    main.bash('python skills/debug/live_capture/proc_snapshot.py hang --tree 2', cap % 'd2', t=cut + 5)
    main.bash('python skills/debug/live_capture/proc_snapshot.py hang --tree 3', cap % 'd3', t=None)
    own = Unit('debug').bash('python skills/debug/live_capture/proc_snapshot.py hang --tree 4', cap % 'd4', t=cut + 10)
    # a segment citing another task is not in the unit list (collect.skill_units leaves it out): no row
    units = [('MAIN', 'MAIN', main, cut), ('a1', 'a1#1', own, None)]
    rows = live_evidence.call_rows(units, task)
    assert sorted(r['target'] for r in rows) == ['2', '4']
    assert {r['aid'] for r in rows} == {'MAIN', 'a1'}
    sec = live_evidence.section(task, units, True)
    assert sorted(u['dir'] for u in sec['uses']) == ['d2', 'd4'] and all(u['means'] == 'agent capture' for u in sec['uses'])
    assert sorted(u['by'] for u in sec['uses']) == ['debug a1#1', 'main MAIN']


def test_section_never_raises(task, tmp_path):
    class Bad:
        type = 'x'

        @property
        def tu(self):
            raise RuntimeError('boom')

    want = {'uses': [], 'cards': live_evidence.means_cards([])}
    sec = live_evidence.section(task, [('a', 'a', Bad(), None), ('b', 'b', None, None)], True)
    assert sec == want and len(sec['cards']) == 6
    (task / 'validation-runs.jsonl').write_text('{bad\n[1]\n{"case": "V1", "capture": 5}\n', encoding='utf-8')
    assert live_evidence.section(task, [], False) == want
    assert live_evidence.section(None, [], True) == live_evidence.DEFAULTS == {'uses': [], 'cards': []}
    # a task dir that does not exist
    assert live_evidence.section(tmp_path / 'nope', [], True) == want
    # misses / unit_cases / map_path of the wrong shape never raise
    sec = live_evidence.section(task, [], True, unit_cases={'x': 5}, misses=[None, {'id': 3, 'cases': 7}],
                                map_path=lambda p: 1 / 0)
    assert isinstance(sec['uses'], list) and len(sec['cards']) == 6


FIXT = HERE / 'fixtures' / 'live_calls_transcript' / 'agent-replay.jsonl'

# (command, tool, sub, target): the executed program (or the script an interpreter runs) is a live-capture tool
COUNTED = [
    ('python p/proc_snapshot.py hang --tree 1', 'proc_snapshot.py', 'hang', '1'),
    ('python3 -u p/proc_snapshot.py probe --tree 2', 'proc_snapshot.py', 'probe', '2'),
    ('python -E p/proc_snapshot.py hang', 'proc_snapshot.py', 'hang', None),
    ('python -OO p/proc_snapshot.py hang', 'proc_snapshot.py', 'hang', None),
    ('py -3 p/proc_snapshot.py hang', 'proc_snapshot.py', 'hang', None),
    ('"$(python3 -V >/dev/null 2>&1 && echo python3 || echo python)" p/proc_snapshot.py hang --tree 3',
     'proc_snapshot.py', 'hang', '3'),
    ('ssh h "python3 p/proc_snapshot.py hang --tree 5"', 'proc_snapshot.py', 'hang', '5'),
    ("ssh h 'cd /w && python3 proc_snapshot.py probe --tree 8'", 'proc_snapshot.py', 'probe', '8'),
    ('docker exec c bash -lc "python3 /w/proc_snapshot.py hang --tree 7"', 'proc_snapshot.py', 'hang', '7'),
    ('./proc_snapshot.py preflight', 'proc_snapshot.py', 'preflight', None),
    ('X=1 python p/proc_snapshot.py hang --tree 6', 'proc_snapshot.py', 'hang', '6'),
    ('python p/stacks.py x', 'stacks.py', 'x', None),
    ('cd d && python p/proc_snapshot.py crash -- ./a', 'proc_snapshot.py', 'crash', './a'),
    ('for i in 1 2; do python p/proc_snapshot.py machine 2>&1 | head -2; done', 'proc_snapshot.py', 'machine', None),
    ('python -m proc_snapshot hang', 'proc_snapshot.py', 'hang', None),
    # pinned residual: a quoted string whose own first word is an interpreter running a tool counts, whoever gets it
    ('echo "python p/proc_snapshot.py"', 'proc_snapshot.py', None, None),
]
# the tool is only a file argument or text, or the line cannot be tokenised
NOT_COUNTED = [
    'grep -n hang p/proc_snapshot.py', 'grep -n python3 p/proc_snapshot.py', 'head p/proc_snapshot.py',
    'sed -n 1,5p p/proc_snapshot.py', 'cat p/proc_snapshot.py | wc -l', 'ls p/', 'rg probe p/proc_snapshot.py',
    'git diff -- p/proc_snapshot.py', 'python -m pytest p/tests/test_proc_snapshot.py',
    'python -c "open(\'p/proc_snapshot.py\')"', 'python other.py --file p/proc_snapshot.py',
    'git commit -m "fix python3 p/proc_snapshot.py hang"',
    'R="deps widened only (proc_snapshot.py -> stacks.py, capture_linux.py)"',
    'grep -ln "live_capture_host_setup\\|stacks.py\\|x.py" t/*.md',
    'python p/proc_snapshot.py hang "unbalanced',
    "cat <<'EOF'\nproc_snapshot.py hang\nEOF\nls",
    # pinned residuals: a prefix program before the tool gives no row
    'sudo -n python3 p/proc_snapshot.py hang', 'timeout 600 ./proc_snapshot.py hang',
]


def test_calls_real_invocations_only(task, tmp_path, monkeypatch):
    u = Unit('debug')
    for i, (cmd, _tool, _sub, _tgt) in enumerate(COUNTED):
        u.bash(cmd, 'ok', t=100.0 + i)
    for j, cmd in enumerate(NOT_COUNTED):
        u.bash(cmd, 'ok', t=500.0 + j)
    rows = live_evidence.call_rows([_unit(u)], task)
    by_t = {r['t']: r for r in rows}
    assert sorted(by_t) == [100.0 + i for i in range(len(COUNTED))]
    for i, (cmd, tool, sub, tgt) in enumerate(COUNTED):
        r = by_t[100.0 + i]
        assert (r['tool'], r['sub'], r['target'], r['status']) == (tool, sub, tgt, 'no-line'), cmd
    # the tool set is a directory listing; with both listings missing it falls back to proc_snapshot.py
    assert {'proc_snapshot.py', 'stacks.py'} <= live_evidence._tool_names(task.parents[2])
    monkeypatch.setattr(live_evidence, '__file__', str(tmp_path / 'a' / 'b' / 'c' / 'd' / 'x.py'))
    assert live_evidence._tool_names(tmp_path / 'empty-repo') == {'proc_snapshot.py'}
    tools = {'proc_snapshot.py'}
    assert live_evidence._tool_call('python p/stacks.py x', tools) is None
    assert live_evidence._tool_call('python p/proc_snapshot.py hang --case-tag V10', tools) == (
        'proc_snapshot.py', 'hang', 'V10', 'V10')


def _replay_unit():
    u = Unit('check')
    for ln in FIXT.read_text(encoding='utf-8').splitlines():
        d = json.loads(ln)
        for b in (d.get('message') or {}).get('content') or []:
            if b.get('type') == 'tool_use' and b.get('name') == 'Bash':
                u.tu[b['id']] = ('Bash', b['input'])
                u.seq.append((live_evidence._epoch(d['timestamp']), 'Bash', b['input'], d['uuid']))
            elif b.get('type') == 'tool_result':
                c = b.get('content')
                text = c if isinstance(c, str) else ''.join(x.get('text', '') for x in c)
                u.results[b['tool_use_id']] = (bool(b.get('is_error')), text)
    return u


def test_calls_transcript_replay(task):
    u = _replay_unit()
    cmds = [v[1]['command'] for v in u.tu.values()]
    assert len(cmds) == 4 and sum('proc_snapshot.py' in c for c in cmds) == 3  # readers / heredoc name the tool
    rows = live_evidence.call_rows([_unit(u, 'afcae5b7b1734cc8c')], task)
    assert len(rows) == 1
    assert rows[0]['tool'] == 'proc_snapshot.py' and rows[0]['sub'] == 'machine'
    assert not live_evidence.is_use(rows[0])  # a MACHINE-SAMPLE call prints no capture dir


def test_capture_row_no_link_missing(task):
    missing = _rel(task, 'runs', 'V50-%s-capture' % TS)
    only_file = _rel(task, 'runs', 'V51-%s-capture' % TS)
    with_summary = _rel(task, 'runs', 'V52-%s-capture' % TS)
    (task / 'runs' / ('V51-%s-capture' % TS)).mkdir()
    (task / 'runs' / ('V51-%s-capture' % TS) / 'notes.txt').write_text('x', encoding='utf-8')
    _hang_summary(task / 'runs' / ('V52-%s-capture' % TS), [{'count': 1, 'class': 'blocked', 'top': ['f'], 'tids': [1]}])
    _write_records(task, [{'case': c, 'timestamp': '2026-10-30T01:02:03Z',
                           'capture': [{'kind': 'hang', 'status': 'ok', 'dir': d, 'summary': '-', 'reason': '-'}]}
                          for c, d in (('V50', missing), ('V51', only_file), ('V52', with_summary))])
    rows = {r['case']: r for r in live_evidence.capture_rows(task, True)}
    assert rows['V50']['href'] is None and rows['V50']['files'] == [] and rows['V50']['classes'] == {}
    base = '/capture/V51-%s-capture/' % TS
    assert rows['V51']['href'] == base + 'notes.txt'
    assert rows['V51']['files'] == [{'name': 'notes.txt', 'href': base + 'notes.txt'}]
    assert rows['V52']['href'] == '/capture/V52-%s-capture/summary.json' % TS
    assert rows['V52']['classes'] == {'blocked': 1}


def _write_summary(d, targets):
    Path(d).mkdir(parents=True, exist_ok=True)
    (Path(d) / 'summary.json').write_text(json.dumps({'targets': targets}), encoding='utf-8')


def _grp(cls, count, top):
    return {'class': cls, 'count': count, 'top': top, 'tids': []}


def _by_means(uses):
    out = {}
    for r in uses:
        out.setdefault(r['means'], []).append(r)
    return out


def test_use_rows_means_by_case_outcome(task):
    repo = task.parents[2]
    runs = task / 'runs'
    cap = 'LIVE-CAPTURE kind=%s status=ok dir=%s summary=- reason=-\n'
    # records: hang ok with a 2-group summary, moment failed with a missing dir, moment ok with moment-1.txt, stuck
    r1 = _rel(task, 'runs', 'V10-%s-capture' % TS)
    _write_summary(repo / r1, [{'image': 'x', 'pid': 10, 'groups': [
        _grp('blocked', 2, ['a', 'b']), _grp('spinning', 1, ['c'])]}])
    r2 = r1 + '/moment'
    r3 = _rel(task, 'runs', 'V11-%s-capture' % TS) + '/moment'
    (repo / r3).mkdir(parents=True)
    (repo / r3 / 'moment-1.txt').write_text('line one\n\nline two\n', encoding='utf-8')
    _write_records(task, [
        {'case': 'V10', 'timestamp': '2026-10-30T03:00:00Z',
         'capture': [{'kind': 'hang', 'status': 'ok', 'dir': r1, 'summary': '-', 'reason': '-'}]},
        {'case': 'V10', 'timestamp': '2026-10-30T02:00:00Z',
         'capture': [{'kind': 'moment', 'status': 'failed', 'dir': r2, 'summary': '-',
                      'reason': 'no-dump-after-signal:cpu_expert.join'}]},
        {'case': 'V11', 'timestamp': '2026-10-30T01:00:00Z',
         'capture': [{'kind': 'moment', 'status': 'ok', 'dir': r3, 'summary': '-', 'reason': '-'}]},
        {'case': 'V12', 'timestamp': '2026-10-30T04:00:00Z', 'stuck': {'kind': 'spin', 'reason': 'cpu-spin'}}])
    # an exec capture (runs/exp-t7-<ts>.log) and a graph capture of experiment exp-20
    d7 = _rel(task, 'runs', 'exp-t7-%s-capture' % TS)
    _write_summary(repo / d7, [{'image': 'laiath-api', 'pid': 7, 'groups': [_grp('gpu-wait', 1, ['z'])]}])
    (runs / ('exp-t7-%s.log' % TS)).write_text(
        '\n[validation_status] CAPTURE kind=hang status=ok dir=%s summary=- reason=-\n' % d7, encoding='utf-8')
    d20 = _rel(task, 'runs', 'V10-20261030T050000Z-capture')
    _write_summary(repo / d20, [{'image': 'laiath-api', 'pid': 20, 'groups': [_grp('blocked', 3, ['q'])]}])
    (runs / 'raw20.log').write_text(cap % ('hang', d20), encoding='utf-8')
    (task / 'debug-graph.json').write_text(json.dumps({'experiments': [
        {'id': 'exp-20', 'status': 'done', 'raw_data_path': _rel(task, 'runs', 'raw20.log')}]}), encoding='utf-8')
    # agent calls: a real capture with --case-tag, a preflight (dir=-), a machine sample, a redirected run with no
    # output, a call tailing the graph capture's dir (deduped), and a probe whose case comes from unit_cases
    dA = _rel(task, 'runs', 'agentA-capture')
    _write_summary(repo / dA, [{'image': 'x', 'pid': 1, 'groups': [_grp('blocked', 1, ['f'])]}])
    dP = _rel(task, 'runs', 'probe-out')
    ua = Unit('debug')
    ua.bash('python p/proc_snapshot.py hang --case-tag V10', cap % ('hang', dA), t=100.0)
    ua.bash('./proc_snapshot.py preflight', 'LIVE-CAPTURE kind=preflight status=ok dir=-\n', t=101.0)
    ua.bash('python p/proc_snapshot.py machine', 'MACHINE-SAMPLE {"cpu": {}}\n', t=102.0)
    ua.bash('python3 p/proc_snapshot.py hang --case-tag V10 > %s 2>&1' % _rel(task, 'runs', 'raw.txt'), '', t=103.0)
    ua.bash('python3 p/proc_snapshot.py hang --tree 9', cap % ('hang', d20), t=104.0)
    ub = Unit('check').bash('python p/proc_snapshot.py probe --tree 4242',
                            'LIVE-CAPTURE kind=probe status=ok pid=4242 hits=0 end=target-exit out=%s\n' % dP, t=None)
    uc = Unit('debug')
    units = [('a1', 'a1#2', ua, None), ('a2', 'a2#1', ub, None), ('a3', 'a3#2', uc, None)]
    calls = live_evidence.call_rows(units, task)
    use_flags = {r['sub'] + str(r['t']): live_evidence.is_use(r) for r in calls}
    assert use_flags == {'hang100.0': True, 'preflight101.0': False, 'machine102.0': False, 'hang103.0': False,
                         'hang104.0': True, 'probeNone': True}
    # the missed row the usage feed passes (a report-omits row is left out by the feed)
    miss = {'id': 'live-capture-miss:a3#2', 'agent_id': 'a3', 'cases': ['V10', 'V11'], 'impact': 'hang case, no capture',
            'started_at': '2026-10-30T05:00:00Z', 'cause': 'no-capture-use'}
    sec = live_evidence.section(task, units, True, unit_cases={'a2#1': ['V10', 'WP25a']}, misses=[miss])
    uses = sec['uses']
    assert len(uses) == 8
    m = _by_means(uses)
    assert {k: len(v) for k, v in m.items()} == {'cap-timeout capture': 1, 'moment dump': 2, 'experiment capture': 2,
                                                  'agent capture': 1, 'agent probe': 1, 'missed': 1}
    assert {r['group'] for r in m['moment dump']} == {'auto'} and m['cap-timeout capture'][0]['group'] == 'auto'
    assert {r['group'] for r in m['experiment capture']} == {'exp'}
    assert {r['by'] for r in m['experiment capture']} == {'runner exp-t7', 'runner exp-20'}
    assert {r['case'] for r in m['experiment capture']} == {'t7', 'V10'}
    cap_row = m['cap-timeout capture'][0]
    assert (cap_row['by'], cap_row['case'], cap_row['detail'], cap_row['oc'], cap_row['outcome']) == (
        'run', 'V10', 'hang', 'ok', 'ok')
    assert len(cap_row['frames']) == 2 and cap_row['href'] == '/capture/V10-%s-capture/summary.json' % TS
    failed = [r for r in m['moment dump'] if r['oc'] == 'failed'][0]
    assert failed['outcome'] == 'failed: no-dump-after-signal:cpu_expert.join · no frames' and failed['href'] is None
    assert failed['by'] == 'run' and failed['case'] == 'V10' and failed['frames'] == []
    okm = [r for r in m['moment dump'] if r['oc'] == 'ok'][0]
    assert okm['case'] == 'V11' and okm['href'].endswith('/moment-1.txt') and len(okm['frames']) == 1
    (ag,) = m['agent capture']
    assert (ag['group'], ag['detail'], ag['by'], ag['case'], ag['dir']) == (
        'agent', 'proc_snapshot.py hang', 'debug a1#2', 'V10', dA)
    (pr,) = m['agent probe']
    assert (pr['group'], pr['detail'], pr['by'], pr['case'], pr['oc'], pr['dir']) == (
        'agent', 'proc_snapshot.py probe', 'check a2#1', 'V10', 'no-hit', dP)
    assert pr['frames'] == [] and 'no frames' not in pr['outcome'] and pr['outcome'].startswith('ok')
    (ms,) = m['missed']
    assert (ms['group'], ms['detail'], ms['by'], ms['case'], ms['oc']) == (
        'miss', '-', 'debug a3#2', 'V10, V11', 'missed')
    assert ms['outcome'] == 'missed: hang case, no capture' and ms['frames'] == [] and ms['href'] is None
    assert ms['t'] == live_evidence._epoch('2026-10-30T05:00:00Z')
    # newest first, `t` None last; no row for the stuck object, the preflight, machine, redirected or deduped calls
    ts = [r['t'] for r in uses]
    assert ts[-1] is None and uses[-1]['means'] == 'agent probe'
    assert ts[:-1] == sorted((t for t in ts if t is not None), reverse=True)
    assert not [r for r in uses if r['case'] == 'V12']
    assert d20 not in [r['dir'] for r in m['agent capture']]


def test_use_rows_frames_bounded(task):
    repo = task.parents[2]

    def rec(case, kind, status, dir_text, reason='-'):
        return {'case': case, 'timestamp': '2026-10-30T01:00:00Z',
                'capture': [{'kind': kind, 'status': status, 'dir': dir_text, 'summary': '-', 'reason': reason}]}

    d1 = _rel(task, 'runs', 'V30-%s-capture' % TS)
    blocked = [_grp('blocked', c, ['b%d-%d' % (c, k) for k in range(12 if c == 9 else 3)]) for c in range(9, 2, -1)]
    blocked[1]['top'] = ['x' * 400]
    _write_summary(repo / d1, [
        {'image': 'laiath-api', 'pid': 1, 'groups': blocked + [_grp('spinning', 1, ['spin'])]},
        {'image': 'ze', 'pid': 2, 'groups': [_grp('gpu-wait', 1, ['gpu']), _grp('blocked', 5, [])]}])
    d2 = _rel(task, 'runs', 'V31-%s-capture' % TS) + '/moment'
    (repo / d2).mkdir(parents=True)
    (repo / d2 / 'moment-2.txt').write_text('second\n', encoding='utf-8')
    (repo / d2 / 'moment-1.txt').write_text(''.join('l%d\n\n' % k for k in range(12)), encoding='utf-8')
    d3 = _rel(task, 'runs', 'V32-%s-capture' % TS)
    (repo / d3).mkdir(parents=True)
    (repo / d3 / 'summary.json').write_text('{bad', encoding='utf-8')
    d4 = '/host/runs/y-capture'
    mapped = task / 'runs' / 'y-capture'
    _write_summary(mapped, [{'image': 'y', 'pid': 4, 'groups': [_grp('blocked', 1, ['yf'])]}])
    d5 = _rel(task, 'runs', 'V34-%s-capture' % TS)  # dir missing, status failed
    _write_records(task, [rec('V30', 'hang', 'ok', d1), rec('V31', 'moment', 'ok', d2), rec('V32', 'hang', 'ok', d3),
                          rec('V33', 'hang', 'ok', d4), rec('V34', 'hang', 'failed', d5, 'gdb-missing')])
    probe_out = _rel(task, 'runs', 'probe-x')
    u = Unit('debug')
    u.bash('python p/proc_snapshot.py hang --tree 1',
           'LIVE-CAPTURE kind=hang status=ok dir=/w/runs/x-capture summary=- reason=-\n', t=1.0)
    u.bash('python p/proc_snapshot.py probe --tree 2',
           'LIVE-CAPTURE kind=probe status=ok pid=2 hits=2 end=hit-limit out=%s\n' % probe_out, t=2.0)
    miss = {'id': 'live-capture-miss:a9', 'cases': ['V30'], 'impact': 'no capture', 'started_at': 5.0}

    def mp(p):
        return str(mapped) if p == d4 else p

    sec = live_evidence.section(task, [('a1', 'a1', u, None)], True, misses=[miss], map_path=mp)
    by_case = {r['case']: r for r in sec['uses'] if r['means'] != 'missed'}
    fr = by_case['V30']['frames']
    assert [(f['class'], f['count']) for f in fr] == [('spinning', 1), ('gpu-wait', 1), ('blocked', 9), ('blocked', 8),
                                                      ('blocked', 7), ('blocked', 6)]
    assert all(set(f) == {'image', 'pid', 'class', 'count', 'top'} for f in fr)
    assert all(0 < len(f['top']) <= 8 and all(len(x) <= 160 for x in f['top']) for f in fr)
    assert len(fr[2]['top']) == 8 and len(fr[3]['top'][0]) == 160  # the 12-frame group and the 400-char frame are cut
    assert (fr[0]['image'], fr[0]['pid'], fr[1]['image'], fr[1]['pid']) == ('laiath-api', 1, 'ze', 2)
    assert by_case['V30']['fsum'] == {'targets': 2, 'spinning': 1, 'gpu_wait': 1}
    mo = by_case['V31']['frames']
    assert [f['image'] for f in mo] == ['moment-1.txt', 'moment-2.txt'] and {f['class'] for f in mo} == {'moment'}
    assert mo[0]['top'] == ['l%d' % k for k in range(8)] and mo[1]['top'] == ['second']
    assert by_case['V31']['fsum'] is None
    assert by_case['V32']['frames'] == [] and by_case['V32']['outcome'] == 'ok · no frames'
    assert by_case['V34']['outcome'] == 'failed: gdb-missing · no frames' and by_case['V34']['href'] is None
    # a recorded path the monitor reads only after map_path: frames and a link, the recorded text stays the label
    assert by_case['V33']['dir'] == d4 and by_case['V33']['frames'] and by_case['V33']['outcome'] == 'ok'
    assert by_case['V33']['href'] == '/capture/y-capture/summary.json'
    # an agent capture the monitor cannot read says where it was meant to be; probe and missed rows say nothing
    (ag,) = [r for r in sec['uses'] if r['means'] == 'agent capture']
    assert ag['frames'] == [] and ag['href'] is None
    assert ag['outcome'].endswith(' · frames not readable here (/w/runs/x-capture)')
    (pr,) = [r for r in sec['uses'] if r['means'] == 'agent probe']
    (ms,) = [r for r in sec['uses'] if r['means'] == 'missed']
    for r in (pr, ms):
        assert r['frames'] == [] and 'no frames' not in r['outcome'] and 'not readable' not in r['outcome']
    # a target beyond the sixth has no entry but is counted in fsum
    many = [{'image': 'p%d' % k, 'pid': k, 'groups': [_grp('blocked', 1, ['f%d' % k])]} for k in range(8)]
    _write_summary(repo / d5, many)
    _write_records(task, [rec('V34', 'hang', 'ok', d5)])
    (row,) = [r for r in live_evidence.section(task, [], True)['uses'] if r['case'] == 'V34']
    assert len(row['frames']) == 6 and [f['image'] for f in row['frames']] == ['p%d' % k for k in range(6)]
    assert row['fsum'] == {'targets': 8, 'spinning': 0, 'gpu_wait': 0}


def test_means_cards_from_uses(task):
    repo = task.parents[2]
    cap = 'LIVE-CAPTURE kind=hang status=ok dir=%s summary=- reason=-\n'

    def rec(case, kind, status, dir_text, reason='-'):
        return {'case': case, 'timestamp': '2026-10-30T01:00:00Z',
                'capture': [{'kind': kind, 'status': status, 'dir': dir_text, 'summary': '-', 'reason': reason}]}

    ok_dir = _rel(task, 'runs', 'V40-%s-capture' % TS)
    _write_summary(repo / ok_dir, [{'image': 'x', 'pid': 1, 'groups': [_grp('blocked', 1, ['f'])]}])
    mom = _rel(task, 'runs', 'V43-%s-capture' % TS) + '/moment'
    (repo / mom).mkdir(parents=True)
    (repo / mom / 'moment-1.txt').write_text('m\n', encoding='utf-8')
    _write_records(task, [
        rec('V40', 'hang', 'ok', ok_dir),
        rec('V41', 'hang', 'failed', '-', 'gdb-missing'),
        rec('V42', 'hang', 'partial', _rel(task, 'runs', 'V42-%s-capture' % TS), 'attach-failed/ptrace'),
        rec('V43', 'moment', 'ok', mom)])
    d8 = _rel(task, 'runs', 'exp-t8-%s-capture' % TS)
    _write_summary(repo / d8, [{'image': 'x', 'pid': 8, 'groups': [_grp('blocked', 1, ['f'])]}])
    (task / 'runs' / ('exp-t8-%s.log' % TS)).write_text(
        '\n[validation_status] CAPTURE kind=hang status=ok dir=%s summary=- reason=-\n' % d8, encoding='utf-8')
    u = Unit('runner')
    u.bash('python p/proc_snapshot.py hang --tree 8', cap % d8, t=10.0)  # the same capture as the exec row: once
    u.bash('python p/proc_snapshot.py probe --tree 1',
           'LIVE-CAPTURE kind=probe status=ok pid=1 hits=3 end=hit-limit out=/n/p1\n', t=11.0)
    u.bash('python p/proc_snapshot.py probe --tree 2',
           'LIVE-CAPTURE kind=probe status=ok pid=2 hits=0 end=target-exit out=/n/p2\n', t=12.0)
    misses = [{'id': 'live-capture-miss:a1', 'cases': ['V40', 'V41'], 'impact': 'x', 'started_at': 1.0},
              {'id': 'live-capture-miss:a2', 'cases': ['V40'], 'impact': 'x', 'started_at': 2.0}]
    sec = live_evidence.section(task, [('r1', 'r1', u, None)], True, misses=misses)
    uses, cards = sec['uses'], sec['cards']
    assert cards == live_evidence.means_cards(uses)
    assert [c['label'] for c in cards] == ['Cap-timeout capture', 'Moment dump', 'Agent capture', 'Agent probe',
                                           'Experiment capture', 'Missed']
    assert [c['means'] for c in cards] == ['cap-timeout capture', 'moment dump', 'agent capture', 'agent probe',
                                           'experiment capture', 'missed']
    assert [c['group'] for c in cards] == ['auto', 'auto', 'agent', 'agent', 'exp', 'miss']
    order = ['ok', 'hit', 'no-hit', 'partial', 'proc-only', 'pending', 'failed']
    for c in cards[:5]:
        assert c['used'] == len([r for r in uses if r['means'] == c['means']])
        assert sum(n for _, n in c['split']) == c['used']
        assert [k for k, _ in c['split']] == sorted((k for k, _ in c['split']), key=order.index)
        assert all(n > 0 for _, n in c['split'])
    got = {c['means']: c for c in cards}
    assert got['cap-timeout capture']['used'] == 3
    assert got['cap-timeout capture']['split'] == [['ok', 1], ['proc-only', 1], ['failed', 1]]  # attach-failed
    assert got['moment dump']['split'] == [['ok', 1]]
    assert got['agent probe']['split'] == [['hit', 1], ['no-hit', 1]]
    assert (got['agent capture']['used'], got['agent capture']['split']) == (0, [])  # deduped against the exec row
    assert (got['experiment capture']['used'], got['experiment capture']['split']) == (1, [['ok', 1]])
    assert (got['missed']['used'], got['missed']['split']) == (2, [])  # distinct cases: V40, V41


def test_xe_fault_key_only_when_gpu_json_has_faults(task):
    """A gpu capture whose gpu.json carries `xe_fault` gets an `xe` block on its use row; others keep their shape."""
    with_xe, without = task / 'runs' / 'A-capture', task / 'runs' / 'B-capture'
    for d in (with_xe, without):
        d.mkdir()
    (with_xe / 'gpu.json').write_text(json.dumps({'status': 'none', 'xe_fault': {
        'faults': 2, 'attributed': 1, 'verdicts': ['OUT-OF-BOUNDS (244 MiB) past the end of device USM 4 MiB', 'x' * 500]}}),
        encoding='utf-8')
    (without / 'gpu.json').write_text(json.dumps({'status': 'none'}), encoding='utf-8')
    xe = live_evidence._xe_fault(with_xe)
    assert xe['faults'] == 2 and xe['attributed'] == 1 and len(xe['verdicts'][1]) == 480
    assert live_evidence._xe_fault(without) is None
    assert live_evidence._xe_fault(task / 'runs' / 'missing') is None
    caps = [{'type': 'capture', 'kind': 'gpu', 'source': 'record', 'status': 'ok', 'reason': '-', 't': 5, 'case': 'V1',
             'dir': _rel(task, 'runs', 'A-capture'), 'summary': '-'},
            {'type': 'capture', 'kind': 'gpu', 'source': 'record', 'status': 'ok', 'reason': '-', 't': 4, 'case': 'V2',
             'dir': _rel(task, 'runs', 'B-capture'), 'summary': '-'}]
    rows = live_evidence.use_rows(task, caps, [], False)
    assert rows[0]['xe']['faults'] == 2 and 'xe' not in rows[1]
