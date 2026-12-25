# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Kernel-opt reuse-level view (WP1 smoke): `perf.reuse`, the Step 0b flow row `perfreuse_*`, artifact rows.

Fixtures come from `perf_fixtures.build_full(root, 'wf-multi-round')` (4 rounds: prefill-4k, decode-4k, prefill-8k,
decode-8k open) plus `build_reuse`, which adds `perf-reuse-ledger.md` and reuse-level decision records.
No subprocess, Chrome or server.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
REPO = HERE.parents[3]
sys.path.insert(0, str(HM))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / '.laiath' / 'scripts'))
import artifacts  # noqa: E402
import flow_verify  # noqa: E402
import laiath_tmp  # noqa: E402
import perf_fixtures  # noqa: E402
import perf_flow  # noqa: E402
import perf_view  # noqa: E402

FLOW = json.loads((HM / 'flow.json').read_text(encoding='utf-8'))
HEAD = '| op | level | kernel / commit | measured % own roofline | target % | e2e ms left | round | reason |\n|---|---|---|---|---|---|---|---|\n'
LEDGER = HEAD + (
    '| sdp_prefill | G5 | sdp_prefill_cascade / c1 | 82 % | 80 | 1.2 ms | P1 | d-reuse-a ported |\n'
    '| sdp_decode | G3 | sdp_decode_paged / c2 | 60 | 75 | 0.4 | D1 | d-reuse-gone below |\n'
    '| moe_up | G7 (14) | moe_up / c3 | 50 | 70 | 3 | R3 | hard op |\n')
LEDGER_R4 = LEDGER + '| rmsnorm | G4 lite | rmsnorm_residual / c4 | 90 | 85 | 0.1 | R4 | small |\n'
T_OLD, T_PRE, T_IN = '2026-12-04T00:00:00Z', '2026-12-05T00:30:00Z', '2026-12-05T02:00:00Z'


def _w(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding='utf-8')


def _rec(did, subject, chosen, ts, reason='the op is a variant of an LAIATH kernel'):
    alts = [{'id': 'G3', 'summary': 'write-with-ko-skills', 'reversibility': 'R0'},
            {'id': 'G5', 'summary': 'ko-budget-6', 'reversibility': 'R0'}]
    return json.dumps({'v': 1, 'ts': ts, 'rev': 1, 'decision': {
        'v': 1, 'id': did, 'subject': subject, 'alternatives': alts, 'chosen': chosen,
        'tier': {'level': 'T0', 'reason': reason}}})


def build_reuse(root, name):
    """Perf child with the reuse inputs of scenario `name`; -> child dir."""
    root = Path(root)
    child = perf_fixtures.build_full(root, 'wf-multi-round')
    recs = [_rec('d-reuse-a', 'Reuse level for op sdp_prefill', 'G5', T_OLD)]
    if name in ('reuse-mixed', 'reuse-partial'):
        # reuse-partial = reuse-mixed without the round-3 ledger row (R3 has no reuse record)
        _w(child / 'perf-reuse-ledger.md', LEDGER if name == 'reuse-mixed' else LEDGER.replace(LEDGER.splitlines()[-1] + '\n', ''))
        recs += [_rec('d-reuse-old', 'Reuse level for op sdp_decode', 'G2', T_PRE),
                 _rec('d-reuse-r4', 'Reuse level for op sdp_decode R4', 'G5', T_IN)]
    elif name == 'reuse-ledger':
        _w(child / 'perf-reuse-ledger.md', LEDGER_R4)
    elif name == 'reuse-nokko':
        recs += [_rec('d-reuse-r4', 'Reuse level for op rmsnorm_residual R4', 'G1', T_IN)]
        # the open round carries a G0-G3 decision and no KO run: drop the current launch args `_multi_round` wrote
        (root / '.laiath' / 'tmp' / perf_fixtures.TASK / 'kernel_optimizer_launch_args.json').unlink(missing_ok=True)
    elif name == 'reuse-bad':
        _w(child / 'perf-reuse-ledger.md', 'notes only, no table here\n')
    elif name == 'reuse-launch':
        _w(child / 'perf-reuse-ledger.md', HEAD + '| sdp_prefill | G5 | k / c1 | 82 | 80 | 1 | R1 | ok |\n')
    if name != 'reuse-absent':
        _w(root / '.laiath' / '.option-pipeline' / 'ledger.jsonl', '\n'.join(recs) + '\n')
    return child


T_ACC_B, T_ACC_A = '2026-12-05T00:50:00Z', '2026-12-05T02:30:00Z'   # before the round-2 `at` (01:10), after it
EV_B = ['PERF_ACCEPT accept_len=3.10 basis_accept_len=4.35 width=8 drafted=1000 accepted=310']
EV_A = ['PERF_ACCEPT accept_len=3.31 basis_accept_len=4.35 width=8 drafted=1200 accepted=397',
        'PERF_MTP drafted=1200 accepted=397 accept_rate=0.331']
_OPEN_SECS = "[].slice.call(document.querySelectorAll('#s-perf details')).forEach(function(d){d.open=true;});\n"


def _fake_git(root, args, **kw):
    if args[0] == 'rev-parse':
        return ['d' * 40]
    if args[0] == 'rev-list':
        return ['c2']
    return ['c2\tperf(s3p): accept probe']


def _arec(log, commit, ts, value, evidence):
    r = {'case': 'V21', 'outcome': 'PASS', 'commit': commit, 'timestamp': ts, 'artifact': f'runs\\{log}',
         'perf': [{'metric': 'roofline.decode-4k', 'value': value, 'base': 92.4}]}
    if evidence:
        r['evidence'] = evidence
    return json.dumps(r)


def build_accept(root, name):
    """build_reuse('reuse-partial') + accept inputs of scenario `accept-spec|accept-ar|accept-noline`; -> child dir.

    Round 2 (decode-4k, the only closed decode round) opened at 01:10; the before record is at commit c1 (00:50), the
    after record (round-2 run.after run_log) at commit c2 (02:30). Round 4 (decode-8k) is open and has no record."""
    root = Path(root)
    child = build_reuse(root, 'reuse-partial')
    pd = child / 'platform-derived.json'
    d = json.loads(pd.read_text(encoding='utf-8'))
    d['spec_width'] = 1 if name == 'accept-ar' else 8
    if name != 'accept-ar':
        d['accept_len'] = 4.35
    _w(pd, json.dumps(d, indent=1))
    hp = child.parent / 'ep' / 'handoff.json'
    rounds = json.loads(hp.read_text(encoding='utf-8'))['stages'][0]['perf']['followup']['rounds']
    for x in rounds[1]['run']['after']:
        if x.get('id') == 'decode-4k':
            x['run_log'] = 'runs\\accept-after.log'
    perf_fixtures._rewrite_rounds(child, rounds)
    ev = name != 'accept-noline'
    _w(child / 'validation-runs.jsonl', '\n'.join([
        _arec('accept-before.log', 'c1', T_ACC_B, 70.0, EV_B if ev else None),
        _arec('accept-after.log', 'c2', T_ACC_A, 72.0, EV_A if ev else None)]) + '\n')
    return child


def _sec(name):
    root = Path(laiath_tmp.mkdtemp(prefix='perfreuse-'))
    child = build_reuse(root, name)
    return perf_view.build(child.parent / 'ep', child)


def _ops(sec):
    return {o['op']: o for o in sec['reuse']['ops']}


def test_ledger_parse_by_column_name(tmp_path):
    _w(tmp_path / 'perf-reuse-ledger.md',
       '| round | extra | level | op | target % | measured % own roofline | reason |\n|---|---|---|---|---|---|---|\n'
       '| R2 | z | G6 | a_op | 70 | 55 % | slow |\n| R3 | z | G2 | a_op | 70 | 65 | again |\n')
    rows, why = perf_view._reuse_ledger(tmp_path)
    assert why is None and len(rows) == 1
    r = rows[0]
    assert (r['op'], r['level'], r['ko'], r['budget'], r['pct'], r['target_pct'], r['reason']) == \
        ('a_op', 'G2', False, None, 65.0, 70.0, 'again') and r['rows_seen'] == 2 and r['round_cell'] == 'R3'
    assert 'no KO' in r['route']


def test_ledger_values_and_g7_budget(tmp_path):
    _w(tmp_path / 'perf-reuse-ledger.md', LEDGER)
    rows, _ = perf_view._reuse_ledger(tmp_path)
    by = {r['op']: r for r in rows}
    assert by['sdp_prefill']['pct'] == 82.0 and by['sdp_prefill']['e2e_ms'] == 1.2
    assert by['sdp_prefill']['kernel'] == 'sdp_prefill_cascade' and by['sdp_prefill']['commit'] == 'c1'
    assert by['sdp_prefill']['ko'] is True and by['sdp_prefill']['budget'] == '6'
    assert by['moe_up']['level'] == 'G7' and by['moe_up']['budget'] == '14' and by['moe_up']['ko'] is True
    _w(tmp_path / 'perf-reuse-ledger.md', HEAD + '| x_op | none | k | abc | 1 | 1 | R1 | r |\n')
    r = perf_view._reuse_ledger(tmp_path)[0][0]
    assert r['level'] is None and r['level_reason'] == 'no G0-G7 in level cell'
    assert r['pct'] is None and r['pct_reason'].startswith('not a number')


def test_round_cell_mapping():
    rows = [{'n': 1, 'metric': 'prefill-4k', 'optimize': 'run'}, {'n': 2, 'metric': 'decode-4k', 'optimize': 'run'},
            {'n': 3, 'metric': 'prefill-8k', 'optimize': 'skip'}, {'n': 4, 'metric': 'prefill-8k', 'optimize': 'run'}]
    f = perf_view._reuse_round_n
    assert f('3', rows) == (3, None) and f('R3', rows) == (3, None)
    assert f('P1', rows) == (1, None) and f('P2', rows) == (4, None) and f('D1', rows) == (2, None)
    assert f('D2', rows)[0] is None and 'D2' in f('D2', rows)[1]
    assert f('', rows) == (None, 'empty') and f('later', rows)[0] is None


def test_round_cell_trailing_r_forms():
    f = perf_view._reuse_round_n
    for cell, n in (('decode_4k r6', 6), ('prefill_4k r2', 2), ('decode_8k R3', 3), ('R3', 3), ('3', 3)):
        assert f(cell, []) == (n, None), cell
    assert f('P1', [{'n': 5, 'metric': 'prefill-4k', 'optimize': 'run'}]) == (5, None)
    n, why = f('open (t175 re-visit)', [])
    assert n is None and why.startswith('unknown round cell')       # no round: counted for no round
    assert f('decode_4k r6x', [])[0] is None                        # the number must end the cell


def _row(op, lvl, rnd, reason='r'):
    return {'op': op, 'level': lvl, 'level_n': int(lvl[1]) if lvl else None, 'ko': int(lvl[1]) >= 4 if lvl else None,
            'budget': {'G6': '10'}.get(lvl), 'round_n': rnd, 'reason': reason}


def test_round_reuse_aggregates_all_ops():
    ops = [_row('a', 'G0', 6, 'bit-identical (d-x-one)'), _row('b', 'G3', 6, 'fused (d-x-two)'),
           _row('c', 'G1', 6, 'skip'), _row('z', 'G6', 8, 'ko run')]
    a = perf_view._round_reuse(ops, 6)
    assert a['ko'] is False and a['level'] == 'G3' and a['budget'] is None and a['op'] == 'a + b + c'
    assert a['reason'] == '3 ops: fused (d-x-two)' and a['decision_id'] == 'd-x-one'
    assert [o['op'] for o in a['ops']] == ['a', 'b', 'c']
    # a ko row + a non-ko row of the same round: ko True, the ko op's budget
    ops.append(_row('k', 'G6', 6, 'ko'))
    b = perf_view._round_reuse(ops, 6)
    assert b['ko'] is True and b['level'] == 'G6' and b['budget'] == '10'
    one = perf_view._round_reuse(ops, 8)
    assert one['reason'] == 'ko run' and one['op'] == 'z' and one['ko'] is True
    assert perf_view._round_reuse(ops, 3) is None


def test_round_without_row_says_no_ledger_row():
    sec = _sec('reuse-partial')
    r3 = [r for r in sec['rounds'] if r['n'] == 3][0]
    assert 'reuse' not in r3 and r3['reuse_reason'] == 'no ledger row'
    assert all('reuse_reason' not in r for r in sec['rounds'] if 'reuse' in r)


REAL = HEAD + ''.join(f'| {op} | {lv} | k / c | 50 | 80 | 1 | {rc} | {rs} |\n' for op, lv, rc, rs in (
    ('moe prefill shape', 'next: G6 KO budget 10', 'open (t175 re-visit)', 'open op'),
    ('sdp lgrf', 'next: G5/G6 KO', 'open (t175 re-visit)', 'open op'),
    ('moe decode shape', 'G6 KO budget 10 (r8 run)', 'decode_4k r8', 'KO run d-s3p-r8'),
    ('per-row head loops', 'G0 (G1 fallback)', 'prefill_4k r2', 'd-s3p-r2-perrow'),
    ('small f32 matvec', 'G0 (G1 fallback)', 'decode_8k r3', 'd-s3p-r3-f32'),
    ('host scratch alloc', 'G0 (no G1-G7)', 'prefill_8k r4', 'd-s3p-r4-scratch'),
    ('h2d copy row', 'none (G0 no-op)', 'decode_4k r5', 'd-s3p-r5-copy'),
    ('gate_apply', 'G0', 'decode_4k r6', 'd-s3p-r6-glue'),
    ('message-gate epilogue', 'G3 (G0 declined)', 'decode_4k r6', 'd-s3p-r6-glue'),
    ('copy_f32 helper', 'G0', 'decode_4k r6', 'd-s3p-r6-copy'),
    ('sliding gated rms', 'G0 host-only', 'decode_4k r6', 'd-s3p-r6-glue'),
    ('l2clip', 'deferred (G1 candidates)', 'decode_4k r6', 'd-s3p-r6-glue'),
    ('moe small-nt', 'G3 (no KO)', 'decode_4k r1', 'd-s3p-r1-moe'),
    ('moe R/PD retune', 'G3 (no KO)', 'decode_4k r7', 'd-s3p-r7-g3-nogo')))


def test_real_ledger_shape_gives_reuse_for_rounds_1_to_8(tmp_path):
    _w(tmp_path / 'perf-reuse-ledger.md', REAL)
    out = perf_view._reuse(tmp_path, None, [], [], {})
    agg = {n: perf_view._round_reuse(out['ops'], n) for n in range(1, 9)}
    assert all(agg.values()), [n for n, a in agg.items() if not a]
    assert [n for n, a in agg.items() if a['ko']] == [8]
    assert agg[8]['level'] == 'G6' and agg[8]['budget'] == '10'
    assert agg[6]['level'] == 'G3' and len(agg[6]['ops']) == 5 and agg[6]['decision_id'] == 'd-s3p-r6-glue'
    assert agg[1]['level'] == 'G3' and agg[7]['level'] == 'G3'
    assert all(agg[n]['level'] == 'G0' for n in (2, 3, 4, 5))
    # the open ops carry no round and are counted for none
    assert [o['round_n'] for o in out['ops'][:2]] == [None, None]


def test_absent_and_bad_ledger_no_warning():
    for name, reason in (('reuse-absent', 'no perf-reuse-ledger.md in task dir'),
                         ('reuse-bad', 'perf-reuse-ledger.md has no op/level table')):
        sec = _sec(name)
        assert sec['reuse']['present'] is False and sec['reuse']['reason'] == reason and sec['reuse']['ops'] == []
        assert not [w for w in sec['warnings'] if str(w).startswith('reuse:')]


def test_cited_decision_lookup_and_missing_id():
    ops = _ops(_sec('reuse-mixed'))
    d = ops['sdp_prefill']['decision']
    assert d['id'] == 'd-reuse-a' and d['chosen'] == 'G5' and [a['id'] for a in d['alternatives']] == ['G3', 'G5']
    assert ops['sdp_prefill']['round_n'] == 1 and ops['sdp_decode']['round_n'] == 2 and ops['moe_up']['round_n'] == 3
    gone = ops['sdp_decode']
    assert gone['decision'] is None and 'not in the decision ledger' in gone['decision_reason']
    assert ops['moe_up']['decision'] is None and ops['moe_up']['decision_reason'] == 'no decision id in the row'


def test_window_record_for_open_round():
    sec = _sec('reuse-mixed')
    cur = sec['reuse']['current']
    assert cur['source'] == 'record' and cur['decision_id'] == 'd-reuse-r4'     # d-reuse-old is before the round start
    assert cur['round_n'] == 4 and cur['op'] == 'sdp_decode' and cur['level'] == 'G5' and cur['ko'] is True
    assert cur['reason'] and [a['id'] for a in cur['candidates']] == ['G3', 'G5']
    assert sec['reuse']['current_reason'] is None


def test_current_source_order():
    assert _sec('reuse-mixed')['reuse']['current']['source'] == 'record'
    led = _sec('reuse-ledger')['reuse']
    assert led['current']['source'] == 'ledger' and led['current']['op'] == 'rmsnorm' and led['current']['level'] == 'G4'
    la = _sec('reuse-launch')['reuse']
    assert la['current']['source'] == 'launch-args' and la['current']['level'] == 'G6' and la['current']['ko'] is True
    # neither a record nor a ledger row nor launch args: no current, with the reason
    c, why = perf_view._reuse_current([{'optimize': 'run', 'at': '2026-12-05T01:10:00Z', 'run': {}}],
                                      [{'n': 1}], [], None, {})
    assert c is None and why == 'no reuse decision recorded yet for R1'
    assert perf_view._reuse_current([], [], [], None, {}) == (None, 'no open round')


def test_reopen_marker_three_states():
    yes = _ops(_sec('reuse-mixed'))
    assert yes['sdp_decode']['reopen'] == 'yes' and 'R4' in yes['sdp_decode']['reopen_why']
    assert 'sdp_decode' in _sec('reuse-mixed')['reuse']['current']['reopened']
    cand = _ops(_sec('reuse-ledger'))
    assert cand['sdp_decode']['reopen'] == 'candidate'
    assert cand['sdp_prefill']['reopen'] is None and cand['moe_up']['reopen'] is None


def test_rounds_ledger_and_open_round_reuse():
    sec = _sec('reuse-mixed')
    byn = {r['n']: r for r in sec['rounds']}
    assert byn[1]['reuse']['op'] == 'sdp_prefill' and byn[1]['reuse']['level'] == 'G5' and byn[1]['reuse']['ko'] is True
    assert byn[3]['reuse']['level'] == 'G7' and byn[3]['reuse']['budget'] == '14'
    assert byn[4]['reuse']['decision_id'] == 'd-reuse-r4'
    led = [x for x in sec['ledger'] if x.get('n') == 1]
    r1 = byn[1]['reuse']
    assert led and led[0]['reuse'] == {'level': 'G5', 'ko': True, 'budget': r1['budget'], 'op': 'sdp_prefill',
                                       'reason': r1['reason'], 'decision_id': 'd-reuse-a'}
    orr = sec['inprogress']['open_round']
    assert orr['n'] == 4 and orr['reuse']['decision_id'] == 'd-reuse-r4'
    assert [r.get('reuse') for r in sec['rounds'] if r['n'] == 2][0]['level'] == 'G3'


def test_ko_marks_progress_and_ledger_data():
    sec = _sec('reuse-partial')
    pr = {r['n']: r for r in sec['progress']['rounds']}
    for n in (1, 2, 4):
        ru = pr[n]['reuse']
        assert ru and ru['level'] and isinstance(ru['ko'], bool) and 'decision_id' in ru
    assert pr[1]['reuse']['decision_id'] == 'd-reuse-a' and pr[4]['reuse']['decision_id'] == 'd-reuse-r4'
    assert pr[3]['reuse'] is None
    led = [x for x in sec['ledger'] if x.get('n') == 1][0]['reuse']
    assert 'budget' in led and 'reason' in led and led['decision_id'] == 'd-reuse-a'


def test_ko_marks_absent_all_unknown():
    sec = _sec('reuse-absent')
    assert sec['progress']['rounds'] and all(r['reuse'] is None for r in sec['progress']['rounds'])
    assert not [w for w in sec['warnings'] if str(w).startswith('reuse:')]


def test_ko_marks_page_needles():
    page = (HM / 'static' / 'index.html').read_text(encoding='utf-8')
    for needle in ('function pfKoMark', 'KO: unknown (no reuse record)', 'perf-reuse-rounds', 'pf-kround', 'po-ko',
                   "concat(['KO'])"):
        assert needle in page, needle


def test_lane_reuse_row_ko_and_no_ko():
    ko = _sec('reuse-mixed')
    nodes, edges = perf_flow.lane(ko, [])
    by = {n['id']: n for n in nodes}
    assert {'perfreuse_revisit', 'perfreuse_scan', 'perfreuse_level', 'perfreuse_kdi'} <= set(by)
    assert by['perfreuse_kdi']['state'] == 'skipped' and by['perfreuse_level']['note'].startswith('G5')
    assert by['perfreuse_revisit']['note'] == 'ledger: 3 ops · 1 re-open'
    lane_y = max(n['y'] for n in nodes if n['id'].startswith('perf_'))
    assert all(n['y'] == lane_y + 1 for n in nodes if n['id'].startswith('perfreuse_'))
    assert not any(e['to'] == 'perfwf_accept' for e in edges)       # drawn by workflow_row
    no = perf_flow.lane(_sec('reuse-nokko'), [])[0]
    nb = {n['id']: n for n in no}
    assert nb['perfreuse_kdi']['state'] in ('running', 'done') and nb['perfreuse_level']['note'].endswith('no KO')


def test_nokko_fixture_open_round_has_no_ko_run():
    orr = _sec('reuse-nokko')['inprogress']['open_round']
    assert orr['reuse']['ko'] is False and orr['reuse']['op'] == 'rmsnorm_residual'
    assert orr['tuning'] is None


def test_reuse_current_launch_args_lite_only(monkeypatch):
    monkeypatch.setattr(perf_view, '_open_raw', lambda r: True)
    monkeypatch.setattr(perf_view, '_reuse_records', lambda *a, **k: [])
    raw, rows = [{'at': None}], [{'n': 4}]
    wf = {'present': True, 'for_round': True, 'mode': None, 'budget_max': 2}
    assert perf_view._reuse_current(raw, rows, [], '.', wf) == (None, 'no reuse decision recorded yet for R4')
    cur, why = perf_view._reuse_current(raw, rows, [], '.', dict(wf, mode='lite'))
    assert why is None and cur['level'] == 'G4' and cur['source'] == 'launch-args'


def test_lane_reuse_row_absent_and_no_perf():
    nodes, _ = perf_flow.lane(_sec('reuse-absent'), [])
    assert {n['id']: n for n in nodes}['perfreuse_revisit']['note'] == 'no ledger'
    assert perf_flow.lane({}, []) == ([], [])
    assert perf_flow.lane(perf_view.empty(), []) == ([], [])


def test_workflow_row_edge_swap():
    for name, ko in (('reuse-mixed', True), ('reuse-nokko', False)):
        sec = _sec(name)
        lane_nodes, _ = perf_flow.lane(sec, [])
        nodes, edges = perf_flow.workflow_row(sec, lane_nodes)
        top = max(n['y'] for n in lane_nodes)
        assert nodes and all(n['y'] == top + 1 for n in nodes)
        first = edges[0]
        assert (first['from'], first['to']) == ('perfreuse_level', 'perfwf_accept') and first['label'] == 'G4-G7 KO run'
        if not ko:
            assert first['state'] == 'idle' and first['count'] == 0
    plain = [n for n in perf_flow.lane(_sec('reuse-mixed'), [])[0] if not n['id'].startswith('perfreuse_')]
    assert perf_flow.workflow_row(_sec('reuse-mixed'), plain)[1][0]['from'] == 'perf_optimize'


def test_artifacts_rows_and_catalogue(tmp_path):
    rounds = _sec('reuse-mixed')['rounds']
    out = artifacts.section({'task': 't', 'files': []}, None, [], [], [], {}, {}, {}, {}, None, rounds)
    rows = {f['path']: f for f in out['files']}
    r1 = rows['perf-reuse-r1-sdp_prefill']
    assert r1['stage'] == 'perf_optimize' and r1['owner'] == 'perf_optimize' and r1['versioned'] is False
    assert r1['round'].startswith('G5 · KO 6') and r1['round'].endswith('d-reuse-a')
    assert 'perf-reuse-r4-sdp_decode' in rows
    st = {s['node']: s for s in out['stages']}['perf_optimize']
    assert st['label'] == 'Tune kernels' and 'perf-reuse-r1-sdp_prefill' in st['files']
    none = artifacts.section({'task': 't', 'files': []}, None, [], [], [], {}, {}, {}, {})
    assert not [f for f in none['files'] if f['path'].startswith('perf-reuse')]
    _w(tmp_path / 'perf-reuse-ledger.md', LEDGER)
    assert {r['rel']: r['owner'] for r in artifacts.catalogue(tmp_path)} == {'perf-reuse-ledger.md': 'perf_optimize'}


def test_perf_reuse_anchors_in_sources():
    model = FLOW['flows']['perf_reuse']
    assert {n['id'] for n in model['nodes']} == {'perfreuse_revisit', 'perfreuse_scan', 'perfreuse_level', 'perfreuse_kdi'}
    anchors = list(flow_verify.iter_anchors(model))
    assert anchors and len(model['edges']) == 6
    assert '.claude/agents/kernel-perf-optimization.md' in flow_verify.SOURCES
    for a in anchors:
        assert a['file'] in flow_verify.SOURCES, a
        text = flow_verify.norm((REPO / a['file']).read_bytes().decode('utf-8', 'replace'))
        assert flow_verify.norm(a['quote']) in text, a


# ---------------------------------------------------------------------------------------------------------------------
# WP2: six shots of the page (sketches A-E of plan-lite) at 1600 px through the chrome-headless-shot skill.
# Each shot: build_reuse tree -> server.State.collect_once snapshot -> perf_layout.check (dom_probe, width 1600, zero
# hover/hscroll/clip/overlap/spill/svg_overlap) + DOM text asserts -> render_static html -> shot.py PNG -> `SHOT <name>`.
# Gate: the perfshots gate verbatim (Chrome installed, skill present, same two `SKIP:` prints).
# Bounds: six shots, each one shot.py (`timeout=120`) and one dom_probe; the loop spawns nothing else.
# ---------------------------------------------------------------------------------------------------------------------
import os  # noqa: E402

import pytest  # noqa: E402

import llm_backend  # noqa: E402
import perf_layout  # noqa: E402
import server  # noqa: E402
from test_harness_monitor_perfshots import SHOT_PY, _check, _clean, _gate, _mkdir, _render  # noqa: E402

TAIL = 'hover=0 hscroll=0 clip=0 overlap=0 spill=0 svg_overlap=0'
FRAME_CAP = 8000   # step 4 (#perf-reuse) and #art sit below 4000 px, past the perfshots `_shot` cap


def _shot(name, url, out_root, bottom):
    """Copy of the perfshots `_shot` (shared driver, not edited) with FRAME_CAP: page-top shot at 1600 px, H = bottom + 40."""
    import math
    import subprocess
    bottom = int(math.ceil(bottom))
    _check(bottom + 40 <= FRAME_CAP, f'{name}: bottom {bottom} + 40 exceeds the {FRAME_CAP} px frame cap')
    height = max(700, bottom + 40)
    png = out_root / f'{name}.png'
    r = subprocess.run([sys.executable, str(SHOT_PY), url, str(png), '--size', f'{perf_layout.W},{height}'],
                       capture_output=True, text=True, timeout=120)
    _check(r.returncode == 0, f'{name}: shot.py exit {r.returncode}: {r.stderr.strip()[-200:]}')
    size = png.stat().st_size if png.is_file() else 0
    _check(size > 10000, f'{name}: shot {png} only {size} bytes')
    print(f'SHOT {name} bytes={size} path={png.as_posix()} frame_h={height} bottom={bottom}', flush=True)

# Runs inside the probe page 100 ms after load (perf_layout.check `js`): opens the artifacts fold, then wraps fetch so the
# probe POST carries `reusex` (DOM texts and bottoms) next to the layout and perf facts.
_REUSE_JS = r"""
var af=document.getElementById('art-fold');if(af)af.open=true;
function all(s){return [].slice.call(document.querySelectorAll(s));}
function T(s){var e=document.querySelector(s);return e?(e.textContent||'').trim():null;}
function B(e){var r=e.getBoundingClientRect();return Math.round(r.bottom+window.scrollY);}
function BM(s){var m=-1;all(s).forEach(function(e){m=Math.max(m,B(e));});return m;}
function TB(h){var r=null;all('#s-perf table').forEach(function(t){if(((t.querySelector('thead')||t).textContent||'').indexOf(h)>=0)r=t;});return r?(r.textContent||'').trim():null;}
function TBM(h){var m=-1;all('#s-perf table').forEach(function(t){if(((t.querySelector('thead')||t).textContent||'').indexOf(h)>=0)m=Math.max(m,B(t));});return m;}
function facts(){return {
  now_reuse:T('#perf-now-reuse'),now_text:T('#perf-now'),steps:T('#perf-steps')||T('#perf-now'),reuse_text:T('#perf-reuse'),
  reuse_rows:all('#perf-reuse tr.pf-ruse').length,
  reopen_yes:all('#perf-reuse .pf-reopen.yes').map(function(e){return e.textContent.trim();}),
  ids:all('g[data-id^=perfreuse_]').map(function(g){return g.getAttribute('data-id');}),
  svg_text:all('svg text').map(function(t){return (t.textContent||'').trim();}).join('|'),
  art_text:T('#art'),
  overall_text:T('#perf-overall'),ko_cells:all('#perf-overall .pf-ko').map(function(e){return (e.textContent||'').trim();}),
  pround:all('#perf-overall .pf-pround').length,
  opt_text:T('#perf-optlist'),opt_ko:all('#perf-optlist .po-ko').map(function(e){return (e.textContent||'').trim();}),
  kround:all('#perf-reuse-rounds tr.pf-kround').map(function(e){return (e.textContent||'').trim();}),
  acc_basis:T('#perf-acc-basis'),acc_closed:all('#perf-optlist .po-acc').map(function(e){return (e.textContent||'').trim();}),
  mtv_text:TB('accept_len (run / basis)'),rounds_text:TB('accept before'),chain_text:T('#perf-chain'),now_acc:T('#perf-now-acc'),
  body_text:T('#s-perf'),
  bottoms:{now:BM('#perf-now'),flow:BM('g[data-id^=perfreuse_],g[data-id^=perfwf_]'),reuse:BM('#perf-reuse'),art:BM('#art'),
    overall:BM('#perf-overall'),opt:BM('#perf-optlist'),kround:BM('#perf-reuse-rounds'),
    basis:BM('#perf-acc-basis'),step5:Math.max(TBM('accept_len (run / basis)'),TBM('accept before')),chain:BM('#perf-chain'),
    nowacc:BM('#perf-now-acc')}};}
var of=window.fetch;window.fetch=function(u,x){var b=null;try{b=JSON.parse(x.body);}catch(e){}
  if(b){try{b.reusex=facts();}catch(e){b.reusex={error:String(e)};}x=Object.assign({},x,{body:JSON.stringify(b)});}
  return of.call(window,u,x);};
"""


def _collect_reuse(work, name, scenario):
    """build_reuse tree -> collect once -> snapshot path."""
    base = work / name
    child = (build_accept if scenario.startswith('accept-') else build_reuse)(base / 'tree', scenario)
    out = base / 'out'
    out.mkdir(parents=True, exist_ok=True)
    llm_backend._PREV.clear()
    state = server.State(server.parse_args(['--out', str(out), '--port', '0', '--host', '127.0.0.1',
                                            '--task-dir', str(child), '--home', str(base / 'home'),
                                            '--laiath', str(base / 'laiath'),
                                            '--projects-dir', str(_mkdir(base / 'projects'))]))
    if scenario.startswith('accept-'):   # the fixture tree is no git repo: the chain needs a fixed commit range
        from unittest import mock
        with mock.patch.object(perf_view, '_git_lines', _fake_git):
            state.collect_once()
    else:
        state.collect_once()
    return out / 'snapshot.json'


def _has(text, *needles, what=''):
    for n in needles:
        _check(isinstance(text, str) and n in text, f'{what}: {n!r} not in {str(text)[:300]!r}')


def _one(name, scenario, work, out_root, expect, bottom, open_art=False):
    snap = _collect_reuse(work, name, scenario)
    js = (_OPEN_SECS + _REUSE_JS) if scenario.startswith('accept-') else _REUSE_JS
    r = perf_layout.check(snap, work / name / 'probe', name, js=js)
    _clean(name, r)
    x = r['probe'].get('reusex')
    _check(isinstance(x, dict) and 'error' not in x, f'{name}: reusex facts {x}')
    expect(x)
    static = work / name / 'static' / 'index.html'
    _render(snap, static)
    if open_art or scenario.startswith('accept-'):   # the page keeps #art-fold and the step folds closed on load; the PNG shows them open
        page = static.read_text(encoding='utf-8')
        opener = ("<script>function __oa(){var f=document.getElementById('art-fold');if(f)f.open=%s;"
                  "[].slice.call(document.querySelectorAll('#s-perf details')).forEach(function(d){d.open=%s;});}"
                  "__oa();window.addEventListener('load',__oa);</script>") % (
            'true' if open_art else 'false', 'true' if scenario.startswith('accept-') else 'false')
        static.write_text(page.replace('</body>', opener + '</body>', 1), encoding='utf-8')
    b = x['bottoms'][bottom]
    _check(b > 0, f'{name}: bottom {bottom} = {b}')
    print(f'REUSESHOT {name} shown=1 {TAIL} bottom={bottom}:{b}', flush=True)
    _shot(name, static.resolve().as_uri(), out_root, b)


def _e_now(x):
    _has(x['now_reuse'], 'G5', 'KO budget 6', what='reuse-now #perf-now-reuse')
    _has(x['steps'], 'G5 · KO', what='reuse-now stepper sub-label')


def _e_nokko(x):
    _has(x['now_reuse'], 'kernel-design-impl', 'no KO', 'rmsnorm_residual', what='reuse-nokko-now #perf-now-reuse')
    _has(x['now_text'], 'no KO run: hand-off to kernel-design-impl', what='reuse-nokko-now #perf-now')
    _check('Kernel Optimizer (KO)' not in x['now_text'], f'reuse-nokko-now shows a KO block: {x["now_text"][:300]!r}')


def _e_flow(x):
    want = sorted('perfreuse_' + k for k in ('revisit', 'scan', 'level', 'kdi'))
    _check(sorted(set(x['ids'])) == want, f'reuse-flow ids {x["ids"]}')
    _has(x['svg_text'], 'G4-G7 KO run', what='reuse-flow edge label')


def _e_perf(x):
    _check(x['reuse_rows'] == 3, f'reuse-perf: {x["reuse_rows"]} op rows, want 3')
    _check(x['reopen_yes'] == ['yes (-> G4)'], f'reuse-perf: re-open cells {x["reopen_yes"]}')
    _has(x['reuse_text'], 'Reuse levels', 'perf-reuse-ledger.md', what='reuse-perf #perf-reuse')


def _e_art(x):
    _has(x['art_text'], 'perf-reuse-ledger.md', 'perf-reuse-r', 'Tune kernels', what='reuse-artifacts #art')


def _e_absent(x):
    _has(x['reuse_text'], 'no perf-reuse-ledger.md in task dir', what='reuse-absent #perf-reuse')
    _check(x['reuse_rows'] == 0, f'reuse-absent: {x["reuse_rows"]} op rows')


@pytest.mark.heavy
def test_reuseshots_e2e(tmp_path):
    print('')
    _gate()
    out_root = Path(os.environ.get('REUSE_SHOTS_OUT') or (tmp_path / 'shots'))
    out_root.mkdir(parents=True, exist_ok=True)
    work = tmp_path / 'work'
    done = 0
    for name, scen, expect, bottom, art in (
            ('reuse-now', 'reuse-mixed', _e_now, 'now', False),
            ('reuse-nokko-now', 'reuse-nokko', _e_nokko, 'now', False),
            ('reuse-flow', 'reuse-mixed', _e_flow, 'flow', False),
            ('reuse-perf', 'reuse-mixed', _e_perf, 'reuse', False),
            ('reuse-artifacts', 'reuse-mixed', _e_art, 'art', True),
            ('reuse-absent', 'reuse-absent', _e_absent, 'reuse', False)):
        _one(name, scen, work, out_root, expect, bottom, art)
        done += 1
    _check(done == 6, f'{done} shots done')
    print(f'REUSESHOTS-DONE {done}', flush=True)


def _e_ko_overall(x):
    _check(len(x['ko_cells']) == x['pround'] and x['pround'] > 0, f'ko-overall: {len(x["ko_cells"])} marks, {x["pround"]} rounds')
    joined = ' | '.join(x['ko_cells'])
    _has(joined, 'G5 · KO budget 6', 'no KO (kernel-design-impl)', 'KO: unknown (no reuse record)', what='ko-overall cells')


def _e_ko_closed(x):
    _check(len(x['opt_ko']) >= 1, 'ko-closed: no po-ko entry')
    joined = ' | '.join(x['opt_ko'])
    _has(joined, 'KO', what='ko-closed entries')
    _check(any('d-reuse-' in t for t in x['opt_ko']), f'ko-closed: no d-reuse- id in {x["opt_ko"]}')
    if not any('KO: unknown (no reuse record)' in t for t in x['opt_ko']):
        print('KO-CLOSED-NOTE R3 is not a closed row in this fixture; the unknown entry is asserted in ko-overall/ko-perround', flush=True)


def _e_ko_now(x):
    _has(x['now_reuse'], 'G5', what='ko-now #perf-now-reuse')
    _check('· KO' in x['steps'] or '· no KO' in x['steps'], f'ko-now stepper sub-label: {x["steps"][:300]!r}')


def _e_ko_perround(x):
    _check(len(x['kround']) == 4, f'ko-perround: {len(x["kround"])} rows, want 4')
    _check(any('no ledger row' in t for t in x['kround']), 'ko-perround: no `no ledger row` row')
    _check(any('(open)' in t for t in x['kround']), 'ko-perround: no open row')


@pytest.mark.heavy
def test_koshots_e2e(tmp_path):
    print('')
    _gate()
    out_root = Path(os.environ.get('REUSE_SHOTS_OUT') or (tmp_path / 'shots'))
    out_root.mkdir(parents=True, exist_ok=True)
    work = tmp_path / 'work'
    done = 0
    for name, expect, bottom in (('ko-overall', _e_ko_overall, 'overall'), ('ko-closed', _e_ko_closed, 'opt'),
                                 ('ko-now', _e_ko_now, 'now'), ('ko-perround', _e_ko_perround, 'kround')):
        _one(name, 'reuse-partial', work, out_root, expect, bottom)
        done += 1
    _check(done == 4, f'{done} shots done')
    print(f'KOSHOTS-DONE {done}', flush=True)


@pytest.mark.heavy
def test_existing_perf_shots_regress(tmp_path, monkeypatch):
    # the 4000 px cap of the shared `_shot` has no source (31ffbb5ae) and the HEAD page already exceeds it; d-mkf-v5-framecap
    import test_harness_monitor_perfshots as ps
    import test_harness_monitor_perfwfshots as pw
    monkeypatch.setattr(ps, '_shot', _shot)
    monkeypatch.setattr(pw, '_shot', _shot)
    for fn, mod, name in ((ps.test_perfshots_e2e, ps, 'e2e'), (ps.test_perfshots_controls, ps, 'controls'),
                          (ps.test_perfshots_trust, ps, 'trust'), (pw.test_wfshots_e2e, pw, 'wf-e2e'),
                          (pw.test_wfshots_control, pw, 'wf-control')):
        d = tmp_path / name
        d.mkdir()
        fn(d)
    print('PERFSHOTS-REGRESS-DONE 5', flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# R8 accept rate (perf.accept): parse, join, speculative-only, unknown, page needles, six shots (V9 smoke, V10 shots)
# ---------------------------------------------------------------------------------------------------------------------
def _acc_sec(name, git=False):
    from unittest import mock
    root = Path(laiath_tmp.mkdtemp(prefix='perfaccept-'))
    child = build_accept(root, name)
    if not git:
        return perf_view.build(child.parent / 'ep', child)
    with mock.patch.object(perf_view, '_git_lines', _fake_git):
        return perf_view.build(child.parent / 'ep', child)


def test_accept_parse_lines():
    f = perf_view._accept_of
    pa = 'PERF_ACCEPT accept_len=3.31 basis_accept_len=4.35 width=8 drafted=1200 accepted=397'
    rd = 'V21 ROUND accept_len=3.00 drafted=900 accepted=300'
    mtp = 'PERF_MTP drafted=1200 accepted=397 accept_rate=0.331'
    a = f({'evidence': [rd, mtp, pa]})   # PERF_ACCEPT wins over ROUND and PERF_MTP, whatever the order
    assert (a['source'], a['accept_len'], a['basis_accept_len'], a['width'], a['drafted'], a['accepted']) == \
        ('PERF_ACCEPT', 3.31, 4.35, 8.0, 1200, 397) and abs(a['rate'] - 0.331) < 1e-9
    b = f({'evidence': [rd, mtp]})
    assert b['source'] == 'ROUND' and b['accept_len'] == 3.0
    c = f({'evidence': {'line': mtp}})
    assert c['source'] == 'PERF_MTP' and c['accept_len'] is None and c['drafted'] == 1200
    assert f({'evidence': ['PERF_MTP none']}) is None and f({'evidence': 'no accept here'}) is None and f({}) is None
    assert f({'evidence': pa + '\n' + mtp})['source'] == 'PERF_ACCEPT'   # string evidence splits on lines


def test_accept_spec_rounds_and_points():
    sec = _acc_sec('accept-spec', git=True)
    ac = sec['accept']
    assert ac['present'] and ac['speculative'] and ac['width'] == 8 and ac['basis_accept_len'] == 4.35
    assert ac['by_point']['decode-4k']['accept_len'] == 3.31 and ac['by_point'].get('decode-8k') is None
    m = {x['id']: x for x in sec['metrics']}
    assert m['decode-4k']['accept']['accept_len'] == 3.31
    assert m['decode-8k']['accept'] is None and 'no accept line' in m['decode-8k']['accept_reason']
    assert 'accept' not in m['prefill-4k'] and 'accept' not in m['prefill-8k']   # decode points only
    r2 = next(r for r in sec['rounds'] if r['n'] == 2)
    assert r2['accept']['before']['accept_len'] == 3.10 and r2['accept']['after']['accept_len'] == 3.31
    r4 = next(r for r in sec['rounds'] if r['n'] == 4)
    assert r4['accept']['before'] is None and r4['accept']['after'] is None and r4['accept']['after_reason']
    assert all('accept' not in r for r in sec['rounds'] if r['metric'].startswith('prefill'))
    led = [x for x in sec.get('ledger') or [] if x.get('n') == 2]
    assert not led or led[0]['accept']['after']['accept_len'] == 3.31
    ch = (sec.get('inprogress') or {}).get('chain')
    assert ch is not None, sec['warnings']   # the fake git range c1..c2 gives a chain
    got = {r['commit']: r['accept'] for r in ch['rows']}
    assert got.get('c2', {}).get('decode-4k') == 3.31 and got.get('c1', {'decode-4k': 3.10}).get('decode-4k') == 3.10
    o = sec['inprogress']['open_round']
    assert o['metric'].endswith('decode-8k') and o['accept'] is None and o['accept_reason']
    assert not [w for w in sec['warnings'] if str(w).startswith('accept:')]


def test_accept_nonspec_adds_nothing():
    sec = _acc_sec('accept-ar', git=True)
    assert sec['accept'] == dict(present=False, speculative=False, reason='not speculative (spec_width <= 1)')
    assert all('accept' not in m and 'accept_reason' not in m for m in sec['metrics'])
    assert all('accept' not in r for r in sec['rounds'])
    ip = sec.get('inprogress') or {}
    assert all('accept' not in r for r in (ip.get('chain') or {}).get('rows', []))
    assert 'accept' not in (ip.get('open_round') or {})
    assert not [w for w in sec['warnings'] if str(w).startswith('accept:')]


def test_accept_noline_unknown():
    sec = _acc_sec('accept-noline')
    ac = sec['accept']
    # plan-lite.md:261: by_point keys every decode point, None when it has no record
    assert ac['speculative'] and ac['by_point'] == {'decode-4k': None, 'decode-8k': None}
    assert ac['reason'] == 'no accept line in validation-runs.jsonl'
    m = {x['id']: x for x in sec['metrics']}
    assert m['decode-4k']['accept'] is None and m['decode-4k']['accept_reason']
    r2 = next(r for r in sec['rounds'] if r['n'] == 2)
    assert r2['accept']['before'] is None and r2['accept']['after'] is None
    assert r2['accept']['before_reason'] and r2['accept']['after_reason']
    assert not [w for w in sec['warnings'] if str(w).startswith('accept:')]   # missing data is not a warning


def test_accept_page_needles():
    page = (HM / 'static' / 'index.html').read_text(encoding='utf-8')   # HM is already the scripts dir
    for n in ('function pfAcc', 'accept: unknown', 'perf-acc-basis', 'po-acc', 'perf-now-acc', 'accept_len (run / basis)',
              'accept before'):
        assert n in page, n
    assert 'pf.accept.speculative' in page   # every accept place is gated on the speculative flag


@pytest.mark.heavy
def test_accshots_e2e(tmp_path):
    print('')
    _gate()
    out_root = Path(os.environ.get('REUSE_SHOTS_OUT') or (tmp_path / 'shots'))
    out_root.mkdir(parents=True, exist_ok=True)
    work = tmp_path / 'work'
    done = 0
    for name, scen, expect, bottom in (
            ('acc-basis', 'accept-spec', _e_acc_basis, 'basis'), ('acc-closed', 'accept-spec', _e_acc_closed, 'opt'),
            ('acc-step5', 'accept-spec', _e_acc_step5, 'step5'), ('acc-chain', 'accept-spec', _e_acc_chain, 'chain'),
            ('acc-now', 'accept-spec', _e_acc_now, 'nowacc'), ('acc-ar', 'accept-ar', _e_acc_ar, 'overall')):
        _one(name, scen, work, out_root, expect, bottom)
        done += 1
    _check(done == 6, f'{done} shots done')
    print(f'ACCSHOTS-DONE {done}', flush=True)


def _e_acc_basis(x):
    _has(x['acc_basis'], 'spec width 8', 'basis accept_len 4.35', what='acc-basis #perf-acc-basis')


def _e_acc_closed(x):
    _check(len(x['acc_closed']) >= 1, 'acc-closed: no po-acc entry')
    _has(' | '.join(x['acc_closed']), '3.10', '3.31', what='acc-closed entries')


def _e_acc_step5(x):
    _has(x['mtv_text'], '3.31 / basis 4.35', 'accept: unknown', what='acc-step5 metric table')
    _has(x['rounds_text'], '3.10 → 3.31', what='acc-step5 rounds table')


def _e_acc_chain(x):
    _has(x['chain_text'], 'acc 3.31', what='acc-chain #perf-chain')


def _e_acc_now(x):
    _has(x['now_acc'], 'unknown', what='acc-now #perf-now-acc')   # the open round is decode-8k, which has no accept line


def _e_acc_ar(x):
    _check(x['acc_basis'] is None and x['mtv_text'] is None and x['rounds_text'] is None and x['now_acc'] is None
           and x['acc_closed'] == [], f'acc-ar shows accept places: {x["acc_basis"]!r} {x["now_acc"]!r} {x["acc_closed"]}')
    _check('accept_len' not in (x['body_text'] or ''), 'acc-ar: accept_len in the perf section of an AR session')
