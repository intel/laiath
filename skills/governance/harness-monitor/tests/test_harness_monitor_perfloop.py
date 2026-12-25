# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP3a: perf_view loop state replica vs `epic.py perf-followup` (R3 D11 D12 D13).

Each of the 16 scenarios is built in a `laiath_tmp.mkdtemp` sandbox (own `.laiath/` and `.git/` sentinels, so epic's
root walk stops there), epic runs as a subprocess with cwd = sandbox (one call per scenario, 16 in total, each with a
60 s timeout; the loop is a fixed tuple, nothing re-invokes itself), and the monitor's `perf_view.build` is compared.
Prints `LOOP-PARITY <scenario> epic=<s> view=<v> may_block=<0|1> ok=<0|1>` and `LOOP-PARITY-DONE n=<k> fail=<f>`.
"""
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
REPO = HERE.parents[3]
sys.path.insert(0, str(HM))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / '.laiath' / 'scripts'))
import laiath_tmp  # noqa: E402
import perf_fixtures  # noqa: E402
import perf_view  # noqa: E402

EPIC = REPO / '.laiath' / 'scripts' / 'epic.py'
LINE = re.compile(r'^PERF-LOOP round=(\d+) cap=(\d+) .*state=(\S+)', re.M)


def _epic(sandbox, child):
    cp = subprocess.run([sys.executable, str(EPIC), 'perf-followup', str(child)], cwd=sandbox,
                        capture_output=True, text=True, timeout=60)
    m = LINE.search(cp.stdout)
    if cp.returncode != 0 or not m:
        return 'refused', None, None
    return m.group(3), int(m.group(1)), int(m.group(2))


def _run_all():
    out = {}
    for name in perf_fixtures.LOOP_SCENARIOS:
        sandbox = Path(laiath_tmp.mkdtemp(prefix='perfloop-'))
        child = perf_fixtures.build_loop(sandbox, name)
        es, ek, ecap = _epic(sandbox, child)
        sec = perf_view.build(child.parent / 'ep', child)
        out[name] = (es, ek, ecap, sec['loop'], sec)
    return out


def test_parity_all_scenarios():
    res = _run_all()
    fail = 0
    for name, (es, ek, ecap, lp, sec) in res.items():
        v, mb = lp['state'], lp['may_block']
        ok = v == es or (es == 'refused' and v == 'undetermined') or (es == 'blocked' and mb is True)
        fail += 0 if ok else 1
        print(f"LOOP-PARITY {name} epic={es} view={v} may_block={int(bool(mb))} ok={int(ok)}")
    print(f"LOOP-PARITY-DONE n={len(res)} fail={fail}")
    assert len(res) == 16 and fail == 0
    # epic's own states per scenario (guards a fixture that drifts into `refused` everywhere)
    exp = {'awaiting-run-result': 'awaiting-run-result', 'stopped': 'stopped', 'capped': 'capped',
           'plateau': 'plateau', 'exhausted': 'exhausted', 'open': 'open', 'extension': 'open', 'mid-loop': 'open',
           'met-unvisited': 'open', 'none-round': 'open', 'blocked': 'blocked', 'post-exit': 'refused',
           'refused': 'refused', 'refused-ctx': 'refused', 'refused-bound': 'refused'}
    # quoted-numbers: epic coerces with float(); either it runs (view must not be undetermined) or it refuses
    # later (view must refuse the same way) - the per-scenario parity above already asserts that; pin the pair here
    q = res.pop('quoted-numbers')
    assert (q[0] == 'refused') == (q[3]['state'] == 'undetermined')
    assert {n: r[0] for n, r in res.items()} == exp
    res['quoted-numbers'] = q
    for n in ('refused-ctx', 'refused-bound'):
        assert res[n][3]['state'] == 'undetermined' and res[n][3]['reason'], n
        assert res[n][3]['metrics_source'] is None, n
    assert res['blocked'][3]['may_block'] is True and res['blocked'][3]['state'] == 'open'
    assert res['refused'][3]['state'] == 'undetermined' and res['refused'][3]['reason']
    assert res['post-exit'][3]['state'] == 'undetermined'


def test_parity_counts_and_source():
    res = _run_all()
    for name, (es, ek, ecap, lp, sec) in res.items():
        if ek is None:
            continue
        # per phase k = all rounds of the phase, cap = 5 + extensions; epic prints the cap total and round k
        assert sum(p['cap'] for p in lp['phases'].values()) == ecap, name
        assert (lp['rounds'] + 1 if lp['state'] == 'open' else lp['rounds']) == ek or es == 'blocked', name
        assert lp['metrics_source'] == 'perf-targets+validation-status', name
    cap = res['capped'][3]
    assert cap['phases'] == {'prefill': {'k': 5, 'cap': 5}, 'decode': {'k': 5, 'cap': 5}}
    ext = res['extension'][3]
    assert ext['phases']['prefill'] == {'k': 5, 'cap': 6} and ext['extensions'] == 1
    pl = res['plateau'][3]
    assert pl['plateau'] == {'count': 3, 'of': 3, 'judged': 3} and pl['current'] is not None
    assert res['exhausted'][3]['plateau']['count'] == 0 and res['exhausted'][3]['current'] is None


def test_parity_replica_only(tmp_path, monkeypatch):
    # stage_io unimportable: the file-only replica decides, note says capabilities were not checked
    sandbox = Path(laiath_tmp.mkdtemp(prefix='perfloop-'))
    child = perf_fixtures.build_loop(sandbox, 'quoted-numbers')
    via_so = perf_view.build(child.parent / 'ep', child)['loop']
    monkeypatch.setattr(perf_view, '_stage_io', lambda td: None)
    rep = perf_view.build(child.parent / 'ep', child)['loop']
    assert rep['state'] == via_so['state'] and rep['reason'] == 'capabilities not checked'
    sandbox = Path(laiath_tmp.mkdtemp(prefix='perfloop-'))
    child = perf_fixtures.build_loop(sandbox, 'refused-ctx')
    assert perf_view.build(child.parent / 'ep', child)['loop']['state'] == 'undetermined'


def test_stage_io_check_raise_is_undetermined(tmp_path, monkeypatch):
    # stage_io importable but its check raises: view undetermined with the exception named, no replica fallback
    sandbox = Path(laiath_tmp.mkdtemp(prefix='perfloop-'))
    child = perf_fixtures.build_loop(sandbox, 'quoted-numbers')
    so = perf_view._stage_io(child)
    if so is None:
        import pytest
        pytest.skip('stage_io not importable')

    def boom(*a, **k):
        raise ValueError('x')
    monkeypatch.setattr(so, '_perf_targets_ok', boom)
    res = perf_view._verdict_metrics(child)
    assert res[0] is None and res[1].startswith('stage_io check raised: ValueError') and res[3] is None, res


def test_parity_midloop_has_no_handoff_metrics(tmp_path):
    child = perf_fixtures.build_loop(tmp_path, 'mid-loop')
    ent = perf_view._find_perf_entry(child.parent / 'ep', child.name)
    assert 'metrics' not in ent['perf']
    sec = perf_view.build(child.parent / 'ep', child)
    assert sec['loop']['state'] == 'open' and sec['loop']['metrics_source'] == 'perf-targets+validation-status'
    assert [m['id'] for m in sec['metrics']] == list(perf_fixtures._IDS)


def test_parity_handoff_fallback(tmp_path):
    child = perf_fixtures.build(tmp_path)
    sec = perf_view.build(child.parent / 'ep', child)
    assert sec['loop']['metrics_source'] == 'handoff'
    assert sec['loop']['state'] == 'awaiting-run-result'
    assert sec['loop']['phases']['prefill'] == {'k': 2, 'cap': 5}


def test_parity_handoff_fallback_unreadable_child_only(tmp_path):
    # td None: no child dir to read, handoff metrics are the fallback
    child = perf_fixtures.build(tmp_path / 'a')
    sec = perf_view.build(child.parent / 'ep', None)
    assert sec['loop']['metrics_source'] == 'handoff' and sec['loop']['state'] != 'undetermined'
    # readable child with an unusable perf-targets.yaml: epic refuses -> undetermined, no handoff fallback
    child = perf_fixtures.build(tmp_path / 'b')
    (child / 'perf-targets.yaml').write_text('metrics: [\n', encoding='utf-8')
    sec = perf_view.build(child.parent / 'ep', child)
    assert sec['loop']['state'] == 'undetermined' and sec['loop']['reason']
    assert sec['loop']['metrics_source'] is None


# --- WP3b: perf lane in the flow graph (R3 D10 D11 D12; cases V01 V02 V03) ---
import perf_flow  # noqa: E402


def _lane_sec(tmp_path):
    child = perf_fixtures.build(tmp_path)
    return perf_view.build(child.parent / 'ep', child)


def test_lane_nodes_edges(tmp_path):
    sec = _lane_sec(tmp_path)
    base = [dict(id='a', y=3)]
    nodes, edges = perf_flow.lane(sec, base)
    # monitor-ko-flow WP2: lane() also returns the Step 0b reuse row (group perf-reuse, one row lower) and its edges
    assert [n['id'] for n in nodes if n['group'] == 'perf-reuse'] == ['perfreuse_' + k for k in ('revisit', 'scan', 'level', 'kdi')]
    edges = [e for e in edges if 'perfreuse' not in e['from'] + e['to']]
    nodes = [n for n in nodes if n['group'] == 'perf']
    assert [n['id'] for n in nodes] == ['perf_' + k for k in
                                        ('basis', 'baseline', 'profile', 'optimize', 'verify', 'exit')]
    assert all(n['group'] == 'perf' and n['y'] == 4 for n in nodes) and [n['x'] for n in nodes] == list(range(6))
    by = {n['id']: n for n in nodes}
    note = by['perf_optimize']['note']
    # perf_fixtures.build has two prefill-4k rounds and no decode round (perf_view phases: prefill k=2, decode k=0)
    assert sec['loop']['phases']['decode']['k'] == 0 and note == 'P 2/5 D 0/5' and len(note) <= 18
    sec2 = dict(sec, loop=dict(sec['loop'], phases=dict(sec['loop']['phases'], decode={'k': 1, 'cap': 5})))
    note2 = {n['id']: n for n in perf_flow.lane(sec2, base)[0]}['perf_optimize']['note']
    print(f"LANE optimize note={note2}")  # WP3b U1: the prefill 2/5 decode 1/5 row is the printed one
    assert note2 == 'P 2/5 D 1/5' and len(note2) <= 18  # each phase's own k/cap
    assert by['perf_verify']['note'].startswith('plateau ') and by['perf_verify']['note'].endswith('/3')
    assert by['perf_exit']['note'] == sec['loop']['state']
    assert sum(e['kind'] == 'next' for e in edges) == 5
    ret = [e for e in edges if e['kind'] == 'return']
    assert len(ret) == 1 and ret[0]['from'] == 'perf_verify' and ret[0]['to'] == 'perf_profile'
    assert ret[0]['label'] == 'next round' and all('state' in e and 'count' in e for e in edges)
    assert perf_flow.lane(perf_view.empty(), base) == ([], [])


def test_lane_penalized_notes(tmp_path):
    sec = _lane_sec(tmp_path)
    sec['metrics'] = [dict(id='prefill_4k', bound=900.0, bound_ideal=1500.0)]
    sec['loop'] = dict(sec['loop'], current='prefill_4k')
    by = {n['id']: n for n in perf_flow.lane(sec, [])[0]}
    assert by['perf_basis']['note'] == 'roofline (w/ pen.)' and by['perf_baseline']['note'] == '% of roofline'
    for k in ('basis', 'baseline', 'verify', 'exit'):
        t = by['perf_' + k]['title']
        assert 'roofline (with penalty); raw roofline (no penalty) 1500 tok/s, roofline 900 tok/s.' in t, k
    sec2 = dict(sec, metrics=[])
    by2 = {n['id']: n for n in perf_flow.lane(sec2, [])[0]}
    assert by2['perf_basis']['note'] == 'roofline (w/ pen.)' and 'of the roofline (with penalty)' in by2['perf_exit']['title']
    assert 'ideal bound' not in by2['perf_exit']['title'] and 'raw roofline' not in by2['perf_exit']['title']
    assert all(len(by['perf_' + k]['note']) <= 18 for k in ('basis', 'baseline'))  # the exit note is the loop state


def test_lane_undetermined_exit(tmp_path):
    sec = _lane_sec(tmp_path)
    sec['loop']['state'] = 'undetermined'
    nodes, _ = perf_flow.lane(sec, [])
    # monitor-ko-flow WP2: lane() appends the reuse row after perf_exit, so look the exit node up by id
    assert {n['id']: n for n in nodes}['perf_exit']['note'] == 'undetermined'


def _flow_ctx(tmp_path):
    import collect
    import test_harness_monitor_collect as thc
    return collect, thc._ctx(tmp_path)


def test_lane_idempotent_flow_section(tmp_path, monkeypatch):
    collect, ctx = _flow_ctx(tmp_path / 'c')
    sec = _lane_sec(tmp_path / 'p')
    monkeypatch.setattr(collect, 'perf_section', lambda c: sec)
    collect.flow_section(ctx)
    out = collect.flow_section(ctx)
    assert sum(1 for n in out['nodes'] if n.get('group') == 'perf') == 6
    assert sum(1 for e in out['edges'] if e['kind'] == 'return' and e['label'] == 'next round') == 1


def test_lane_nonperf_flow_unchanged(tmp_path):
    collect, ctx = _flow_ctx(tmp_path)
    out = collect.flow_section(ctx)
    assert not any(n.get('group') == 'perf' for n in out['nodes'])
    assert not any(str(e['from']).startswith('perf_') for e in out['edges'])


def test_lane_guard_perf_section_raises(tmp_path, monkeypatch):
    collect, ctx = _flow_ctx(tmp_path / 'c')
    base = [n['id'] for n in collect.flow_section(_flow_ctx(tmp_path / 'b')[1])['nodes']]

    def boom(c):
        raise ValueError('boom')
    monkeypatch.setattr(collect, 'perf_section', boom)
    out = collect.flow_section(ctx)
    assert [n['id'] for n in out['nodes']] == base
    assert any(w.startswith('perf lane: ValueError') for w in ctx.warnings)


def test_stale_records_keep_display_metrics(tmp_path):
    # every record stale: the loop stays undetermined (epic refuses) but the display keeps the last measurements
    import json
    child = perf_fixtures.build_loop(tmp_path, 'mid-loop')
    perf_fixtures._rewrite_rounds(child, [])
    vs = child / 'validation-status.json'
    st = json.loads(vs.read_text(encoding='utf-8'))
    for e in st['taxonomy']['perf']['sweep']:
        e['state'] = 'stale'
    vs.write_text(json.dumps(st), encoding='utf-8')
    sec = perf_view.build(child.parent / 'ep', child)
    assert sec['loop']['state'] == 'undetermined' and sec['loop']['metrics_source'] is None
    assert [m['id'] for m in sec['metrics']] == list(perf_fixtures._IDS)
    assert all(m['stale'] is True and m['case'] == f"case-{m['id']}" and m['measured'] for m in sec['metrics'])
    assert {s['id']: s['state'] for s in sec['steps']}['baseline'] == 'done'


# --- HM1 (HG-022): the perf section shows only the bound session's perf entry ---
def _handoff_status(child, status):
    import json
    hp = child.parent / 'ep' / 'handoff.json'
    h = json.loads(hp.read_text(encoding='utf-8'))
    h['stages'][0]['status'] = status
    hp.write_text(json.dumps(h), encoding='utf-8')


def _sibling(child, name):
    d = child.parent / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def test_find_perf_entry_scoped_to_bound_session(tmp_path):
    child = perf_fixtures.build(tmp_path)
    ep = child.parent / 'ep'
    _handoff_status(child, 'completed')
    # (a) quality child, (b) S2 perf child with no entry yet: no S1 data
    for name in ('ep-s2-quality', 'ep-s2-perf'):
        d = _sibling(child, name)
        assert perf_view._find_perf_entry(ep, name, epic=False) is None
        sec = perf_view.build(ep, d)
        assert not sec['present'] and sec.get('task') != 'ep-s1-perf'
    # (c) an entry naming the bound task is still found, completed or not
    assert perf_view._find_perf_entry(ep, 'ep-s1-perf', epic=False)['task'] == 'ep-s1-perf'
    # epic bound with only a completed entry: nothing
    assert perf_view._find_perf_entry(ep, 'ep', epic=True) is None
    # (d) epic bound: the fallback takes the last producer-live (`pending`) entry only (epic.py STATUSES)
    import json
    hp = ep / 'handoff.json'
    h = json.loads(hp.read_text(encoding='utf-8'))
    s1 = h['stages'][0]
    s2 = {'stage': 'S2', 'session': 'perf', 'task': 'ep-s2-perf', 'status': 'pending', 'perf': {}}

    def _set(stages):
        hp.write_text(json.dumps(dict(h, stages=stages)), encoding='utf-8')

    _set([dict(s1, status='completed'), s2])
    assert perf_view._find_perf_entry(ep, 'ep', epic=True)['task'] == 'ep-s2-perf'
    for st in ('completed', 'done', 'skipped', 'superseded'):
        _set([dict(s1, status='completed'), dict(s2, status=st)])
        assert perf_view._find_perf_entry(ep, 'ep', epic=True) is None
    # non-vacuity: the fake value is not live; S1 pending alone is found
    _set([dict(s1, status='completed'), dict(s2, status='in_progress')])
    assert perf_view._find_perf_entry(ep, 'ep', epic=True) is None
    _set([dict(s1, status='pending')])
    assert perf_view._find_perf_entry(ep, 'ep', epic=True)['task'] == 'ep-s1-perf'
    assert perf_view.build(ep, ep)['task'] == 'ep-s1-perf'


def test_perf_section_live_from_stage_enter_both_bindings(tmp_path):
    """I2 (FIX5): a producer-built perf entry has no `perf` key until the first perf-followup; it is live anyway."""
    import json
    import epic
    import epic_view
    root = tmp_path / 'tasks'
    ep = root / 'ep'
    ep.mkdir(parents=True)
    names = ['ep-s1-quality', 'ep-s1-perf', 'ep-s2-quality', 'ep-s2-perf', 'ep-s3-quality', 'ep-s3-perf']
    (ep / 'task.json').write_text(json.dumps({'children': names, 'meta': {}}), encoding='utf-8')
    child = root / 'ep-s2-perf'
    child.mkdir()
    (child / 'task.json').write_text(json.dumps({'parent': 'ep', 'meta': {'session': 'perf'}}), encoding='utf-8')
    ents = {}
    for k in (1, 2, 3):
        for ses, tag in (('quality', 'q'), ('perf', 'p')):
            ents[f'S{k}{tag}'] = epic._handoff_entry(f'S{k}', ses, f'ep-s{k}-{ses}')
    ents['S1q']['status'] = 'completed'
    ents['S1p']['status'] = 'completed'
    ents['S1p']['perf'] = {'metrics': [], 'followup': {'rounds': []}}

    def _put(stages):
        (ep / 'handoff.json').write_text(
            json.dumps({'schema': epic.HANDOFF_SCHEMA, 'stages': stages}), encoding='utf-8')

    order = ['S1q', 'S1p', 'S2q', 'S2p', 'S3q', 'S3p']

    def _all():
        _put([ents[k] for k in order])

    # 1. wiring
    _all()
    assert epic_view.find_epic(child) == ep and epic_view.find_epic(ep) == ep
    # 2. S2 quality live: no live perf session
    assert perf_view._find_perf_entry(ep, 'ep', epic=True) is None
    assert perf_view.build(ep, ep)['present'] is False
    # 3. S2 perf live
    ents['S2q']['status'] = 'completed'
    _all()
    assert perf_view._find_perf_entry(ep, 'ep-s2-perf', epic=False)['task'] == 'ep-s2-perf'
    sec = perf_view.build(ep, child)
    assert sec['present'] is True and sec['task'] == 'ep-s2-perf' and sec['source'] == 'handoff.json'
    assert perf_view._find_perf_entry(ep, 'ep', epic=True)['task'] == 'ep-s2-perf'
    sec = perf_view.build(ep, ep)
    assert sec['present'] is True and sec['task'] == 'ep-s2-perf'
    # 4. a skip entry (pending, no task) before S2q is passed over
    skip = epic._handoff_entry('S2', 'perf', None, {'reason': 'x', 'flags': {}})
    _put([ents[k] for k in order[:2]] + [skip] + [ents[k] for k in order[2:]])
    assert perf_view._find_perf_entry(ep, 'ep', epic=True)['task'] == 'ep-s2-perf'
    # 5. non-vacuity
    ents['S2p']['status'] = 'completed'
    _all()
    assert perf_view._find_perf_entry(ep, 'ep', epic=True) is None
    ents['S2p']['status'] = 'pending'
    ents['S2p']['perf'] = []
    _all()
    assert perf_view._find_perf_entry(ep, 'ep-s2-perf', epic=False) is None
    assert perf_view._find_perf_entry(ep, 'ep', epic=True) is None
    del ents['S2p']['perf']
    _all()
    assert 'perf' not in ents['S2p']
    assert perf_view._find_perf_entry(ep, 'ep-s2-perf', epic=False)['task'] == 'ep-s2-perf'


# --- t33: a stage reorder leaves the child's perf entry task-less and `skipped`; perf-followup still writes there ---
_REUSE_MD = """# Perf reuse ledger

| op | level | kernel / commit | measured % own roofline | target % | e2e ms left | round | reason | next level | contract |
|---|---|---|---|---|---|---|---|---|---|
| lm_head (decode_4k) | G0 (routing) | k1; base aaa | 93 | 99 | 83.5 | 1 | d-r1 | G1 | - |
| restore replay (decode_8k) | G1 | k2; base bbb | 32 | 90 | 116 | 3 | d-r3 | glue | - |
"""


def _reorder_epic(tmp_path, s3_task=None, session='perf'):
    import json
    root = tmp_path / 'tasks'
    ep, child = root / 'ep', root / 'ep-s3-perf'
    ep.mkdir(parents=True)
    child.mkdir()
    (ep / 'task.json').write_text(json.dumps({'children': ['ep-s3-quality', 'ep-s3-perf', 'ep-s4-quality'],
                                              'meta': {}}), encoding='utf-8')
    (child / 'task.json').write_text(json.dumps({'parent': 'ep', 'meta': {'stage_id': 'S3', 'session': session}}),
                                     encoding='utf-8')
    (child / 'perf-reuse-ledger.md').write_text(_REUSE_MD, encoding='utf-8')
    before = [{'id': 'decode_4k', 'measured': 16.5, 'pct': 29.6}, {'id': 'decode_8k', 'measured': 21.3, 'pct': 38.5}]
    after = [{'id': 'decode_4k', 'measured': 24.0, 'pct': 42.9}, {'id': 'decode_8k', 'measured': 23.1, 'pct': 41.7}]
    rounds = [
        {'metric': 'decode_4k', 'profiled': True, 'table': None, 'optimize': 'run', 'decision': 'd-r1', 'met': False,
         'at': '2026-12-19T18:14:19Z', 'run': {'state': 'integrated', 'before': before, 'after': after, 'commit': 'a1'}},
        {'metric': 'prefill_4k', 'profiled': False, 'table': None, 'optimize': 'next', 'decision': 'd-r2', 'met': False,
         'at': '2026-12-19T19:30:37Z'},
        {'metric': 'decode_8k', 'profiled': True, 'table': None, 'optimize': 'run', 'decision': 'd-r3', 'met': False,
         'at': '2026-12-19T19:49:07Z', 'run': {'state': 'integrated', 'before': after, 'after': None, 'commit': 'b2'}},
    ]
    stages = [
        {'stage': 'S3', 'session': 'quality', 'task': 'ep-s3-quality', 'status': 'completed'},
        {'stage': 'S3', 'session': 'perf', 'task': s3_task, 'status': 'skipped',
         'skip': {'reason': 'user-deferred: run S4 quality first', 'flags': {}}, 'perf': {'followup': {'rounds': rounds}}},
        {'stage': 'S4', 'session': 'quality', 'task': 'ep-s4-quality', 'status': 'pending'},
    ]
    (ep / 'handoff.json').write_text(json.dumps({'schema': perf_fixtures.V2, 'stages': stages}), encoding='utf-8')
    return ep, child


def test_skipped_taskless_perf_entry_bound_by_stage(tmp_path):
    ep, child = _reorder_epic(tmp_path)
    # the old lookup (task name, then first non-skip pending) finds nothing: the reported blank Flow
    assert perf_view._find_perf_entry(ep, child.name, epic=False) is None
    ent = perf_view._find_perf_entry(ep, child.name, epic=False, stage='S3')
    assert ent is not None and ent['stage'] == 'S3' and ent['session'] == 'perf'
    sec = perf_view.build(ep, child)
    assert sec['source'] == 'handoff.json' and sec['task'] == 'ep-s3-perf'
    assert [r['metric'] for r in sec['rounds']] == ['decode_4k', 'prefill_4k', 'decode_8k']
    assert sec['loop']['rounds'] == 3
    st = {s['id']: s['state'] for s in sec['steps']}
    assert st['profile'] == 'done' and st['optimize'] == 'done' and st['verify'] == 'active'  # Re-measure is live
    pg = sec['progress']['rounds']
    assert [r['n'] for r in pg] == [1, 2, 3]
    assert pg[0]['cells']['verify'] == 'done' and pg[0]['gain_pp'] is not None and pg[0]['gain_pp'] > 0
    assert pg[1]['cells'] == {'profile': 'skipped', 'optimize': 'skipped', 'verify': 'skipped', 'exit': 'no'}
    # reuse ledger rounds: r1 and r3 carry their level, the skipped round 2 is listed with no ledger row
    rows = {r['n']: r for r in sec['rounds']}
    assert rows[1]['reuse']['level'] == 'G0' and rows[3]['reuse']['level'] == 'G1'
    assert 'reuse' not in rows[2] and rows[2]['reuse_reason'] == 'no ledger row'
    assert [o['round_n'] for o in sec['reuse']['ops']] == [1, 3]
    assert {r['n']: r['verdict'] for r in sec['ledger']}[2] == 'skipped'


def test_stage_binding_non_vacuity(tmp_path):
    # an S3 perf entry naming another task is not taken by stage
    ep, child = _reorder_epic(tmp_path / 'a', s3_task='ep-s3-perf-other')
    assert perf_view._find_perf_entry(ep, child.name, epic=False, stage='S3') is None
    assert perf_view.build(ep, child)['rounds'] == []
    # a quality child of the same stage does not bind to the perf entry
    ep, child = _reorder_epic(tmp_path / 'b', session='quality')
    assert perf_view._child_stage(child) is None
    assert perf_view.build(ep, child)['rounds'] == []
    # the entry naming the bound task still wins (C1), with or without a stage
    ep, child = _reorder_epic(tmp_path / 'c', s3_task='ep-s3-perf')
    assert perf_view._find_perf_entry(ep, child.name, epic=False)['task'] == 'ep-s3-perf'
    assert len(perf_view.build(ep, child)['rounds']) == 3
