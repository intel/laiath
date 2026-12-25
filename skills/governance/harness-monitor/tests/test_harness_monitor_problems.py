# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""L08/L09: harness-monitor problems list, debug graph, snapshot wiring."""
import importlib.util
import json
import sys
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NOW = 1_800_000_000.0
HM = ROOT / 'scripts'
sys.path.insert(0, str(HM))
import collect  # noqa: E402
import flow_state  # noqa: E402
import problems  # noqa: E402

spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)


def _args(root):
    return Namespace(home=root / 'home', laiath=root / 'laiath', artifacts=root / 'artifacts', dump=None, work=None,
                     path_map=f'/work/laiath={root / "laiath"},/work/home={root / "home"}', now=NOW, issue=123,
                     build=9, run_url='http://j/9', env='ptl-linux', model='m', timeout_h='2', cost_limit='50')


def _ctx(tmp_path, scenario='debugging'):
    mf.build(tmp_path, scenario, NOW)
    return collect.load_ctx(_args(tmp_path))


BULLET = ('## Debug Report: x\n### Reproduction\n- Config: a\n- Observed: crash on C02\n- Reproduced: yes\n'
          '### Fix Applied\n- Root cause: bad index\n  continued\n\n- `a.rs:3` — fix it\n- second change\n'
          '### Verification (CLAUDE.md §5)\n- Verdict: fixed\n')


def test_problems_parse_fixed_and_fixing(tmp_path):
    ctx = _ctx(tmp_path)
    allp = problems.compute(ctx)['problems']
    assert [p['kind'] for p in allp if p.get('kind')] == ['scope-legacy']  # fixture task predates the scope stage
    ps = [p for p in allp if not p.get('kind')]  # debug problems; scope rows: test_harness_monitor_scope.py
    assert [p['state'] for p in ps] == ['fixed', 'fixing']
    f = ps[0]
    assert f['cases'] == ['C02'] and f['root_cause'] == 'off-by-one in loop'
    assert f['solution'] == 'fixed index' and f['verdict'] == 'fixed' and f['impact'] and f['started_at']
    assert ps[1]['cases'] == ['C04']
    # debug.md bullet format
    a = ctx.run.agents['adbg1']
    a.seq.append((1, 'SubagentHandback', {'message': BULLET}, 'x'))
    p = problems._problem(ctx, 'adbg1', a, set())
    assert p['root_cause'] == 'bad index' and p['verdict'] == 'fixed'
    assert p['solution'] == '`a.rs:3` — fix it; second change'
    assert 'crash on C02' in p['impact']


def test_problems_missing_sections(tmp_path):
    ctx = _ctx(tmp_path)
    a = ctx.run.agents['adbg1']
    a.seq.append((1, 'SubagentHandback', {'message': 'nothing useful'}, 'x'))
    p = problems._problem(ctx, 'adbg1', a, set())
    assert p['root_cause'] == '' and p['solution'] == '' and p['verdict'] == '' and p['state'] == 'open'


def test_debug_graph_tree_and_live(tmp_path):
    ctx = _ctx(tmp_path)
    gp = ctx.task_dir / 'debug-graph.json'
    gp.write_text(json.dumps(dict(bug='b' * 100, experiments=[
        dict(id='e1', layer='kernel', technique='hash', hypothesis='h', command='c', status='done', conclusion='k'),
        dict(id='e2', layer='kernel', status='running'),
        dict(id='e3', hypothesis='hyp only', status='pending')])), encoding='utf-8')
    g = problems.compute(ctx)['debug_graph']
    assert g['present'] and g['live']
    assert g['nodes'][0]['parent'] is None and len(g['nodes'][0]['label']) <= 80
    hyps = [n for n in g['nodes'] if n['parent'] == 'bug']
    assert len(hyps) == 3 and all(n['kind'] == 'hypothesis' for n in hyps)
    leaf = [n for n in g['nodes'] if n['id'] == 'exp:e1'][0]
    assert leaf['label'] == 'e1 hash' and 'h' in leaf['tooltip'] and leaf['status'] == 'done'
    done = problems.compute(_ctx(tmp_path / 'f', 'finished'))['debug_graph']
    assert done['present'] and not done['live']


def test_debug_graph_absent_or_malformed(tmp_path):
    ctx = _ctx(tmp_path)
    gp = ctx.task_dir / 'debug-graph.json'
    gp.write_text('{not json', encoding='utf-8')
    g = problems.compute(ctx)['debug_graph']
    assert not g['present'] and ctx.warnings
    gp.unlink()
    g = problems.compute(ctx)['debug_graph']
    assert g == dict(present=False, live=False, path=None, bug=None, nodes=[], graphs=[], selected=None)


def _two_graphs(ctx, first, second, owners):
    """owners = {graph file name: debug agent id}: that debug's transcript gets a successful Write of the graph path
    (K8 `write` evidence); evidence rows of an earlier call are dropped first."""
    for a in ctx.run.agents.values():
        for tid in [t for t in a.tu if t.startswith('ev_')]:
            a.tu.pop(tid)
            a.results.pop(tid, None)
        a.seq[:] = [r for r in a.seq if not str(r[3]).startswith('ev_')]
    for k, (name, aid) in enumerate(owners.items()):
        tid = f'ev_{k}'
        inp = dict(file_path=str(ctx.task_dir / name).replace('\\', '/'))
        a = ctx.run.agents[aid]
        pos = len(a.seq)  # keep a trailing handback last (problems._resumed reads seq[-1])
        while pos and a.seq[pos - 1][1] == 'SubagentHandback':
            pos -= 1
        a.seq.insert(pos, (NOW - 30 + k, 'Write', inp, tid))
        a.tu[tid] = ('Write', inp)
        a.results[tid] = (False, 'ok')
    for name, pids, bug in (('debug-graph.json', first, 'x'), ('debug-graph-2.json', second, 'y')):
        d = dict(bug=bug, experiments=[dict(id='e', status='done')])
        if pids is not None:
            d['problem_ids'] = pids
        (ctx.task_dir / name).write_text(json.dumps(d), encoding='utf-8')
    for n, t in (('debug-graph.json', NOW - 20), ('debug-graph-2.json', NOW - 10)):
        import os
        os.utime(ctx.task_dir / n, (t, t))


def test_graph_problem_ids_explicit(tmp_path):
    ctx = _ctx(tmp_path)  # problems: [C02 fixed, C04 fixing]
    _two_graphs(ctx, ['C04'], ['C02'], {'debug-graph.json': 'adbg2', 'debug-graph-2.json': 'adbg1'})  # explicit beats the order/heuristic
    r = problems.compute(ctx)
    gs = r['debug_graph']['graphs']
    assert [g['problem_ids'] for g in gs] == [['C04'], ['C02']]
    assert r['problems'][0]['graph'] == 1 and r['problems'][1]['graph'] == 0


def test_graph_problem_ids_newest_wins_and_mixed(tmp_path):
    ctx = _ctx(tmp_path)
    _two_graphs(ctx, ['C04'], ['C04'], {'debug-graph.json': 'adbg2', 'debug-graph-2.json': 'adbg2'})  # newest graph naming the problem is kept
    r = problems.compute(ctx)
    assert r['problems'][1]['graph'] == 1 and r['problems'][0]['graph'] is None
    _two_graphs(ctx, ['C02'], None, {'debug-graph.json': 'adbg1', 'debug-graph-2.json': 'adbg2'})  # explicit + heuristic (no problem_ids)
    r = problems.compute(ctx)
    assert r['problems'][0]['graph'] == 0 and r['problems'][1]['graph'] == 1


def test_graph_problem_ids_empty_or_malformed(tmp_path):
    ctx = _ctx(tmp_path)
    for bad in ([], 'C02', {'a': 1}, 7, [None, ['C02']]):
        _two_graphs(ctx, bad, None, {})
        r = problems.compute(ctx)
        assert r['debug_graph']['present'] and not ctx.warnings
        assert all(g['problem_ids'] == [] for g in r['debug_graph']['graphs'])
    _two_graphs(ctx, ['ZZ99'], ['ZZ98'], {})  # naming no known problem -> heuristic, no crash
    assert problems.compute(ctx)['debug_graph']['present']


def test_snapshot_complete_after_wiring(tmp_path):
    ctx = _ctx(tmp_path)
    snap = collect.build_snapshot(ctx)
    for k in ('header', 'flow', 'subtasks', 'validation', 'problems', 'debug_graph'):
        assert k in snap
    flow = json.loads((HM / 'flow.json').read_text(encoding='utf-8'))
    counters = flow_state.compute(ctx, flow)['counters']
    for k, v in counters.items():
        assert snap['header'][k] == v
    assert snap['header']['problems_fixed'] == 1 and snap['header']['problems_open'] == 1
    assert snap['flow']['nodes']


def test_case_ids_prefer_report_lines(tmp_path):
    ctx = _ctx(tmp_path)
    a = ctx.run.agents['adbg1']
    rep = '## Debug Report: x\n### Reproduction\n- Observed: C02 failed\n### Other\nsee C09\n'
    a.seq.append((1, 'SubagentHandback', {'message': rep}, 'x'))
    assert problems._problem(ctx, 'adbg1', a, set())['cases'] == ['C02']
    rep = 'TESTSET-WRONG C07 plan.md:1. criterion is wrong\nNEXT: plan C07 - TESTSET-WRONG plan.md:1\n'
    assert problems._case_ids(rep, 'first C01 line\nC05 later') == ['C07']
    assert problems._case_ids('nothing', 'first C01 line\nC05 later') == ['C01']
    assert problems._case_ids('nothing', 'no ids here\nC05') == []


def test_testset_wrong_root_and_next_solution(tmp_path):
    ctx = _ctx(tmp_path)
    a = ctx.run.agents['adbg1']
    rep = ('## Debug Report: x\nTESTSET-WRONG C07 `plan.md:146-147`. The check measures verbosity, not stop tokens.\n'
           '### Fix Applied\n- none\nNEXT: plan C07 - fix criterion\n')
    a.seq.append((1, 'SubagentHandback', {'message': rep}, 'x'))
    p = problems._problem(ctx, 'adbg1', a, set())
    assert p['root_cause'] == 'The check measures verbosity, not stop tokens.'
    assert p['solution'].startswith('plan C07')
    assert problems._tsw_root('TESTSET-WRONG V19 /w/x.yaml:553**\n- The pattern is too strict for the case.\n').startswith('The pattern')


def test_state_env_and_committed_pass_and_impact_prefix(tmp_path):
    ctx = _ctx(tmp_path)
    a = ctx.run.agents['adbg1']
    a.seq.append((1, 'SubagentHandback', {'message': '## Debug Report: probe\nENV-MISSING cargo-fetch\n'}, 'x'))
    assert problems._problem(ctx, 'adbg1', a, set())['state'] == 'env'
    a.seq.append((2, 'SubagentHandback', {'message': '## Debug Report: x\n### Reproduction\n- Observed: C02, many failed\n'}, 'x'))
    rows = [dict(id='C02', status='pass', last_run_at=(a.t0 or 0) + 5)]
    orig = problems.collect.validation_rows
    try:
        problems.collect.validation_rows = lambda c: dict(committed=dict(rows=rows))
        p = problems._problem(ctx, 'adbg1', a, set())
        assert p['state'] == 'fixed' and p['impact'] == 'C02, many failed'
        rows[0]['last_run_at'] = (a.t0 or 0) - 5
        assert problems._problem(ctx, 'adbg1', a, set())['state'] == 'open'
    finally:
        problems.collect.validation_rows = orig


def test_state_tool_obtained(tmp_path):
    ctx = _ctx(tmp_path)
    a = ctx.run.agents['adbg1']
    rep = '## Debug Report: x\n### Reproduction\n- Observed: C02 helper missing\nTOOL-OBTAINED perf: skills/x/SKILL.md\n'
    a.seq.append((1, 'SubagentHandback', {'message': rep}, 'x'))
    p = problems._problem(ctx, 'adbg1', a, set())
    assert p['state'] == 'tool' and p['solution'] == 'TOOL-OBTAINED perf: skills/x/SKILL.md'
    a.seq.append((2, 'SubagentHandback', {'message': 'TOOL-OBTAINED perf: s.md\nENV-MISSING sudo: refused\n'}, 'x'))
    assert problems._problem(ctx, 'adbg1', a, set())['state'] == 'env'
    a.seq.append((3, 'SubagentHandback', {'message': rep}, 'x'))
    rows = [dict(id='C02', status='pass', last_run_at=(a.t0 or 0) + 5)]
    orig = problems.collect.validation_rows
    try:
        problems.collect.validation_rows = lambda c: dict(committed=dict(rows=rows))
        assert problems._problem(ctx, 'adbg1', a, set())['state'] == 'fixed'
    finally:
        problems.collect.validation_rows = orig


def test_env_tool_token_needs_a_report_line_with_a_real_item(tmp_path):
    ctx = _ctx(tmp_path)
    a = ctx.run.agents['adbg1']

    def state(msg):
        a.seq.append((len(a.seq) + 1, 'SubagentHandback', {'message': '## Debug Report: x\n' + msg}, 'x'))
        return problems._problem(ctx, 'adbg1', a, set())

    # real report lines, incl. list / markdown prefixes and the external stderr line pasted verbatim
    assert state('- `ENV-MISSING cargo-fetch`: not on the box\n')['state'] == 'env'
    assert state('> **ENV-MISSING sudo**: refused\n')['state'] == 'env'
    assert state('ENV-MISSING host-helper perf-run: not installed\n')['state'] == 'env'
    p = state('* `TOOL-OBTAINED perf: skills/x/SKILL.md`\n')
    assert p['state'] == 'tool' and p['solution'] == 'TOOL-OBTAINED perf: skills/x/SKILL.md'
    # prose mentions and placeholder items are not findings
    assert state('- debug.md: report `ENV-MISSING <probe item>: <evidence>` only for a box gap\n')['state'] == 'open'
    assert state('- adds a line `TOOL-OBTAINED <tool>: <skill path>` to the report\n')['state'] == 'open'
    assert state('`ENV-MISSING <probe item>: <evidence>`\nTOOL-OBTAINED  <tool>: <path>\n')['state'] == 'open'


def test_verdict_vocabulary_skips_changelog_bullet(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    a = ctx.run.agents['adbg1']
    a.seq[:] = [x for x in a.seq if x[1] != 'SubagentHandback']
    msgs = ['Verdict: fixed.', '- Verdict: it is now found after a sentence end ("x")']
    monkeypatch.setattr(problems, '_messages', lambda path: msgs)
    p = problems._problem(ctx, 'adbg1', a, set())
    assert p['verdict'] == 'fixed' and p['state'] == 'fixed'
    msgs.append('Verdict: FAIL')
    assert problems._problem(ctx, 'adbg1', a, set())['verdict'] == 'FAIL'


def test_verdict_quoted_inside_verdict_value_not_read(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    a = ctx.run.agents['adbg1']
    a.seq[:] = [x for x in a.seq if x[1] != 'SubagentHandback']
    quoted = '- Verdict: it is now found after a sentence end ("... committed. Verdict: fixed.") and cut'
    msgs = [quoted]
    monkeypatch.setattr(problems, '_messages', lambda path: msgs)
    p = problems._problem(ctx, 'adbg1', a, set())
    assert p['verdict'] == '' and p['state'] == 'open'
    msgs.insert(0, 'Verdict: fixed. Trade-offs: none')
    p = problems._problem(ctx, 'adbg1', a, set())
    assert p['verdict'] == 'fixed' and p['state'] == 'fixed'
    msgs[:] = ['Verdict: **not fixed**']
    assert problems._problem(ctx, 'adbg1', a, set())['verdict'] == 'not fixed'
    msgs[:] = ['Verdict: stability unconfirmed (run 2 pending)']
    assert problems._problem(ctx, 'adbg1', a, set())['verdict'] == 'stability unconfirmed'


def _empty_case_problem(ctx, monkeypatch, report='## Debug Report: x\nVerdict: not fixed\n'):
    ctx.run.agents.pop('adbg2', None)  # one problem owns the single graph
    a = ctx.run.agents['adbg1']
    a.seq[:] = [x for x in a.seq if x[1] != 'SubagentHandback']
    monkeypatch.setattr(problems, '_messages', lambda path: [report])
    monkeypatch.setattr(problems, '_task_line', lambda prompt: '')
    return a


def _commit_rows(monkeypatch, rows):
    monkeypatch.setattr(problems.collect, 'validation_rows', lambda c: dict(committed=dict(rows=rows)))


def _graph(ctx, bug):
    d = dict(bug=bug, experiments=[dict(id='e', status='pending', command='run C02')],
             hypotheses=[dict(id='h', status='open')])
    (ctx.task_dir / 'debug-graph.json').write_text(json.dumps(d), encoding='utf-8')
    # K8 `write` evidence: the one remaining debug (adbg1, `_empty_case_problem`) wrote the graph
    inp = dict(file_path=str(ctx.task_dir / 'debug-graph.json').replace('\\', '/'))
    a = ctx.run.agents['adbg1']
    a.seq.append((NOW - 30, 'Write', inp, 'ev_graph'))
    a.tu['ev_graph'] = ('Write', inp)
    a.results['ev_graph'] = (False, 'ok')


def test_empty_cases_problem_closes_on_graph_ids_committed_pass(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    a = _empty_case_problem(ctx, monkeypatch)
    _graph(ctx, 'C02 fails')
    rows = [dict(id='C02', status='pass', last_run_at=(a.t0 or 0) + 5)]
    _commit_rows(monkeypatch, rows)
    p = problems.compute(ctx)['problems'][0]
    assert p['cases'] == ['C02'] and p['state'] == 'fixed' and p['closed_by'] == 'C02 PASS at HEAD'
    assert 'not fixed' in p['verdict']
    rows[0]['status'] = 'fail'
    p = problems.compute(ctx)['problems'][0]
    assert p['state'] == 'open' and p['cases'] == ['C02']


def test_probe_problem_closes_on_ok_probe_after_t0(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    a = _empty_case_problem(ctx, monkeypatch, '## Debug Report: probe\nVerdict: not fixed\n')
    _commit_rows(monkeypatch, [])
    pj = ctx.task_dir / 'probe.json'

    def ts(off):
        import datetime
        return datetime.datetime.fromtimestamp((a.t0 or 0) + off, datetime.timezone.utc).isoformat()
    pj.write_text(json.dumps(dict(ts=ts(5), checks=[dict(check='x', ok=True)])), encoding='utf-8')
    p = problems.compute(ctx)['problems'][0]
    assert p['state'] == 'fixed' and p['closed_by'] == 'probe OK'
    pj.write_text(json.dumps(dict(ts=ts(5), checks=[dict(check='x', ok=True), dict(check='y', ok=False)])), encoding='utf-8')
    assert problems.compute(ctx)['problems'][0]['state'] == 'open'
    pj.write_text(json.dumps(dict(ts=ts(-5), checks=[dict(check='x', ok=True)])), encoding='utf-8')
    assert problems.compute(ctx)['problems'][0]['state'] == 'open'


def test_problem_suffixed_case_id_closes(tmp_path, monkeypatch):
    ctx = _ctx(tmp_path)
    (ctx.task_dir / 'validation-testset.yaml').write_text(
        'cases:\n  - id: V11b\n    title: t\n  - id: C22a\n    title: t\n', encoding='utf-8')
    collect._testset.cache_clear() if hasattr(collect._testset, 'cache_clear') else None
    a = _empty_case_problem(ctx, monkeypatch)
    _graph(ctx, 'V11b and C22a fail')
    t = (a.t0 or 0) + 5
    _commit_rows(monkeypatch, [dict(id='V11b', status='pass', last_run_at=t), dict(id='C22a', status='pass', last_run_at=t)])
    monkeypatch.setattr(problems.collect, '_testset', lambda td: {'V11b': {}, 'C22a': {}})
    p = problems.compute(ctx)['problems'][0]
    assert p['state'] == 'fixed' and p['closed_by'] == 'C22a, V11b PASS at HEAD'
    assert problems._ID.findall('V11b C22a V12') == ['V11b', 'C22a', 'V12']
