# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""L06/L07: harness-monitor flow model (flow.json, flow_verify, flow_state)."""
import importlib.util
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
NOW = 1_800_000_000.0
LAIATH = HERE.parents[3]
FLOW = HM / 'flow.json'

sys.path.insert(0, str(HM))
import collect  # noqa: E402
import flow_state  # noqa: E402
import flow_verify  # noqa: E402

spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)


def _flow():
    return json.loads(FLOW.read_text(encoding='utf-8'))


def _ctx(root, scenario):
    mf.build(root, scenario, NOW)  # 'finished' carries MAIN's `task.py finish` Bash call
    a = Namespace(home=root / 'home', laiath=root / 'laiath', artifacts=root / 'artifacts', dump=None, work=None,
                  path_map=f'/work/laiath={root / "laiath"},/work/home={root / "home"}', now=NOW, issue=1, build=1,
                  run_url='', env='e', model='m', timeout_h='2', cost_limit='50')
    return collect.load_ctx(a)


def _states(res):
    return {n['id']: n['state'] for n in res['flow']['nodes']}


def test_flow_json_schema():
    f = _flow()
    assert f['schema'] == 'harness-monitor-flow/v1'
    ids = [n['id'] for n in f['nodes']]
    assert len(ids) == len(set(ids)) and 'gguf' in ids and 'finish' in ids
    for n in f['nodes']:
        assert n['group'] in ('main', 'debug', 'external')  # 'fixloop' group merged into 'debug' (WP2a C-LAYOUT)
        assert isinstance(n['x'], (int, float)) and isinstance(n['y'], (int, float))
        if n['group'] == 'external':  # outside every stage: no detectors, anchors optional (plan D37)
            assert n['external'] in ('user', 'main') and n['detect'] == []
            continue
        assert n['anchors'] and all(a['file'] and a['quote'] for a in n['anchors'])
        assert n['detect'] and all('order' in d for d in n['detect'])
    for e in f['edges']:
        assert e['from'] in ids and e['to'] in ids and e['kind'] in ('next', 'fail', 'return', 'talk')
        assert e.get('anchors') or e['kind'] == 'talk'
    assert set(f['counters']) == {'plan_review_fail', 'code_review_fail', 'result_review_fail'}
    assert set(f['sources']) >= set(flow_verify.SOURCES)


@pytest.mark.skipif(not LAIATH.exists(), reason='LAIATH checkout absent')
def test_verify_ok_against_laiath():
    assert flow_verify.verify(_flow(), LAIATH) == []
    assert flow_verify.main(['--laiath', str(LAIATH)]) == 0


def test_verify_detects_missing_anchor_and_hash_change(tmp_path, capsys):
    root = tmp_path / 'l'
    for rel in flow_verify.SOURCES:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(f'# {rel}\n', encoding='utf-8')
    flow = _flow()
    for a in flow_verify.iter_anchors(flow):  # make every quote present in its file
        (root / a['file']).parent.mkdir(parents=True, exist_ok=True)
        with open(root / a['file'], 'a', encoding='utf-8') as f:
            f.write(a['quote'] + '\n')
    flow_verify.write_hashes(flow, root)
    fp = tmp_path / 'flow.json'
    fp.write_text(json.dumps(flow), encoding='utf-8')
    assert flow_verify.main(['--laiath', str(root), '--flow', str(fp)]) == 0
    # edit elsewhere -> CHANGED only
    with open(root / 'AGENTS.md', 'a', encoding='utf-8') as f:
        f.write('unrelated edit\n')
    capsys.readouterr()
    assert flow_verify.main(['--laiath', str(root), '--flow', str(fp)]) == 3
    out = capsys.readouterr().out
    assert 'CHANGED AGENTS.md' in out and 'MISSING-ANCHOR' not in out
    # edit a quote -> MISSING-ANCHOR
    q = flow['nodes'][0]['anchors'][0]
    p = root / q['file']
    p.write_text(p.read_text(encoding='utf-8').replace(q['quote'], 'edited'), encoding='utf-8')
    assert flow_verify.main(['--laiath', str(root), '--flow', str(fp)]) == 3
    assert 'MISSING-ANCHOR' in capsys.readouterr().out


def test_state_debugging_fixture(tmp_path):
    ctx = _ctx(tmp_path, 'debugging')
    mf.seed_committed_pass(ctx.task_dir)
    res = flow_state.compute(ctx, _flow())
    st = _states(res)
    assert st['dbg_debug'] == 'running'
    assert res['flow']['active_groups'] == ['debug']
    assert st['code_review'] == 'done' and st['smoke'] == 'done' and st['implement'] == 'partial'
    assert st['fix_implement'] == 'done' and st['plan_review'] == 'done'
    assert st['result_review'] == 'idle'
    assert res['counters']['code_review_fail'] == 1
    assert res['counters']['plan_review_fail'] == 0  # clean fixture: no BLOCK/HIGH demand, no contract-wrong


def test_state_finished_fixture(tmp_path):
    res = flow_state.compute(_ctx(tmp_path, 'finished'), _flow())
    st = _states(res)
    assert st['finish'] == 'done' and st['result_review'] == 'done'
    assert res['flow']['active_groups'] == []
    assert res['counters']['result_review_fail'] == 0


def test_optional_gguf_skipped(tmp_path):
    st = _states(flow_state.compute(_ctx(tmp_path, 'finished'), _flow()))
    assert st['gguf'] == 'skipped'


def _gguf_det():
    return [n for n in _flow()['nodes'] if n['id'] == 'gguf'][0]['detect'][0]


def test_gguf_before_scope_order():
    f = _flow()
    ids = [n['id'] for n in f['nodes']]
    assert ids.index('gguf') < ids.index('scope') < ids.index('plan')
    xs = {n['id']: n['x'] for n in f['nodes']}
    assert xs['gguf'] < xs['scope'] < xs['plan']
    pairs = {(e['from'], e['to']) for e in f['edges']}
    assert ('gguf', 'scope') in pairs and ('scope', 'plan') in pairs
    assert ('scope', 'gguf') not in pairs and ('gguf', 'plan') not in pairs


def test_precheck_node_before_gguf():
    """The main-agent precheck steps (S0 type, S0b host readiness, S1 platform, model intake) light `precheck`, ahead of GGUF."""
    f = _flow()
    ids = [n['id'] for n in f['nodes']]
    xs = {n['id']: n['x'] for n in f['nodes']}
    assert ids[0] == 'precheck' and xs['precheck'] < xs['gguf']
    assert ('precheck', 'gguf') in {(e['from'], e['to']) for e in f['edges']}
    node = f['nodes'][0]
    assert node['group'] == 'main' and node['optional'] is True
    det = node['detect'][0]

    def hit(cmd):
        return flow_state._match(det, 'MAIN', '', [(0, cmd, False, False, None, True)], 0, {})
    for cmd in ('python .laiath/scripts/task.py set-type $T model-enable', 'python .laiath/scripts/host_ready.py check --task $T',
                'python .laiath/scripts/platform_measure.py declare --task $T --id b70-linux',
                'python .laiath/scripts/platform_profile.py measure --id b70-linux --kind dGFX',
                'python .laiath/scripts/model_intake.py /m/x.gguf --task-dir $T'):
        assert hit(cmd) == 0, cmd
    for cmd in ('python .laiath/scripts/task.py create demo', 'python .laiath/scripts/platform_profile.py confirm --id b70-linux'):
        assert hit(cmd) is None, cmd  # task creation precedes the task; `confirm` is the user's step
    assert flow_state._match(det, 'plan', '', [(0, 'python .laiath/scripts/task.py set-type T debug', False, False, None, True)], 0, {}) is None


def test_precheck_lit_by_main_call(tmp_path):
    """A MAIN `task.py set-type` call before the first stage lights `precheck` (done); GGUF stays skipped."""
    mf.build(tmp_path, 'finished', NOW)
    mainf = next((tmp_path / 'home' / '.claude' / 'projects').glob('*/*.jsonl'))
    mtime = mainf.stat().st_mtime  # the collector picks the session by its mtime: keep it
    lines = mainf.read_text(encoding='utf-8').splitlines()
    rec = json.loads(next(x for x in lines if 'task.py finish' in x))
    rec['timestamp'] = min(json.loads(x)['timestamp'] for x in lines if '"timestamp"' in x)
    s = json.dumps(rec).replace('task.py finish', 'task.py set-type .laiath/tasks/09-99-demo model-enable')
    mainf.write_text('\n'.join([lines[0], s.replace('tu_main_fin', 'tu_main_setup').replace('mm_fin', 'mm_setup')] + lines[1:]) + '\n',
                     encoding='utf-8')
    os.utime(mainf, (mtime, mtime))
    a = Namespace(home=tmp_path / 'home', laiath=tmp_path / 'laiath', artifacts=tmp_path / 'artifacts', dump=None, work=None,
                  path_map=f'/work/laiath={tmp_path / "laiath"},/work/home={tmp_path / "home"}', now=NOW, issue=1, build=1,
                  run_url='', env='e', model='m', timeout_h='2', cost_limit='50')
    st = _states(flow_state.compute(collect.load_ctx(a), _flow()))
    assert st['precheck'] == 'done' and st['gguf'] == 'skipped' and st['finish'] == 'done'


def test_gguf_detect_marker_only():
    det = _gguf_det()
    assert det == {'order': 1, 'agent': 'plan', 'prompt_re': '(?m)^GGUF-ANALYSIS:'}
    mk = 'GGUF-ANALYSIS: .laiath/tasks/09-99-demo\nwrite gguf-analysis.md'
    assert flow_state._match(det, 'plan', mk, [], 0, {}) == -1
    assert flow_state._match(det, 'plan', 'Level 1 design; see gguf-analysis.md, Step 0', [], 0, {}) is None


def test_gguf_marker_midline_not_gguf(tmp_path, monkeypatch):
    det = _gguf_det()
    assert flow_state._match(det, 'plan', 'cite the line `GGUF-ANALYSIS: .laiath/tasks/x` here', [], 0, {}) is None
    _custom(monkeypatch, [('aplan1', 'plan', 'Level 1 design; quote GGUF-ANALYSIS: .laiath/tasks/x',
                           [('Write', dict(file_path='plan.md'))], 'done'), IMPL])
    st = _states(flow_state.compute(_ctx(tmp_path, 'debugging'), _flow()))
    assert st['gguf'] in ('idle', 'skipped') and st['plan'] != 'idle'


def test_gguf_done_then_scope(tmp_path, monkeypatch):
    _custom(monkeypatch, [
        ('agg1', 'plan', 'GGUF-ANALYSIS: .laiath/tasks/09-99-demo', [('Write', dict(file_path='gguf-analysis.md'))], 'done'),
        ('asc1', 'scope', 'scope the issue', [('Write', dict(file_path='scope.json'))], 'done'), IMPL])
    st = _states(flow_state.compute(_ctx(tmp_path, 'debugging'), _flow()))
    assert st['gguf'] == 'done' and st['scope'] == 'done'


def test_flow_layout_is_integer_grid():
    """x, y are grid column/row units (the page scales them); one node per cell."""
    cells = [(n['x'], n['y']) for n in _flow()['nodes'] if n['group'] != 'external']
    assert all(isinstance(x, int) and isinstance(y, int) and x >= 0 and y >= 0 for x, y in cells)
    assert len(cells) == len(set(cells))


def _custom(monkeypatch, agents):
    monkeypatch.setattr(mf, '_agents', lambda scenario: agents)


IMPL = ('aimpl1', 'implement', 'WP-BRIEF: .laiath/tasks/09-99-demo/wp/WP1.md', [('Edit', dict(file_path='a.rs'))], 'done')


def _bash(cmd):
    return [('Bash', dict(command=cmd))]


def test_at_base_runs_are_plan_review(tmp_path, monkeypatch):
    td = '.laiath/tasks/09-99-demo'
    vs = 'python .laiath/scripts/validation_status.py'
    _custom(monkeypatch, [
        ('aplan1', 'plan', 'Level 1 design', [('Write', dict(file_path='plan.md'))], 'done'),
        ('arun1', 'runner', f'Run: {vs} run {td} V01 --at-base', _bash(f'{vs} run {td} V01 --at-base'), 'ok'),
        ('arun2', 'runner', f'Run: {vs} probe {td}', _bash(f'{vs} probe {td}'), 'ok'), IMPL])
    ctx = _ctx(tmp_path, 'debugging')
    res = flow_state.compute(ctx, _flow())
    st = _states(res)
    assert st['plan_review'] != 'idle' and st['dbg_fix_verify'] == 'idle'
    assert 'debug' not in res['flow']['active_groups']
    # MAIN bash calls
    det = [d for n in _flow()['nodes'] if n['id'] == 'plan_review' for d in n['detect'] if d['agent'] == 'MAIN'][0]
    for cmd in (f'{vs} run {td} V01 --at-base', f'{vs} probe {td}'):
        assert flow_state._match(det, 'MAIN', '', [(0, cmd)], 0, {'plan': -1.0}) == 0, cmd
    assert flow_state._match(det, 'MAIN', '', [(0, f'{vs} run {td} V01')], 0, {'plan': -1.0}) is None


def test_probe_before_any_plan_is_not_plan_review(tmp_path, monkeypatch):
    """external run #86: an early host-readiness runner whose command list held a `probe` step, sent before GGUF analysis,
    scope and plan, lit Plan review and greyed GGUF as skipped. A probe counts as Plan review only after a plan act."""
    td = '.laiath/tasks/09-99-demo'
    vs = 'python .laiath/scripts/validation_status.py'
    ready = ('arun0', 'runner', f'SUBTASK: t1\n1. `id; ls -l /dev/dri`\n5. `{vs} probe {td} 2>&1 | tail -15`',
             _bash(f'{vs} probe {td}'), 'ok')
    _custom(monkeypatch, [ready, IMPL])  # the fixture builder needs an implement act; it comes later in time
    st = _states(flow_state.compute(_ctx(tmp_path, 'debugging'), _flow()))
    assert st['plan_review'] == 'idle'
    det = [d for n in _flow()['nodes'] if n['id'] == 'plan_review' for d in n['detect'] if d['agent'] == 'MAIN'][0]
    assert flow_state._match(det, 'MAIN', '', [(0, f'{vs} probe {td}')], 0, {}) is None


def test_probe_fallback_runner_is_not_plan_review(tmp_path, monkeypatch):
    """external run #67: a single-case HEAD runner carrying only the stale-probe-key fallback sentence is not Plan review."""
    td = '.laiath/tasks/09-99-demo'
    vs = 'python .laiath/scripts/validation_status.py'
    plan = ('aplan1', 'plan', 'Level 1 design', [('Write', dict(file_path='plan.md'))], 'done')
    fb = (f'From /work/laiath run: `{vs} run {td} V07 --timeout 6900`\n'
          f'If exit 6 stale-probe-key: run `validation_status.py probe {td}` once and re-issue once. No --force.')
    runners = {
        'base': [],
        'fallback': [('arun1', 'runner', fb, _bash(f'{vs} run {td} V07 --timeout 6900'), 'ok')],
        'at-base': [('arun1', 'runner', f'Run: {vs} run {td} V01 --at-base', _bash(f'{vs} run {td} V01 --at-base'), 'ok')],
    }
    out = {}
    for name, extra in runners.items():
        _custom(monkeypatch, [plan, *extra, IMPL])
        root = tmp_path / name
        root.mkdir()
        res = flow_state.compute(_ctx(root, 'debugging'), _flow())
        nodes = {n['id']: n for n in res['flow']['nodes']}
        edge = [e for e in res['flow']['edges'] if (e['from'], e['to']) == ('plan', 'plan_review')]
        out[name] = (nodes['plan_review']['runs'], sum(e['count'] for e in edge))
    assert out['fallback'] == out['base'], out
    assert out['at-base'][0] == out['base'][0] + 1, out


def test_fix_verify_needs_debug_first(tmp_path, monkeypatch):
    td = '.laiath/tasks/09-99-demo'
    vs = 'python .laiath/scripts/validation_status.py'
    _custom(monkeypatch, [
        ('aplan1', 'plan', 'Level 1 design', [('Write', dict(file_path='plan.md'))], 'done'),
        ('arun1', 'runner', 'run one', _bash(f'{vs} run {td} V01'), 'ok'), IMPL])
    st = _states(flow_state.compute(_ctx(tmp_path, 'debugging'), _flow()))
    assert st['dbg_fix_verify'] == 'idle'
    dets = [d for n in _flow()['nodes'] if n['id'] == 'dbg_fix_verify' for d in n['detect']]
    assert dets and all(d['after'] in ('dbg_debug', 'fix_implement', 'fix_plan') for d in dets)
    # `--at-base` is a fix-verify run only as a debug-graph experiment after a debug (external run #60)
    assert all('at-base' not in d['bash_re'] or (d['after'] == 'dbg_debug' and d.get('prompt_re', '').startswith('debug-graph'))
               for d in dets)


def test_scope_demand_counts_plan_review_fail(tmp_path, monkeypatch):
    hb = ('DEMAND scope {sev} RT-7 | plan.md:12 x -> y | basis: prd.md:3 "q"')
    for sev, want in (('HIGH', 1), ('MED', 0)):
        _custom(monkeypatch, [('arteam1', 'red-team', 'Red-team the testset', [('Read', dict(file_path='v.yaml'))],
                               hb.format(sev=sev)), IMPL])
        root = tmp_path / sev
        res = flow_state.compute(_ctx(root, 'finished'), _flow())
        assert res['counters']['plan_review_fail'] == want


def test_absent_file_collapses_to_one_missing_file(tmp_path):
    flow = _flow()
    out = flow_verify.verify(flow, tmp_path)  # empty root: every source file is absent
    files = {a['file'] for a in flow_verify.iter_anchors(flow)}
    assert sorted(l for l in out if l.startswith('MISSING-FILE')) == sorted(f'MISSING-FILE {f}' for f in files)
    assert not any(l.startswith('MISSING-ANCHOR') for l in out)
    fp = tmp_path / 'flow.json'
    fp.write_text(json.dumps(flow), encoding='utf-8')
    assert flow_verify.main(['--laiath', str(tmp_path), '--flow', str(fp)]) == 3


def _check_run(tmp_path, monkeypatch, prompt, tools, hb):
    _custom(monkeypatch, [IMPL, ('achk', 'check', prompt, tools, hb)])
    res = flow_state.compute(_ctx(tmp_path, 'debugging'), _flow())
    return _states(res), None, res


def _node(res, nid):
    return {n['id']: n for n in res['flow']['nodes']}[nid]


def test_record_overrides_prose(tmp_path, monkeypatch):
    hb = 'findings none' + chr(10) + 'GATE-REVIEW-CLEAR abc1234def'  # HB40-style prose quoting a clear verdict
    st, _c, res = _check_run(tmp_path, monkeypatch, 'CHECK-MODE: review abc1234',
                             [('Read', dict(file_path='a.rs')), mf.record_call('review', 'not_clear')], hb)
    assert st['code_review'] == 'failed' and _node(res, 'code_review')['fails'] == 1


def test_record_clear_is_done(tmp_path, monkeypatch):
    st, _c, res = _check_run(tmp_path, monkeypatch, 'CHECK-MODE: review abc1234',
                             [mf.record_call('review', 'clear')], 'FINDING: not clear prose')
    assert st['code_review'] == 'done' and _node(res, 'code_review')['fails'] == 0


@pytest.mark.parametrize('prompt,nid,hb', [
    ('CHECK-MODE: review abc1234', 'code_review', 'GATE-REVIEW-CLEAR abc1234'),
    ('CHECK-MODE: gate', 'result_review', 'gate-results: abc1234' + chr(10) + 'VALIDATION_FINISH'),
])
def test_no_record_is_noverdict(tmp_path, monkeypatch, prompt, nid, hb):
    st, _c, res = _check_run(tmp_path, monkeypatch, prompt, [('Read', dict(file_path='a.rs'))], hb)
    assert st[nid] == 'noverdict'
    n = _node(res, nid)
    assert n['fails'] == 0 and n['runs'] == 1


def test_noverdict_not_counted(tmp_path, monkeypatch):
    _custom(monkeypatch, [IMPL,
                          ('achk1', 'check', 'CHECK-MODE: review abc1234', [('Read', dict(file_path='a.rs'))], 'x'),
                          ('achk2', 'check', 'CHECK-MODE: gate', [('Read', dict(file_path='a.rs'))], 'y')])
    res = flow_state.compute(_ctx(tmp_path, 'debugging'), _flow())
    st = _states(res)
    assert st['code_review'] == 'noverdict' and st['result_review'] == 'noverdict'
    cnt = res['counters']
    assert cnt['code_review_fail'] == 0 and cnt['result_review_fail'] == 0
    assert _node(res, 'code_review')['fails'] == 0 and _node(res, 'result_review')['fails'] == 0


# ---- WP7b: corpus + record-call edge cases (V07)
CORPUS_PATHS = [LAIATH / '.claude' / 'hooks' / 'tests' / 'fixtures' / 'verdict_corpus.jsonl',
                LAIATH / '.laiath' / 'tmp' / 'dbg_sv' / 'corpus.jsonl']
UNCERTAIN = {'HB01', 'HB04', 'HB12', 'HB17', 'HB18', 'HB19', 'HB50', 'HB51', 'HB52', 'HB53', 'HB54', 'HB57', 'HB61',
             'HB64', 'HB65', 'HB67', 'HB69'}  # prd.md "User decision Q1": accepted, not human-confirmed
SHA40 = 'abc1234def5678abc1234def5678abc1234def56'


def _corpus():
    for p in CORPUS_PATHS:
        if p.is_file():
            rows = [json.loads(ln) for ln in p.read_text(encoding='utf-8').splitlines() if ln.strip()]
            assert len(rows) == 72, f'{p}: {len(rows)} rows'
            return rows
    pytest.fail('verdict corpus missing: ' + ', '.join(map(str, CORPUS_PATHS)))  # no skip: V07 must not pass on nothing


def _row_run(tmp_path, monkeypatch, row, tools):
    prompt = 'CHECK-MODE: gate' if row['mode'] == 'gate' else f'CHECK-MODE: review {SHA40[:7]}'
    nid = 'result_review' if row['mode'] == 'gate' else 'code_review'
    _custom(monkeypatch, [IMPL, ('achk', 'check', prompt, tools, row['text'])])
    res = flow_state.compute(_ctx(tmp_path, 'debugging'), _flow())
    return _node(res, nid)


def test_corpus_record_decides(tmp_path, monkeypatch):
    rows = _corpus()
    assert {r['label'] for r in rows} == {'clear', 'not_clear'}
    print('uncertain_labels=' + ','.join(sorted(r['id'] for r in rows if r.get('label_conf') != 'h')))
    assert {r['id'] for r in rows if r.get('label_conf') != 'h'} == UNCERTAIN
    bad = []
    for i, r in enumerate(rows):
        n = _row_run(tmp_path / f'r{i}', monkeypatch, r, [mf.record_call(r['mode'], r['label'], SHA40)])
        if (n['fails'] == 1) != (r['label'] != 'clear') or n['state'] not in ('done', 'failed'):
            bad.append(r['id'])
    assert not bad, bad  # 72/72


def _rec_result(monkeypatch, text, err):
    """Make every record Bash call's tool_result `text` (is_error=err)."""
    monkeypatch.setattr(mf, 'tool_result_text',
                        lambda name, inp: text if 'check_verdict.py record' in (inp or {}).get('command', '') else 'ok')
    orig = mf._result
    monkeypatch.setattr(mf, '_result', lambda t, tid, txt, err_=False, **k: orig(t, tid, txt, err=(err and txt == text)))


def _one_check(tmp_path, monkeypatch, tools, hb='GATE-REVIEW-CLEAR abc1234def'):
    _custom(monkeypatch, [IMPL, ('achk', 'check', 'CHECK-MODE: review abc1234', tools, hb)])
    return flow_state.compute(_ctx(tmp_path, 'debugging'), _flow())


def test_errored_record_call_ignored(tmp_path, monkeypatch):
    _rec_result(monkeypatch, 'boom: check_verdict.py crashed', True)
    res = _one_check(tmp_path, monkeypatch, [mf.record_call('review', 'clear')])
    assert _states(res)['code_review'] == 'noverdict' and _node(res, 'code_review')['fails'] == 0


@pytest.mark.parametrize('is_error', [False, True])
def test_refused_record_call_not_a_verdict(tmp_path, monkeypatch, is_error):
    _rec_result(monkeypatch, 'REFUSED fix-loop-cap (exit 6): 2 not_clear verdicts at this sha', is_error)
    res = _one_check(tmp_path, monkeypatch, [mf.record_call('review', 'not_clear')])
    assert _states(res)['code_review'] == 'noverdict' and _node(res, 'code_review')['fails'] == 0


def test_record_call_ids_mismatch(tmp_path, monkeypatch):
    """Bash tool_use ids and calls differ in count (duplicate id): never pair a refused result with a verdict."""
    echo = 'echo VERDICT-RECORDED review abc1234def5 clear'
    monkeypatch.setattr(mf, 'tool_result_text', lambda name, inp: (
        'REFUSED fix-loop-cap (exit 6)' if 'check_verdict.py record' in inp.get('command', '')
        else 'VERDICT-RECORDED review abc1234def5 clear' if echo in inp.get('command', '') else 'ok'))
    _custom(monkeypatch, [IMPL, ('achk', 'check', 'CHECK-MODE: review abc1234',
                                 [mf.record_call('review', 'not_clear'), ('Bash', dict(command=echo))], 'x')])
    ctx = _ctx(tmp_path, 'debugging')
    p = collect.agent_path(ctx, 'achk')
    s = Path(p).read_text(encoding='utf-8')
    assert s.count('achk_t1') == 2  # tool_use + tool_result
    Path(p).write_text(s.replace('achk_t1', 'achk_t0'), encoding='utf-8', newline='')
    res = flow_state.compute(collect.load_ctx(_args_for(tmp_path)), _flow())
    assert _states(res)['code_review'] == 'noverdict' and _node(res, 'code_review')['fails'] == 0


def _args_for(root):
    return Namespace(home=root / 'home', laiath=root / 'laiath', artifacts=root / 'artifacts', dump=None, work=None,
                     path_map=f'/work/laiath={root / "laiath"},/work/home={root / "home"}', now=NOW, issue=1, build=1,
                     run_url='', env='e', model='m', timeout_h='2', cost_limit='50')


def test_plan_respawn_counts_escalate_only(tmp_path, monkeypatch):
    plan = ('aplan', 'plan', 'Re-plan', [('Edit', dict(file_path='plan.md'))], 'replanned')
    for i, (verdict, want) in enumerate([('escalate', 1), ('not_clear', 0), ('clear', 0)]):
        _custom(monkeypatch, [IMPL, ('achk', 'check', 'CHECK-MODE: review abc1234',
                                     [mf.record_call('review', verdict)], 'FINDING HIGH a.rs:1 contract-wrong plan.md:3'),
                              plan])
        res = flow_state.compute(_ctx(tmp_path / f'v{i}', 'debugging'), _flow())
        assert res['counters']['plan_review_fail'] == want, verdict
    # an escalate with no plan started after it counts nothing
    _custom(monkeypatch, [IMPL, plan, ('achk', 'check', 'CHECK-MODE: review abc1234', [mf.record_call('review', 'escalate')], 'x')])
    assert flow_state.compute(_ctx(tmp_path / 'late', 'debugging'), _flow())['counters']['plan_review_fail'] == 0


def test_design_plan_mentioning_escalation_is_plan(tmp_path, monkeypatch):
    _custom(monkeypatch, [('aplan', 'plan', 'Design plan.md: add a fix-loop cap with escalation to plan',
                           [('Write', dict(file_path='plan.md'))], 'designed'), IMPL])
    res = flow_state.compute(_ctx(tmp_path, 'debugging'), _flow())
    assert _states(res)['plan'] == 'done'
    assert _states(res)['fix_plan'] == 'idle'


def test_escalate_replan_lights_fix_plan(tmp_path, monkeypatch):
    _custom(monkeypatch, [IMPL, ('achk', 'check', 'CHECK-MODE: review abc1234',
                                 [mf.record_call('review', 'escalate')], 'x'),
                          ('aplan', 'plan', 'Re-plan after escalate', [('Edit', dict(file_path='plan.md'))], 'replanned')])
    res = flow_state.compute(_ctx(tmp_path, 'debugging'), _flow())
    assert _states(res)['fix_plan'] == 'done'
    assert res['counters']['plan_review_fail'] == 1


STAGE_P = 'SUBTASK: t9\nWP-BRIEF: .laiath/tasks/09-99-demo/wp/WP-BUILD-ULT.md'


def _stage(aid, handback='stage green'):
    return (aid, 'implement', STAGE_P, [('Edit', dict(file_path='a.rs'))], handback)


def _edge(res, frm, to):
    return [e for e in res['flow']['edges'] if (e['from'], e['to']) == (frm, to)]


def test_build_ult_stage_node(tmp_path, monkeypatch):
    """R18: a Build+ULT stage dispatch is its own main-row node; WP / FIX briefs are not; no stage -> skipped + bypass."""
    def run(name, agents):
        _custom(monkeypatch, agents)
        root = tmp_path / name
        root.mkdir()
        return flow_state.compute(_ctx(root, 'debugging'), _flow())
    res = run('stage', [IMPL, _stage('astage1')])
    st = _states(res)
    assert st['build_ult'] == 'done' and st['implement'] == 'partial'
    assert sum(e['count'] for e in _edge(res, 'implement', 'build_ult')) == 1
    fix = ('afix1', 'implement', 'WP-BRIEF: .laiath/tasks/09-99-demo/wp/FIX1.md', [('Edit', dict(file_path='a.rs'))], 'FIX1 done')
    st = _states(run('fix', [IMPL, fix]))
    assert st['fix_implement'] != 'idle' and st['build_ult'] not in ('done', 'failed')
    prose = ('afix2', 'implement', 'Build+ULT stage procedure applies here\nWP-BRIEF: .laiath/tasks/09-99-demo/wp/FIX1.md',
             [('Edit', dict(file_path='a.rs'))], 'FIX1 done')
    st = _states(run('prose', [IMPL, prose]))
    assert st['build_ult'] not in ('done', 'failed') and st['fix_implement'] != 'idle'
    review = ('arev1', 'check', 'CHECK-MODE: review abc1234', [mf.record_call('review', 'clear')], 'ok')
    res = run('with-stage', [IMPL, _stage('astage1'), review])
    assert sum(e['count'] for e in _edge(res, 'build_ult', 'code_review')) == 1
    res = run('no-stage', [IMPL, review])
    assert _states(res)['build_ult'] == 'skipped'
    byp = _edge(res, 'implement', 'code_review')
    assert byp and byp[0]['kind'] == 'bypass' and byp[0]['count'] == 1 and _edge(res, 'build_ult', 'code_review')[0]['count'] == 0
    # RT-307: a stage that hands rows to debug is failed until its re-dispatch, then done; the failure stays counted
    res = run('fail', [IMPL, _stage('astage1', 'NOT-MINE: FAIL -> debug .laiath/tmp/log')])
    bu = {n['id']: n for n in res['flow']['nodes']}['build_ult']
    assert bu['state'] == 'failed' and bu['fails'] == 1
    res = run('redo', [IMPL, _stage('astage1', 'NOT-MINE: FAIL -> debug .laiath/tmp/log'), _stage('astage2')])
    bu = {n['id']: n for n in res['flow']['nodes']}['build_ult']
    assert bu['state'] == 'done' and bu['fails'] == 1


def test_loop_build_ult_node(tmp_path, monkeypatch):
    """R8: the loop Build+ULT stage after a fix is `dbg_build_ult`; the legacy implement/fix edges are gone."""
    td = '.laiath/tasks/09-99-demo'
    vs = 'python .laiath/scripts/validation_status.py'

    def run(name, agents):
        _custom(monkeypatch, agents)
        root = tmp_path / name
        root.mkdir()
        res = flow_state.compute(_ctx(root, 'debugging'), _flow())
        return res

    def n(res, nid):
        return {x['id']: x for x in res['flow']['nodes']}[nid]

    def cnt(res, a, b):
        return sum(e['count'] for e in _edge(res, a, b))
    patch = ('adbg1', 'debug', 'debug C01 failure', [('Edit', dict(file_path='a.rs'))], 'patched')
    proof = ('arun1', 'runner', 'FIX-VERIFY: C01', _bash(f'{vs} run {td} C01'), 'ok')
    res = run('dbg', [IMPL, patch, _stage('astage1'), proof])
    assert n(res, 'dbg_debug')['runs'] == 1 and n(res, 'dbg_build_ult')['runs'] == 1 and n(res, 'dbg_fix_verify')['runs'] == 1
    assert n(res, 'build_ult')['runs'] == 0
    assert cnt(res, 'dbg_debug', 'dbg_build_ult') == 1 and cnt(res, 'dbg_build_ult', 'dbg_fix_verify') == 1
    fix = ('afix1', 'implement', 'WP-BRIEF: .laiath/tasks/09-99-demo/wp/FIX1.md', [('Edit', dict(file_path='a.rs'))], 'FIX-READY: C01')
    res = run('fix', [IMPL, fix, _stage('astage1')])
    assert n(res, 'dbg_build_ult')['runs'] == 1 and n(res, 'build_ult')['runs'] == 0
    assert cnt(res, 'fix_implement', 'dbg_build_ult') == 1
    res = run('notmine', [IMPL, patch, _stage('astage1', 'NOT-MINE: FAIL -> debug .laiath/tmp/log'),
                          ('adbg2', 'debug', 'debug stage log .laiath/tmp/log', [('Edit', dict(file_path='a.rs'))], 'patched')])
    assert n(res, 'dbg_build_ult')['state'] == 'failed' and cnt(res, 'dbg_build_ult', 'dbg_debug') >= 1
    plan = ('aplan1', 'plan', 'Re-plan LINT-TESTSET C01 bin-without-build', [('Edit', dict(file_path='plan.md'))], 'replanned')
    lint = 'LINT-TESTSET C01 bin-without-build'
    res = run('lint-loop', [IMPL, patch, _stage('astage1', lint), plan])
    assert cnt(res, 'dbg_build_ult', 'fix_plan') == 1
    res = run('lint-main', [IMPL, _stage('astage1', lint), plan])
    assert cnt(res, 'build_ult', 'fix_plan') == 1
    removed = {('implement', 'dbg_debug'), ('fix_implement', 'dbg_debug'), ('implement', 'fix_plan'),
               ('dbg_debug', 'dbg_fix_verify'), ('fix_implement', 'dbg_fix_verify')}
    assert not removed & {(e['from'], e['to']) for e in _flow()['edges']}


def _loop_sim(tmp_path, name):
    import harness_sim as hs
    import test_harness_monitor_debugloop as dl
    sim = hs.Sim(tmp_path / name, elapsed=6000)
    hs._plan_phase(sim)
    return hs, dl, sim


def test_no_stage_promote_before_review_keeps_implement_return(tmp_path):
    """RT-301: without a stage, a mid-implement promote followed by a later WP and the review still credits ONE return,
    to Implement, and the review is drawn from Implement by the bypass."""
    hs, dl, sim = _loop_sim(tmp_path, 'nostage')
    hs._impl_phase(sim, 1)
    dl._not_mine(sim)
    dl._loop(sim, 'abc100')
    dl._impl(sim)
    dl._review(sim, 'abc200')
    _snap, _nodes, ed = dl._snap_parts(sim, tmp_path)
    assert dl._returns(ed) == {n: int(n == 'implement') for n in dl.RETURN_TO}
    e = ed[('implement', 'code_review')]
    assert e['kind'] == 'bypass' and e['count'] == 1


def test_build_ult_closes_debug_windows(tmp_path):
    """RT-302: after a mid-implement debug loop, the stage act closes the debug windows: the WP-work commit and the
    review that follow it are Main-row acts (Code review), not Promote + commit / Code gate."""
    hs, dl, sim = _loop_sim(tmp_path, 'closes')
    hs._impl_phase(sim, 1)
    dl._not_mine(sim)
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    sim.runner(f'{dl.TASKRUN} C04', prompt='run debug-graph-1.json experiment')
    sim.agent('implement', f'SUBTASK: t9\nWP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP-BUILD-ULT.md',
              [('Edit', dict(file_path='b.rs'))], handback='stage green')
    sim.main_bash('git commit -m "WP work"')
    dl._review(sim, 'abc300')
    _snap, nodes, _ed = dl._snap_parts(sim, tmp_path)
    assert nodes['code_review']['runs'] == 1
    assert nodes['dbg_code_gate']['runs'] == 0 and nodes['dbg_promote_commit']['runs'] == 0
