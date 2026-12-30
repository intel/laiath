# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Perf workflow view: tuning-run reader (`perf.workflow`, `perf.kernels`), the `perfwf_*` flow row and the labels.

Fixtures come from `perf_fixtures.build_full` (kernel_optimizer launch args, run dir trace, memory nodes in their real
shapes). Prints `PERFWF <scenario> ...`, `PERFWF-LABELS ok=1 max_len=<n>` and `PERFWF-DONE n=<k> fail=0`.
"""
import re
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
import perf_flow  # noqa: E402
import perf_view  # noqa: E402

STAGES = perf_flow._WF
TASK = perf_fixtures.TASK
BANNED = ('build', 'check', 'merge', 'implement', 'validate', 'gate', 'driver', 'director', 'node', 'ledger', 'plateau')

# scenario -> (present, current, stage states accept..summary, tries, used, max, kept, dropped)
EXPECT = {
    'wf-absent': (False,),
    'wf-before-round': (False,),
    'wf-remote': (False,),
    'wf-unreadable': (False,),
    'wf-no-trace': (True, None, 'pppppppp', 0, 0, 10, 0, 0),
    'wf-refused': (True, 'accept', 'dsssssss', 0, 0, 10, 0, 0),
    'wf-declined': (True, None, 'ssssssss', 0, 0, 10, 0, 0),
    'wf-lite-budget': (True, 'keep', 'ddddddpp', 3, 1.5, 2, 1, 2),
    'wf-attempt-propose': (True, 'propose', 'ddappppp', 1, 0, 10, 0, 0),
    'wf-attempt-write': (True, 'write', 'dddapppp', 1, 0, 10, 0, 0),
    'wf-attempt-test': (True, 'test', 'ddddappp', 1, 0, 10, 0, 0),
    'wf-attempt-kept': (True, 'keep', 'ddddddpp', 1, 1, 10, 1, 0),
    'wf-attempt-dropped': (True, 'keep', 'ddddddpp', 1, 1, 10, 0, 1),
    'wf-multi-round': (True, 'write', 'dddapppp', 3, 3, 10, 1, 1),
    'wf-stop-no-gain': (True, 'summary', 'ddddddsd', 2, 2, 10, 0, 2),
    'wf-stop-goal': (True, 'summary', 'dddddddd', 1, 1, 10, 1, 0),
    'wf-tree': (True, 'keep', 'ddddddpp', 7, 9.5, 10, 3, 4),
    'wf-kv-compute': (True, 'keep', 'ddddddpp', 1, 1, 10, 1, 0),
    'wf-kv-fused': (True, 'keep', 'ddddddpp', 1, 1, 10, 1, 0),
    'wf-kv-moe-mem': (True, 'keep', 'ddddddpp', 3, 3, 10, 2, 1),
    'wf-r4-compute': (True, 'summary', 'ddddddda', 4, 5, 10, 1, 3),
    'wf-r4-memory': (True, 'keep', 'ddddddpp', 1, 1, 10, 1, 0),
    'wf-r4-fused': (True, 'summary', 'ddddddda', 2, 2, 10, 1, 1),
    'wf-r4-moe': (True, 'keep', 'ddddddpp', 1, 1, 10, 1, 0),
}
_NO_LAUNCH = (f'no kernel_optimizer_launch_args.json in .laiath/tmp/{TASK}/ or '
              f'.laiath/tasks/{TASK}/scratch/ko-r*/ (no tuning run launched)')   # both lookup roots (cbe9474c3)
REASON = {
    'wf-absent': _NO_LAUNCH,
    'wf-before-round': _NO_LAUNCH,
    'wf-remote': 'tuning run r-remote runs on box1; run directory not copied back (ko_exec.sh get)',
    'wf-unreadable': 'kernel_optimizer_launch_args.json unreadable (JSONDecodeError)',
}
_LETTER = dict(done='d', active='a', skipped='s', pending='p')


def _sec(name):
    root = Path(laiath_tmp.mkdtemp(prefix='perfwf-'))
    child = perf_fixtures.build_full(root, name)
    return perf_view.build(child.parent / 'ep', child)


def _states(wf):
    return ''.join(_LETTER[wf['stages'][k]] for k in STAGES)


def test_wf_scenarios():
    assert set(EXPECT) == set(perf_fixtures.FULL_SCENARIOS)
    fail = 0
    for name in perf_fixtures.FULL_SCENARIOS:
        sec = _sec(name)
        wf, kn = sec['workflow'], sec['kernels']
        exp = EXPECT[name]
        ok = wf['present'] is exp[0]
        if not exp[0]:
            ok = ok and wf['reason'] == REASON[name] and kn['present'] is False and kn['reason'] == REASON[name]
            line = f"PERFWF {name} present=0 current=none tries=0 budget=0/0 kept=0 dropped=0 kernels=0 ok={int(ok)}"
        else:
            cur, states, tries, used, mx, kept, dropped = exp[1:]
            ok = ok and wf['current'] == cur and _states(wf) == states and wf['tries'] == tries
            ok = ok and wf['budget_used'] == used and wf['budget_max'] == mx
            ok = ok and wf['kept'] == kept and wf['dropped'] == dropped
            act = [k for k in STAGES if wf['stages'][k] == 'active']
            ok = ok and len(act) == (1 if (cur in STAGES and wf['stages'].get(cur) == 'active') else 0)
            ok = ok and all(len(v) <= 18 for v in wf['notes'].values())
            line = (f"PERFWF {name} present=1 current={wf['current'] or 'none'} tries={wf['tries']} "
                    f"budget={wf['budget_used']:g}/{wf['budget_max']} kept={wf['kept']} dropped={wf['dropped']} "
                    f"kernels={len(kn['runs'])} ok={int(ok)}")
        fail += 0 if ok else 1
        print(line)
        assert ok, line
    print(f"PERFWF-DONE n={len(perf_fixtures.FULL_SCENARIOS)} fail={fail}")
    assert fail == 0


def test_wf_notes_and_integration():
    n = _sec('wf-declined')['workflow']['notes']
    assert n['accept'] == 'not run this round'
    assert _sec('wf-refused')['workflow']['notes']['accept'] == 'refused'
    assert _sec('wf-no-trace')['workflow']['notes']['accept'] == 'no trace yet'
    goal = _sec('wf-stop-goal')['workflow']
    assert goal['integration'] == 'integrated' and goal['notes']['engine'] == 'integrated' and goal['report'] is True
    assert goal['stages']['engine'] == 'done'
    ng = _sec('wf-stop-no-gain')['workflow']
    assert ng['stages']['engine'] == 'skipped' and ng['stages']['summary'] == 'done' and ng['integration'] is None
    k = _sec('wf-attempt-kept')['workflow']
    assert k['notes']['keep'] == 'last: kept' and k['notes']['test'] == '1.50x vs ref' and k['baseline_ms'] == 0.5
    assert k['notes']['reference'] == '0.5 ms' and k['notes']['write'] == '1/10 used'
    assert _sec('wf-attempt-dropped')['workflow']['notes']['keep'] == 'last: dropped'


def test_wf_kernels():
    sec = _sec('wf-multi-round')
    runs = sec['kernels']['runs']
    assert sec['kernels']['present'] is True and len(runs) == 4
    assert [r['kernel'] for r in runs] == ['rmsnorm_residual', 'moe_grouped_gemm_up', 'sdp_decode_paged',
                                           'sdp_prefill_cascade']
    assert [r['round'] for r in runs] == ['D2', 'P2', 'D1', 'P1']
    shares = {r['kernel']: (r['share_pct'], r['share_reason']) for r in runs}
    assert shares['sdp_prefill_cascade'] == (41.2, None) and shares['moe_grouped_gemm_up'] == (22.7, None)
    assert shares['rmsnorm_residual'] == (6.1, None)
    assert shares['sdp_decode_paged'] == (None, 'kernel name not in any table row (sdp_decode_paged)')
    by = {r['kernel']: r for r in runs}
    for k, base, best, sp in (('sdp_prefill_cascade', 0.5, 0.357, 1.4), ('sdp_decode_paged', 0.2, 0.16, 1.25),
                              ('rmsnorm_residual', 0.1, 0.08, 1.25)):
        r = by[k]
        assert (r['base_ms'], r['best_ms'], r['speedup'], r['speed_reason']) == (base, best, sp, None)
    r = by['moe_grouped_gemm_up']
    assert r['base_ms'] == 1.0 and r['best_ms'] is None and r['speedup'] is None and r['speed_reason'] == 'no kept attempt'
    p1 = by['sdp_prefill_cascade']['attempts']
    a1, a2 = p1
    assert a1['node'] == 1 and a1['change'] == 'chunk-level load/compute split' and a1['direction'] == 'micro'
    assert a1['kept'] is True and a1['speedup'] == 1.4 and a1['phase'] == 'mid'
    assert a1['skills'] == ['skills/kernel/sdp/SKILL.md', 'skills/kernel/slm/SKILL.md'] and a1['skills_reason'] is None
    assert a2['kept'] is False and a2['skills'] == [] and a2['skills_reason'] == 'no skill: pattern source novel'
    assert by['sdp_decode_paged']['attempts'][0]['skills_reason'] == 'no skill recorded'
    untested = by['moe_grouped_gemm_up']['attempts'][1]
    assert untested['kept'] is None and untested['reason'] == 'no verify section (attempt not tested)'
    # the current run's kernel comes from the launch args, the others from their input_contract.json
    assert by['rmsnorm_residual']['kernel_reason'] is None
    goal = _sec('wf-stop-goal')['kernels']['runs']
    assert len(goal) == 1 and goal[0]['round'] is None and goal[0]['round_reason'] == 'run count 1 differs from tuned rounds 4'
    ab = _sec('wf-absent')['kernels']
    assert ab['present'] is False and ab['reason'] == REASON['wf-absent'] and ab['runs'] == []
    nt = _sec('wf-no-trace')['kernels']
    assert nt['present'] is False and nt['reason'] == 'no run has memory nodes yet'


def test_wf_launch_newest():
    import json
    import os
    import time
    pf = perf_fixtures
    root = Path(laiath_tmp.mkdtemp(prefix='perfwf-'))
    child = pf.build_loop(root, 'awaiting-run-result')
    nodes = [pf.ko_base(0.5), pf.ko_node(1, ms=0.4, speedup=1.25)]
    pf.ko_run(root, TASK, 'r_old', 'k_old', nodes, trace=[pf._ACC, pf._REF])
    tmp = root / '.laiath' / 'tmp' / TASK
    old_launch = tmp / 'kernel_optimizer_launch_args.json'
    new_launch = tmp / 'ko-r8' / 'kernel_optimizer_launch_args.json'
    t = time.time()
    os.utime(old_launch, (t - 200, t - 200))
    # remote launch in a subdir, newer than the local one: workflow absent, closed runs stay listed
    pf.ko_run(root, TASK, 'r_new', 'k_new', [], launch_sub='ko-r8', local=False,
              exec_target={'ssh_host': 'h1', 'ko_root': '/opt/ko'})
    os.utime(new_launch, (t - 100, t - 100))
    sec = perf_view.build(child.parent / 'ep', child)
    wf = sec['workflow']
    assert wf['present'] is False and 'r_new' in wf['reason'] and 'h1' in wf['reason'], wf
    assert sec['kernels']['present'] is True and 'r_old' in [r['run_id'] for r in sec['kernels']['runs']]
    # an open pending round opened after both launches: no tuning run launched for it yet
    hp = child.parent / 'ep' / 'handoff.json'
    h = json.loads(hp.read_text(encoding='utf-8'))
    rounds = h['stages'][0]['perf']['followup']['rounds']
    rounds[-1]['at'] = '2099-01-01T00:00:00Z'
    pf._rewrite_rounds(child, rounds)
    wf = perf_view.build(child.parent / 'ep', child)['workflow']
    assert wf['present'] is False and wf['reason'].startswith('no tuning run launched for R'), wf
    rounds[-1]['at'] = '2026-12-05T01:10:00Z'
    pf._rewrite_rounds(child, rounds)
    # a newer local run launched from a subdir is the current tuning run
    pf.ko_run(root, TASK, 'r_new2', 'k2', nodes, trace=[pf._ACC, pf._REF], launch_sub='ko-r9')
    os.utime(tmp / 'ko-r9' / 'kernel_optimizer_launch_args.json', (t - 10, t - 10))
    sec = perf_view.build(child.parent / 'ep', child)
    assert sec['workflow']['present'] is True and sec['workflow']['run_id'] == 'r_new2'
    fl = [f for f in sec['inprogress']['in_flight'] if f['kind'] == 'workflow']
    assert fl and 'r_new2' in fl[0]['label']
    # no launch file at all: the old absent reason
    root2 = Path(laiath_tmp.mkdtemp(prefix='perfwf-'))
    c2 = pf.build_loop(root2, 'awaiting-run-result')
    assert perf_view.build(c2.parent / 'ep', c2)['workflow']['reason'] == REASON['wf-absent']


def test_wf_budget_parity_with_driver():
    macro = [perf_fixtures.ko_base(0.5), perf_fixtures.ko_node(1, direction='macro')]
    assert perf_view._ko_budget(macro, {'lite_mode': True}, {'resume_epoch': '2'}) == (2.0, 10)
    assert perf_view._ko_budget(macro, {'lite_mode': True, 'budget': {'attempts': 4}}, {}) == (2.0, 4)
    assert perf_view._ko_budget(macro, {'lite_mode': True}, {}) == (1.0, 2)
    # resume_epoch inside the contract meta is not the launch arg the driver reads
    assert perf_view._ko_budget(macro, {'lite_mode': True, 'resume_epoch': '2'}, {}) == (1.0, 2)
    assert perf_view._ko_budget(macro, {}, {}) == (2.0, 10)


def test_wf_ko_budget_used_per_attempt():
    pf = perf_fixtures
    nodes = [pf.ko_base(0.5), pf.ko_node(1), pf.ko_node(2, kept=False, passed=False), pf.ko_node(3, direction='macro')]
    sec = _ko_sec(nodes)
    wf = sec['workflow']
    assert [a['budget_used'] for a in wf['attempts']] == [1.0, 1.5, 3.5]
    run = sec['kernels']['runs'][0]
    assert run['budget_used'] == 3.5 == wf['budget_used'] and run['budget_max'] == 10
    assert run['budget_max_source'] == 'driver default' and wf['budget_max_source'] == 'driver default'
    run = _ko_sec(nodes, meta={'budget': {'attempts': 6}})['kernels']['runs'][0]
    assert run['budget_max'] == 6 and run['budget_max_source'] == 'budget.attempts'
    # a node whose correctness was not checked costs nothing
    unchecked = [pf.ko_base(0.5), pf.ko_node(1), pf.ko_node(2, checked=False)]
    assert [a['budget_used'] for a in _ko_sec(unchecked)['workflow']['attempts']] == [1.0, 1.0]
    # the last attempt of the compute fixture carries the run's budget
    fx = _sec('wf-r4-compute')['workflow']
    assert fx['attempts'][-1]['budget_used'] == fx['budget_used']


def test_wf_attempt_reasons_for_missing_fields():
    n = perf_fixtures.ko_node(1)
    del n['design']['direction_class']
    assert 'no direction_class in the design section' in perf_view._ko_attempt(n)['reason']
    m = perf_fixtures.ko_node(2)
    del m['verify']['perf']['speedup_over_baseline']
    a = perf_view._ko_attempt(m)
    assert a['speedup'] is None and a['reason'] == 'no speedup in the verify section'


def test_wf_reader_failure_is_contained(monkeypatch):
    root = Path(laiath_tmp.mkdtemp(prefix='perfwf-'))
    child = perf_fixtures.build_full(root, 'wf-attempt-kept')

    def boom(*a, **k):
        raise OSError('disk')
    monkeypatch.setattr(perf_view, '_ko_runs', boom)
    sec = perf_view.build(child.parent / 'ep', child)
    assert sec['workflow'] == {'present': False, 'reason': 'tuning run unreadable (OSError)'}
    assert sec['kernels']['reason'] == 'tuning run unreadable (OSError)'
    assert any(w.startswith('tuning run: OSError') for w in sec['warnings'])


def test_wf_flow_row():
    sec = _sec('wf-multi-round')
    lane, _ = perf_flow.lane(sec, [dict(y=3)])
    nodes, edges = perf_flow.workflow_row(sec, lane)
    ly = max(n['y'] for n in lane)    # monitor-ko-flow WP2: the reuse row sits under the lane, the workflow row one lower
    assert [n['id'] for n in nodes] == ['perfwf_' + k for k in STAGES] and [n['x'] for n in nodes] == list(range(8))
    assert all(n['y'] == ly + 1 and n['group'] == 'perf-run' and n['optional'] is False for n in nodes)
    assert [n['label'] for n in nodes] == ['Accept job', 'Reference run', 'Propose change', 'Write kernel',
                                           'Test and time', 'Keep or drop', 'Add to engine', 'Summary']
    assert all(isinstance(n.get('title'), str) and n['title'] for n in nodes)
    assert 'budget 3/10 attempts' in nodes[2]['title']
    by = {n['id']: n for n in nodes}
    assert by['perfwf_write']['state'] == 'running' and by['perfwf_propose']['state'] == 'done'
    assert by['perfwf_keep']['fails'] == 1 and by['perfwf_propose']['runs'] == 3
    ret = [e for e in edges if e['kind'] == 'return']
    assert len(ret) == 1 and ret[0]['from'] == 'perfwf_keep' and ret[0]['to'] == 'perfwf_propose'
    assert ret[0]['label'] == 'next attempt' and ret[0]['count'] == 2
    assert sum(e['kind'] == 'next' for e in edges) == 8
    inside = [e for e in edges if e['to'] == 'perfwf_accept']   # was perf_optimize -> perfwf_accept 'inside'
    assert len(inside) == 1 and inside[0]['from'] == 'perfreuse_level' and inside[0]['label'] == 'G4-G7 KO run'
    # absent run data -> all eight stages idle, the reason in the first node's title
    asec = _sec('wf-absent')
    alane, _ = perf_flow.lane(asec, [])
    an, ae = perf_flow.workflow_row(asec, alane)
    assert [n['id'] for n in an] == ['perfwf_' + k for k in STAGES]
    assert all(n['state'] == 'idle' and n['runs'] == 0 and n['fails'] == 0 for n in an)
    assert an[0]['note'] == 'no run data' and REASON['wf-absent'] in an[0]['title']
    assert all(REASON['wf-absent'] not in n['title'] and 'note' not in n for n in an[1:])
    assert sum(e['kind'] == 'next' for e in ae) == 8 and sum(e['kind'] == 'return' for e in ae) == 1
    assert all(e['state'] == 'idle' and e['count'] == 0 for e in ae)
    assert perf_flow.workflow_row(perf_view.empty(), alane) == ([], [])


def _flow_ctx(tmp_path):
    import collect
    import test_harness_monitor_collect as thc
    return collect, thc._ctx(tmp_path)


def test_wf_flow_section(tmp_path, monkeypatch):
    collect, ctx = _flow_ctx(tmp_path / 'c')
    sec = _sec('wf-multi-round')
    monkeypatch.setattr(collect, 'perf_section', lambda c: sec)
    out = collect.flow_section(ctx)
    out = collect.flow_section(ctx)  # idempotent
    assert sum(1 for n in out['nodes'] if n.get('group') == 'perf') == 6
    assert sum(1 for n in out['nodes'] if n.get('group') == 'perf-run') == 8
    assert sum(1 for e in out['edges'] if e['kind'] == 'return' and e['label'] == 'next round') == 1


def test_wf_flow_section_guard(tmp_path, monkeypatch):
    collect, ctx = _flow_ctx(tmp_path / 'c')
    base = [n['id'] for n in collect.flow_section(_flow_ctx(tmp_path / 'b')[1])['nodes']]
    sec = _sec('wf-multi-round')
    monkeypatch.setattr(collect, 'perf_section', lambda c: sec)

    def boom(*a, **k):
        raise ValueError('boom')
    monkeypatch.setattr(perf_flow, 'workflow_row', boom)
    out = collect.flow_section(ctx)
    assert [n['id'] for n in out['nodes']] == base
    assert any(w.startswith('perf lane: ValueError') for w in ctx.warnings)


def test_wf_labels():
    mx = 0
    seen_notes = 0
    for name in perf_fixtures.FULL_SCENARIOS:
        sec = _sec(name)
        lane, _ = perf_flow.lane(sec, [])
        row, _ = perf_flow.workflow_row(sec, lane)
        for n in lane + row:
            if n['group'] == 'perf-reuse':      # monitor-ko-flow: labels pinned by flow.json flows.perf_reuse (anchored)
                continue
            lbl = n['label']
            words = lbl.split()
            assert 1 <= len(words) <= 3 and len(lbl) <= 16 and lbl.isascii(), lbl
            assert not set(re.findall(r'[a-z]+', lbl.lower())) & set(BANNED), lbl
            mx = max(mx, len(lbl))
            assert isinstance(n.get('title'), str) and n['title'], n['id']
            if n['group'] == 'perf':
                assert len(n['title']) >= 20 and n['title'].endswith(('.', ')')), n['title']
            # the <= 18 char limit is for workflow-row notes (plan-lite C4); lane notes keep their pinned text (R1)
            if 'note' in n and n['group'] == 'perf-run':
                seen_notes += 1
                assert len(n['note']) <= 18, n['note']
    assert seen_notes > 0
    print(f"PERFWF-LABELS ok=1 max_len={mx}")


def test_share_lookup_note_and_combination():
    cell = 'laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf (q_len=1, 24 q heads / 8 kv)'
    shares = {cell: 27.0, 'plain_kernel': 5.0}
    ffi = 'laiath_esimd_sdp_hd128_bf16_relbias_sink_paged_lgrf'
    assert perf_view._share_lookup(shares, 'plain_kernel', []) == 5.0
    assert perf_view._share_lookup(shares, ffi, []) == 27.0
    assert perf_view._share_lookup(shares, 'sdp_hd128_relbias_sink_decode', [ffi]) == 27.0
    assert perf_view._share_lookup(shares, 'sdp_hd128_relbias_sink_decode', []) is None
    assert perf_view._share_lookup(shares, 'relbias', []) is None
    assert perf_view._ko_combination({'kernel': {'combination': [ffi, 3]}}) == [ffi]
    assert perf_view._ko_combination({'kernel': {'combination': 'fixed'}}) == []


def test_wf_now_tuning():
    import json
    import os
    import time
    pf = perf_fixtures
    root = Path(laiath_tmp.mkdtemp(prefix='perfwf-'))
    child = pf.build_loop(root, 'awaiting-run-result')
    pf.ko_run(root, TASK, 'r_new', 'k_new', [], launch_sub='ko-r8', local=False,
              exec_target={'ssh_host': 'h1', 'ko_root': '/opt/ko'})
    sec = perf_view.build(child.parent / 'ep', child)
    wf = sec['workflow']
    assert wf['present'] is False and wf['for_round'] is True and wf['run_id'] == 'r_new' and wf['kernel'] == 'k_new'
    assert wf['remote_host'] == 'h1' and re.match(r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$', wf['launched_at'])
    assert wf['combination'] == []
    tu = sec['inprogress']['open_round']['tuning']
    assert tu['state'] == 'results not copied back yet' and tu['host'] == 'h1' and tu['run_id'] == 'r_new'
    assert tu['for_round'] is True and tu['kernel'] == 'k_new'
    hp = child.parent / 'ep' / 'handoff.json'
    rounds = json.loads(hp.read_text(encoding='utf-8'))['stages'][0]['perf']['followup']['rounds']
    rounds[-1]['at'] = '2099-01-01T00:00:00Z'                      # a launch before the round opened
    pf._rewrite_rounds(child, rounds)
    sec = perf_view.build(child.parent / 'ep', child)
    assert sec['workflow']['for_round'] is False and sec['workflow']['present'] is False
    tu = sec['inprogress']['open_round']['tuning']
    assert tu['run_id'] is None and tu['for_round'] is False and tu['state'].startswith('no tuning run launched for R')
    root2 = Path(laiath_tmp.mkdtemp(prefix='perfwf-'))
    c2 = pf.build_loop(root2, 'awaiting-run-result')
    nodes = [pf.ko_base(0.5), pf.ko_node(1, ms=0.4, speedup=1.25)]
    pf.ko_run(root2, TASK, 'r_loc', 'k_loc', nodes, trace=[pf._ACC, pf._REF], launch_sub='ko-r9')
    wf = perf_view.build(c2.parent / 'ep', c2)['workflow']
    assert wf['present'] is True and wf['run_id'] == 'r_loc' and wf['kernel'] == 'k_loc' and wf['for_round'] is True
    assert wf['remote_host'] is None and wf['launched_at'] and wf['current'] is not None
    tu = perf_view.build(c2.parent / 'ep', c2)['inprogress']['open_round']['tuning']
    assert tu['state'].startswith('stage ') and ' · try ' in tu['state']


def test_wf_now_tuning_traceless():
    pf = perf_fixtures
    root = Path(laiath_tmp.mkdtemp(prefix='perfwf-'))
    child = pf.build_loop(root, 'awaiting-run-result')
    run = pf.ko_run(root, TASK, 'r_rem', 'k_rem', [], launch_sub='ko-r8',
                    exec_target={'ssh_host': 'h1', 'ko_root': '/opt/ko'})
    (run / 'agent_transcripts').mkdir()
    sec = perf_view.build(child.parent / 'ep', child)
    wf = sec['workflow']
    assert wf['present'] is False and 'not copied back' in wf['reason'] and 'h1' in wf['reason']
    assert wf['for_round'] is True
    tu = sec['inprogress']['open_round']['tuning']
    assert tu['state'] == 'results not copied back yet' and tu['host'] == 'h1'
    root2 = Path(laiath_tmp.mkdtemp(prefix='perfwf-'))
    c2 = pf.build_loop(root2, 'awaiting-run-result')
    run2 = pf.ko_run(root2, TASK, 'r_rem', 'k_rem', [], trace=[pf._ACC], launch_sub='ko-r8',
                     exec_target={'ssh_host': 'h1', 'ko_root': '/opt/ko'})
    (run2 / 'agent_transcripts').mkdir()
    sec = perf_view.build(c2.parent / 'ep', c2)
    assert sec['workflow']['present'] is True
    assert sec['inprogress']['open_round']['tuning']['state'].startswith('stage ')
    root3 = Path(laiath_tmp.mkdtemp(prefix='perfwf-'))
    c3 = pf.build_loop(root3, 'awaiting-run-result')
    run3 = pf.ko_run(root3, TASK, 'r_rem', 'k_rem', [], launch_sub='ko-r8')
    (run3 / 'agent_transcripts').mkdir()
    sec = perf_view.build(c3.parent / 'ep', c3)
    assert sec['workflow']['present'] is True
    assert sec['inprogress']['open_round']['tuning']['state'] == 'no trace yet'
    for s in (sec, perf_view.build(child.parent / 'ep', child)):
        assert not s['inprogress']['open_round']['tuning']['state'].startswith('finished: no stage')


def test_wf_now_tuning_traceless_nested():
    """FIX8: a run copied back nests as <run>/remote/<run>/; the trace-less test reads that dir."""
    pf = perf_fixtures
    root = Path(laiath_tmp.mkdtemp(prefix='perfwf-'))
    child = pf.build_loop(root, 'awaiting-run-result')
    run = pf.ko_run(root, TASK, 'r-nest', 'x', [], exec_target={'ssh_host': 'box1'}, local=False)
    nested = Path(run) / 'remote' / 'r-nest'
    for n in (pf.ko_base(0.5), pf.ko_node(1, ms=0.1, speedup=5.0)):
        pf._w(nested / 'memory' / f"node_{n['node_id']}.json", n)
    pf._w(nested / 'report.html', '<html></html>')
    sec = perf_view.build(child.parent / 'ep', child)
    wf = sec['workflow']
    assert wf['present'] is True and wf['current'] is not None
    assert sec['inprogress']['open_round']['tuning']['state'].startswith('finished:')
    root2 = Path(laiath_tmp.mkdtemp(prefix='perfwf-'))
    c2 = pf.build_loop(root2, 'awaiting-run-result')
    run2 = pf.ko_run(root2, TASK, 'r-nest', 'x', [], exec_target={'ssh_host': 'box1'}, local=False)
    (Path(run2) / 'remote' / 'r-nest').mkdir(parents=True)
    (Path(run2) / 'agent_transcripts').mkdir()
    sec = perf_view.build(c2.parent / 'ep', c2)
    assert sec['workflow']['present'] is False and 'not copied back' in sec['workflow']['reason']


def test_wf_now_tuning_finished():
    pf = perf_fixtures
    full = [pf.ko_base(0.5), pf.ko_node(1, ms=0.4, speedup=1.25)]
    cases = (dict(report=True, trace=[pf._ACC, pf._REF], want='finished: report.html'),
             dict(integration='integrated', trace=[], want='finished: integrated'),
             dict(trace=[pf._ACC, pf._REF], want=None))
    for kw in cases:
        want = kw.pop('want')
        root = Path(laiath_tmp.mkdtemp(prefix='perfwf-'))
        child = pf.build_loop(root, 'awaiting-run-result')
        pf.ko_run(root, TASK, 'r_fin', 'k_fin', full, launch_sub='ko-r9', **kw)
        state = perf_view.build(child.parent / 'ep', child)['inprogress']['open_round']['tuning']['state']
        if want:
            assert state == want, state
        else:
            assert state.startswith('stage ') and ' · try ' in state, state


def test_wf_for_round_closed():
    import json
    pf = perf_fixtures
    for local in (True, False):
        root = Path(laiath_tmp.mkdtemp(prefix='perfwf-'))
        child = pf.build_loop(root, 'awaiting-run-result')
        if local:
            pf.ko_run(root, TASK, 'r_cl', 'k_cl', [pf.ko_base(0.5), pf.ko_node(1)], trace=[pf._ACC, pf._REF],
                      launch_sub='ko-r9')
        else:
            pf.ko_run(root, TASK, 'r_cl', 'k_cl', [], launch_sub='ko-r9', local=False,
                      exec_target={'ssh_host': 'h1', 'ko_root': '/opt/ko'})
        hp = child.parent / 'ep' / 'handoff.json'
        rounds = json.loads(hp.read_text(encoding='utf-8'))['stages'][0]['perf']['followup']['rounds']
        rounds[-1]['optimize'] = 'run'
        rounds[-1]['run'] = {'state': 'integrated', 'commit': 'abc1234',
                             'after': [{'id': rounds[-1]['metric'], 'pct': 50.0}]}
        pf._rewrite_rounds(child, rounds)
        wf = perf_view.build(child.parent / 'ep', child)['workflow']
        assert wf['for_round'] is False, (local, wf)


def _ko_open(root_name='awaiting-run-result'):
    root = Path(laiath_tmp.mkdtemp(prefix='perfwf-'))
    return root, perfwf_loop(root, root_name)


def perfwf_loop(root, name):
    return perf_fixtures.build_loop(root, name)


def _sec_of(child):
    return perf_view.build(child.parent / 'ep', child)


def test_wf_ko_active_agent():
    pf = perf_fixtures
    nodes = [pf.ko_base(0.5), pf.ko_node(1, ms=0.4, speedup=1.25)]
    root, child = _ko_open()
    run = pf.ko_run(root, TASK, 'r_ag', 'k_ag', nodes, trace=[pf._ACC, pf._REF], launch_sub='ko-r9',
                    inputs=('integration_agent',))
    wf = _sec_of(child)['workflow']
    assert wf['stages']['engine'] == 'active' and [k for k, v in wf['stages'].items() if v == 'active'] == ['engine']
    assert wf['current'] == 'engine' and wf['notes']['engine'].startswith('integration since ')
    step = int(next((run / 'trace').glob('*_integration_agent_input.json')).name.split('_')[0])
    assert wf['agent']['step'] == step and wf['agent']['role'] == 'integration_agent'
    # the same input now has its output: no running agent, the evidence rule stands
    pf._w(run / 'trace' / f'{step:02d}_integration_agent_output.json',
          {'role': 'integration_agent', 'step': step, 'meta': {'status': 'integrated'}})
    wf = _sec_of(child)['workflow']
    assert wf['agent'] is None and wf['integration'] == 'integrated' and wf['stages']['engine'] == 'done'
    # an unknown role: agent set, stages unchanged
    root2, child2 = _ko_open()
    pf.ko_run(root2, TASK, 'r_ag', 'k_ag', nodes, trace=[pf._ACC, pf._REF], launch_sub='ko-r9', inputs=('odd_agent',))
    wf = _sec_of(child2)['workflow']
    assert wf['agent']['role'] == 'odd_agent' and 'active' not in wf['stages'].values() and wf['stages']['engine'] == 'pending'


def test_wf_ko_active_orphan():
    pf = perf_fixtures
    nodes = [pf.ko_base(0.5), pf.ko_node(1, ms=0.4, speedup=1.25)]
    trace = [pf._ACC, pf._REF, ('verify_agent', {}), ('verify_agent', {})]
    orphan = {'role': 'impl_agent', 'step': 2}
    # (a) an orphan input below a later output is not the running agent
    root, child = _ko_open()
    run = pf.ko_run(root, TASK, 'r_or', 'k_or', nodes, trace=trace, launch_sub='ko-r9')
    base = _sec_of(child)['workflow']
    pf._w(run / 'trace' / '02_impl_agent_input.json', orphan)
    wf = _sec_of(child)['workflow']
    assert wf['agent'] is None and base['agent'] is None
    assert wf['stages'] == base['stages'] and wf['current'] == base['current']
    # (b) a finished run: report + integrated, an orphan below and an input above every output
    root2, child2 = _ko_open()
    run2 = pf.ko_run(root2, TASK, 'r_or', 'k_or', nodes, trace=trace, report=True, integration='integrated',
                     launch_sub='ko-r9')
    pf._w(run2 / 'trace' / '02_impl_agent_input.json', orphan)
    pf._w(run2 / 'trace' / '09_verify_agent_input.json', {'role': 'verify_agent', 'step': 9})
    wf = _sec_of(child2)['workflow']
    assert wf['agent'] is None and wf['stages']['test'] != 'active' and wf['stages']['summary'] == 'done'
    # (c) integrated, no report yet, report_agent running above every output
    root3, child3 = _ko_open()
    pf.ko_run(root3, TASK, 'r_or', 'k_or', nodes, trace=trace, integration='integrated', launch_sub='ko-r9',
              inputs=('report_agent',))
    wf = _sec_of(child3)['workflow']
    assert wf['agent']['role'] == 'report_agent' and wf['stages']['summary'] == 'active'


def test_wf_ko_trace_numeric():
    pf = perf_fixtures
    root, child = _ko_open()
    run = pf.ko_run(root, TASK, 'r_nm', 'k_nm', [pf.ko_base(0.5), pf.ko_node(1)], trace=[pf._ACC, pf._REF],
                    launch_sub='ko-r9')
    for step, why in ((9, 'a'), (10, 'b')):
        pf._w(run / 'trace' / f'{step}_verify_agent_output.json',
              {'role': 'verify_agent', 'step': step, 'meta': {'loop_back': {'reason': why}}})
    assert _sec_of(child)['workflow']['loop_back'] == 'b'


def _ko_sec(nodes, meta=None, **kw):
    root, child = _ko_open()
    perf_fixtures.ko_run(root, TASK, 'r_bt', 'k_bt', nodes, trace=[perf_fixtures._ACC, perf_fixtures._REF],
                         launch_sub='ko-r9', meta=meta, **kw)
    return _sec_of(child)


def test_wf_ko_best_target():
    pf = perf_fixtures
    sup = {'ok': True, 'cases': [{'name': 'a', 'build_ok': True, 'correctness_passed': True, 'latency_ms': 0.203,
                                  'baseline_ms': 0.197, 'perf_status': 'slower_warn'}]}
    meta = {'optimization_strategy': {'target_speedup': 1.2, 'mode': 'm'}, 'support_cases': [{'name': 'a'}, {'name': 'b'}]}
    nodes = [pf.ko_base(0.5), pf.ko_node(1, speedup=1.149, support=sup), pf.ko_node(2, kept=False, speedup=1.3)]
    sec = _ko_sec(nodes, meta=meta)
    wf = sec['workflow']
    assert wf['best_speedup'] == 1.149 and wf['best_node'] == 1 and wf['target_met'] is False and wf['mode'] == 'm'
    assert wf['target_speedup'] == 1.2 and wf['finished'] is False
    assert sec['kernels']['runs'][0]['target_speedup'] == 1.2 and sec['kernels']['runs'][0]['best_speedup'] == 1.149
    nodes = [pf.ko_base(0.5), pf.ko_node(1, speedup=1.5)]
    wf = _ko_sec(nodes)['workflow']
    assert wf['target_speedup'] == 1.1 and wf['target_met'] is True and wf['mode'] is None
    wf = _ko_sec([pf.ko_base(0.5), pf.ko_node(1, kept=False)])['workflow']
    assert wf['best_speedup'] is None and wf['target_met'] is None
    wf = _ko_sec(nodes, report=True)['workflow']
    assert wf['finished'] is True and re.match(r'^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$', wf['finished_at'])


def test_wf_ko_support():
    pf = perf_fixtures
    sup = {'ok': True, 'cases': [{'name': 'a', 'build_ok': True, 'correctness_passed': True, 'latency_ms': 0.203,
                                  'baseline_ms': 0.197, 'perf_status': 'slower_warn'}]}
    meta = {'support_cases': [{'name': 'a'}, {'name': 'b'}]}
    wf = _ko_sec([pf.ko_base(0.5), pf.ko_node(1, speedup=1.149, support=sup), pf.ko_node(2, kept=False)], meta=meta)['workflow']
    s1, s2 = wf['attempts'][0]['support'], wf['attempts'][1]['support']
    assert s1['missing'] == ['b'] and s1['ok'] is True and s1['cases'][0]['status'] == 'slower_warn'
    assert s1['cases'][0]['ok'] is True
    assert s2['ok'] is None and s2['cases'] == [] and s2['missing'] == ['a', 'b']
    wf = _ko_sec([pf.ko_base(0.5), pf.ko_node(1)])['workflow']
    assert wf['attempts'][0]['support'] is None


def _att(nodes, **kw):
    return {a['node']: a for a in _ko_sec(nodes, **kw)['workflow']['attempts']}


def test_wf_ko_base():
    pf = perf_fixtures
    n1 = pf.ko_node(1, base=2)
    n1['parent_id'] = 0  # base_node_id in the design wins over parent_id
    n2 = pf.ko_node(2)  # parent_id 0 only
    n3 = pf.ko_node(3)
    n3['parent_id'] = None
    a = _att([pf.ko_base(0.5), n1, n2, n3])
    assert a[1]['base'] == 2 and a[1]['base_source'] == 'design' and a[1]['base_reason'] is None
    assert a[2]['base'] == 0 and a[2]['base_source'] == 'parent_id' and a[2]['base_reason'] is None
    assert a[3]['base'] is None and a[3]['base_source'] is None and a[3]['base_reason']


def test_wf_ko_revisit_graft_best_path():
    pf = perf_fixtures
    nodes = [pf.ko_base(0.5), pf.ko_node(1, base=0, speedup=1.4), pf.ko_node(2, base=1, kept=False, speedup=1.1),
             pf.ko_node(3, base=1, speedup=1.7),
             pf.ko_node(5, base=1, speedup=1.9, ledger={'action': 'graft_comeback', 'ledger_node_id': 2})]
    wf = _ko_sec(nodes)['workflow']
    a = {x['node']: x for x in wf['attempts']}
    assert [a[i]['best_then'] for i in (1, 2, 3, 5)] == [0, 1, 1, 3]
    assert [a[i]['revisit'] for i in (1, 2, 3, 5)] == [False, False, False, True]
    assert a[5]['graft_from'] == 2 and wf['best_path'] == [0, 1, 5]
    assert [i for i in (1, 2, 3, 5) if a[i]['on_best_path']] == [1, 5]
    nodes[4] = pf.ko_node(5, base=1, speedup=1.9, ledger={'action': 'follow_up', 'ledger_node_id': 2})
    assert _att(nodes)[5]['graft_from'] is None


def test_wf_ko_roofline():
    pf = perf_fixtures
    nodes = [pf.ko_base(0.5), pf.ko_node(1, speedup=1.5, roofline_pct=76)]
    nodes[0]['verify']['perf']['roofline_pct'] = 40
    sec = _ko_sec(nodes, roofline={'roofline_ms': 0.2, 'bound': 'memory'})
    kr = sec['workflow']['kernel_roofline']
    assert kr['present'] is True and kr['roofline_ms'] == 0.2 and kr['bound'] == 'memory'
    assert kr['baseline_pct'] == 40 and kr['best_pct'] == 76
    tu = sec['inprogress']['open_round']['tuning']
    assert tu['kernel_roofline']['present'] is True and tu['best_path'] == [0, 1] and tu['best_node'] == 1
    kr = _ko_sec(nodes)['workflow']['kernel_roofline']
    assert kr['present'] is False and kr['reason'] == 'no trace/roofline.json in the run dir'
    assert kr['baseline_pct'] == 40 and kr['best_pct'] == 76
    kr = _ko_sec(nodes, roofline={'roofline_ms': 0})['workflow']['kernel_roofline']
    assert kr['present'] is False and 'positive roofline_ms' in kr['reason']
    a = _att([pf.ko_base(0.5), pf.ko_node(1, ms=0.3)], roofline={'roofline_ms': 0.2})[1]
    assert a['roofline_pct'] is None and 'older than the per-node roofline' in a['roofline_reason']
    assert a['roofline_pct'] != 0.2 / 0.3 * 100


def test_wf_ko_guided_by():
    pf = perf_fixtures
    prof = {'bottleneck_summary': ' memory bound on weights ', 'designed_without_measurement': True}
    a = _att([pf.ko_base(0.5), pf.ko_node(1, profiling=prof), pf.ko_node(2)])
    assert a[1]['guided_by'] == 'memory bound on weights' and a[1]['unmeasured'] is True
    assert a[1]['guided_reason'] is None
    assert a[2]['guided_by'] is None and a[2]['guided_reason'] == 'no profiling_summary in the design section'


def test_wf_ko_reject_class():
    pf = perf_fixtures
    n_noise = pf.ko_node(5, kept=False, noise_bound=True)
    n_noise['verify']['noise_check'] = {'gain_pct': 1.0, 'noise_pct': 2.0}
    both = pf.ko_node(9, kept=False, support={'ok': False, 'cases': []}, passed=False)
    nodes = [pf.ko_base(0.5), pf.ko_node(1, kept=False, passed=False), pf.ko_node(2, kept=False, checked=False),
             pf.ko_node(3, kept=False, support={'ok': False, 'cases': []}), pf.ko_node(4, kept=False, boundary=['x']),
             n_noise, pf.ko_node(6, kept=False, over_base=0.86), pf.ko_node(7, kept=False), pf.ko_node(8),
             both, pf.ko_node(10, kept=False, over_base=0.0, speedup=0.0)]
    a = _att(nodes)
    assert (a[1]['reject_class'], a[1]['reject_detail']) == ('correctness', 'correctness failed')
    assert a[2]['reject_class'] == 'correctness' and 'no runnable build' in a[2]['reject_detail']
    assert a[3]['reject_class'] == 'support' and a[4]['reject_class'] == 'support' and 'x' in a[4]['reject_detail']
    assert a[5]['reject_class'] == 'noise_bound' and '2 x noise 2 %' in a[5]['reject_detail']
    assert (a[6]['reject_class'], a[6]['reject_detail']) == ('slower', '0.86x vs base')
    assert a[7]['reject_class'] is None and a[7]['reject_reason']
    assert a[9]['reject_class'] == 'correctness'
    assert (a[10]['reject_class'], a[10]['reject_detail']) == ('slower', '0.00x vs base') and a[10]['reject_reason'] is None
    assert a[8]['reject_class'] is None and a[8]['reject_detail'] is None and a[8]['reject_reason'] is None


def test_wf_now_tuning_ko():
    pf = perf_fixtures
    nodes = [pf.ko_base(0.5)] + [pf.ko_node(i, speedup=1.0 + i / 10) for i in range(1, 8)]
    tu = _ko_sec(nodes)['inprogress']['open_round']['tuning']
    assert tu['agent'] is None and tu['best_speedup'] == 1.7 and tu['target_speedup'] == 1.1
    assert len(tu['attempts']) == 7 and 'attempts_more' not in tu and tu['attempts'][-1]['node'] == 7 and tu['attempts'][0]['node'] == 1
    root, child = _ko_open()
    pf.ko_run(root, TASK, 'r_ab', 'k_ab', [], launch_sub='ko-r9', local=False,
              exec_target={'ssh_host': 'h1', 'ko_root': '/opt/ko'})
    tu = _sec_of(child)['inprogress']['open_round']['tuning']
    assert 'best_speedup' not in tu and tu['state'] == 'results not copied back yet'


def test_wf_launch_args_suffix_located():
    import os
    pf = perf_fixtures
    root = Path(laiath_tmp.mkdtemp(prefix='perfwf-'))
    child = pf.build_loop(root, 'awaiting-run-result')
    pf.ko_run(root, TASK, 'r_sfx', 'k_sfx', [pf.ko_base(0.5), pf.ko_node(1, ms=0.4, speedup=1.25)], trace=[pf._ACC, pf._REF])
    tmp = root / '.laiath' / 'tmp' / TASK
    os.replace(tmp / 'kernel_optimizer_launch_args.json', tmp / 'kernel_optimizer_launch_args_r2.json')
    loc, why = perf_view._ko_locate(Path(TASK), root)
    assert loc is not None, why
    assert loc['launch'].name == 'kernel_optimizer_launch_args_r2.json' and loc['run_id'] == 'r_sfx'


def test_task_dir_without_projects_dir_warns():
    """A perf child passed as `--task-dir` with no `--projects-dir` is not bound (local mode only): the snapshot says
    so in its warnings instead of an empty perf section with no reason; an empty projects dir binds it."""
    from argparse import Namespace
    import collect
    root = Path(laiath_tmp.mkdtemp(prefix='perfwf-'))
    child = perf_fixtures.build_loop(root, 'awaiting-run-result')
    base = dict(home=None, laiath=None, artifacts=None, dump=None, work=None, path_map=None, now=None,
                session_id=None, task_dir=str(child))
    ctx = collect.load_ctx(Namespace(projects_dir=None, **base))
    assert ctx.task_dir is None
    assert any(w.startswith('--task-dir ignored without --projects-dir') for w in ctx.warnings), ctx.warnings
    assert collect.perf_section(ctx)['present'] is False
    pdir = root / 'projects'
    pdir.mkdir()
    ctx = collect.load_ctx(Namespace(projects_dir=str(pdir), **base))
    assert ctx.task_dir == child
    assert not any(w.startswith('--task-dir ignored') for w in ctx.warnings)
    assert collect.perf_section(ctx)['present'] is True


def test_wf_ko_verdict():
    pf = perf_fixtures
    nodes = [pf.ko_base(0.5), pf.ko_node(1, base=0, speedup=1.4, over_base=1.4),
             pf.ko_node(2, base=1, kept=False, speedup=0.9, over_base=0.86),
             pf.ko_node(3, base=1, speedup=1.7, over_base=1.21),
             pf.ko_node(4, base=1, speedup=1.3, over_base=1.2),
             pf.ko_node(5, base=1, speedup=1.2),
             pf.ko_node(6, stage='impl')]
    a = _att(nodes)
    assert (a[1]['verdict'], a[1]['verdict_text']) == ('new_best', 'new best')
    assert (a[2]['verdict'], a[2]['verdict_text']) == ('rejected', 'rejected: slower')
    assert a[3]['verdict'] == 'new_best'
    assert (a[4]['verdict'], a[4]['verdict_text']) == ('kept_not_best', 'faster than base #1, best is still #3')
    assert (a[5]['verdict'], a[5]['verdict_text']) == ('kept_not_best', 'kept, best is still #3')
    assert a[6]['verdict'] is None and a[6]['verdict_text'] is None
    assert a[6]['verdict_reason'] == 'not tested (no verify section)'
    assert a[4]['over_base'] == 1.2 and a[5]['over_base'] is None
    assert all(k in x for x in a.values() for k in ('verdict', 'verdict_text', 'verdict_reason'))
    n7 = pf.ko_node(7, base=0, kept=False)
    assert _att([pf.ko_base(0.5), n7])[7]['verdict_text'] == 'rejected'
    n8 = pf.ko_node(8, base=0)
    del n8['verify']['perf']['speedup_over_baseline']
    assert _att([pf.ko_base(0.5), n8])[8]['verdict_reason'] == 'no speedup in the verify section'


def test_wf_ko_roofline_basis():
    kr = _sec('wf-kv-moe-mem')['workflow']['kernel_roofline']
    assert kr['floor_label'] == 'trace/roofline.json floor' and kr['roofline_ms'] == 0.3236
    assert kr['best_note'].startswith('roofline_pct uses bytes actually read')
    assert kr['floor_above_baseline'] is True and 'is above the measured baseline 0.174 ms' in kr['floor_note']
    assert kr['best_pct'] == 78.2 and kr['baseline_pct'] is None  # as written, never recomputed
    a = _att([perf_fixtures.ko_base(0.5), perf_fixtures.ko_node(1, note='n1')], roofline={'roofline_ms': 0.2})
    assert a[1]['roofline_note'] == 'n1' and a[1]['roofline_basis'] is None
    nodes = [perf_fixtures.ko_base(0.5), perf_fixtures.ko_node(1)]
    kr = _ko_sec(nodes, roofline={'roofline_ms': 0.2})['workflow']['kernel_roofline']
    assert kr['floor_above_baseline'] is False and kr['floor_note'] is None and kr['best_note'] is None
    nodes[0]['verify']['perf'].pop('optimized_ms')
    kr = _ko_sec(nodes, roofline={'roofline_ms': 0.2})['workflow']['kernel_roofline']
    assert kr['floor_above_baseline'] is None and kr['floor_note'] is None
    kr = _ko_sec(nodes)['workflow']['kernel_roofline']
    assert kr['floor_label'] is None and kr['floor_above_baseline'] is None


def test_wf_ko_kernel_view_classes():
    for name, classes, src in (('wf-kv-compute', ['compute', 'moe'], 'kernel.op_kind'),
                               ('wf-kv-moe-mem', ['memory', 'moe'], 'kernel.op_kind')):
        kv = _sec(name)['workflow']['kernel_view']
        assert kv['present'] is True and kv['classes'] == classes, (name, kv['classes'])
        assert kv['class_source']['moe'] == src and kv['class_reason'] is None
    kv = _sec('wf-kv-fused')['workflow']['kernel_view']
    assert kv['classes'] == ['memory', 'fused']
    assert kv['class_source']['fused'] in ('kernel.stages', 'kernel.fusion_scope')
    assert kv['kernel']['name'] == 'decoder_layer_mono' and kv['roof']['ridge_point'] == 70
    assert kv['peaks']['xmx_tflops'] == 170.4 and kv['peaks']['source'] == 'trace/hw_numbers.json'
    fu = kv['fused']
    assert fu['gap_ms'] == 0.15 and fu['base_kernels_per_call'] == 9 and fu['best_kernels_per_call'] == 3
    assert [s['name'] for s in fu['stages']] == ['qkv', 'attn', 'moe'] and fu['compliant'] is True
    # name-token fallback, no op_kind
    nodes = [perf_fixtures.ko_base(0.5), perf_fixtures.ko_node(1)]
    kv = _ko_sec(nodes, roofline={'roofline_ms': 0.2, 'bound': 'memory'},
                 trace_meta={'kernel': {'name': 'x_moe_y'}})['workflow']['kernel_view']
    assert kv['classes'] == ['memory', 'moe'] and kv['class_source']['moe'] == 'kernel.name'
    # no bound in roofline.json
    kv = _ko_sec(nodes, roofline={'roofline_ms': 0.2})['workflow']['kernel_view']
    assert kv['classes'] == [] and kv['class_reason'] == 'no bound in trace/roofline.json'
    # the kernel section can come from the input contract meta
    kv = _ko_sec(nodes, meta={'kernel': {'name': 'k', 'op_kind': 'moe'}})['workflow']['kernel_view']
    assert kv['classes'] == ['moe'] and kv['kernel']['source'] == 'input contract meta'
    # trace/contract_meta.json (no trace/meta.json) wins over the launch input contract
    kv = _ko_sec(nodes, meta={'kernel': {'name': 'k', 'op_kind': 'gemm'}},
                 contract_meta={'kernel': {'name': 'k2', 'op_kind': 'moe'}})['workflow']['kernel_view']
    assert kv['classes'] == ['moe'] and kv['kernel']['source'] == 'trace/contract_meta.json'


def test_wf_ko_kernel_view_absent():
    kv = _sec('wf-kv-fused')['workflow']['kernel_view']
    assert kv['hw']['status'] == 'unavailable' and kv['hw']['stalls'] is None
    assert kv['hw']['absent_reason'] == 'hw_profile_status unavailable: no profiler on the box'
    assert kv['memory']['dram_bw_pct_of_peak'] == 55 and 'dram_gbs_reason' in kv['memory']
    assert 'launch_gaps_reason' in kv['fused']
    kv = _sec('wf-kv-moe-mem')['workflow']['kernel_view']
    assert kv['hw']['absent_reason'] == 'no hw_profile and no hw_profile_status on node #1'
    assert kv['moe']['expert_reason'].startswith('the run writes no per-expert load')
    kv = _sec('wf-kv-compute')['workflow']['kernel_view']
    assert kv['compute']['achieved_reason'].startswith('the run writes no achieved TFLOP/s')
    assert kv['compute']['xmx_active_pct'] == 61 and kv['compute']['dpas_count'] == 512
    assert kv['hw']['absent_reason'] is None and kv['hw']['stalls']['sbid_pct'] == 30.0
    assert kv['hw']['xve']['occupancy_pct'] == 85

    def keys(d):
        for k, v in d.items():
            yield k
            if isinstance(v, dict):
                yield from keys(v)
    assert not [k for k in keys(kv) if k in ('tflops', 'achieved', 'achieved_tflops', 'achieved_gbs')]
    root, child = _ko_open()
    perf_fixtures.ko_run(root, TASK, 'r_none', 'k_none', [], launch_sub='ko-r9')
    kv = _sec_of(child)['workflow']['kernel_view']
    assert kv['present'] is False and kv['reason']


def test_wf_ko_kernels_every_run():
    runs = _sec('wf-multi-round')['kernels']['runs']
    assert len(runs) == 4
    for r in runs:
        for k in ('best_node', 'best_path', 'kernel_roofline', 'kernel_view'):
            assert k in r, (r['run_id'], k)
        for a in r['attempts']:
            assert all(k in a for k in ('verdict', 'verdict_text', 'verdict_reason', 'over_base', 'base', 'revisit'))
    by = {r['kernel']: r for r in runs}
    assert by['sdp_prefill_cascade']['best_node'] == 1 and by['sdp_prefill_cascade']['best_path'] == [0, 1]
    assert by['moe_grouped_gemm_up']['best_node'] is None and by['moe_grouped_gemm_up']['best_path'] == []
    assert by['sdp_decode_paged']['attempts'][1]['verdict'] == 'new_best'


def _wf_launch_repo(tmp_path, launches):
    """launches = [(subdir, run_id, kernel, copy: bool, remote: bool)] under the task's scratch; -> task dir."""
    import json
    root = tmp_path / 'repo'
    td = root / '.laiath' / 'tasks' / 'tsk'
    td.mkdir(parents=True)
    for sub, rid, kname, copy, remote in launches:
        d = td / 'scratch' / sub
        d.mkdir(parents=True)
        args = {'run_id': rid, 'workflow_dir': str(root / 'elsewhere'),
                'input_contract': {'kernel': {'name': kname, 'combination': 'fixed'}, 'meta': {}}}
        if remote:
            args['exec_target'] = {'ssh_host': 'box1', 'ko_root': '/opt/ko'}
        (d / 'kernel_optimizer_launch_args.json').write_text(json.dumps({'args': args}), encoding='utf-8')
        if copy:
            run = d / 'run' / rid
            (run / 'memory').mkdir(parents=True)
            (run / 'trace').mkdir()
            (run / 'memory' / 'node_0.json').write_text(json.dumps(perf_fixtures.ko_base(0.5)), encoding='utf-8')
            (run / 'memory' / 'node_1.json').write_text(
                json.dumps(perf_fixtures.ko_node(1, ms=0.4, speedup=1.25)), encoding='utf-8')
            (run / 'trace' / 'roofline.json').write_text(
                json.dumps({'roofline_ms': 0.2, 'bound': 'memory'}), encoding='utf-8')
    return td


def test_wf_ko_local_copy_run(tmp_path):
    td = _wf_launch_repo(tmp_path, [('ko-r1', 'r-copy', 'k_copy', True, True)])
    wf, k = perf_view._ko_runs(td, [], [])
    assert wf['present'] is True and wf['kernel_roofline']['present'] is True
    loc, _ = perf_view._ko_locate(td, td.parents[2])
    assert loc['local_copy'] is not None and loc['local_copy'].name == 'r-copy'
    assert k['present'] is True and k['runs'][0]['run_id'] == 'r-copy'
    td2 = _wf_launch_repo(tmp_path / 'b', [('ko-r1', 'r-copy', 'k_copy', False, True)])
    wf2, _ = perf_view._ko_runs(td2, [], [])
    assert wf2['present'] is False and 'ko_exec.sh get' in wf2['reason']


def test_wf_ko_kernels_lists_every_launch(tmp_path):
    import os
    td = _wf_launch_repo(tmp_path, [('ko-r1', 'r-old', 'k_old', True, True),
                                    ('ko-r2', 'r-new', 'k_new', False, True)])
    old = td / 'scratch' / 'ko-r1' / 'kernel_optimizer_launch_args.json'
    new = td / 'scratch' / 'ko-r2' / 'kernel_optimizer_launch_args.json'
    os.utime(old, (1000, 1000))
    os.utime(new, (2000, 2000))
    wf, k = perf_view._ko_runs(td, [], [])
    assert wf['present'] is False and 'ko_exec.sh get' in wf['reason']
    assert k['present'] is True
    r = k['runs'][0]
    assert r['run_id'] == 'r-old' and r['kernel'] == 'k_old'
    assert r['kernel_view'] and r['kernel_roofline']['present'] is True


def test_wf_ko_local_copy_rejects(tmp_path):
    td = _wf_launch_repo(tmp_path, [('ko-r1', '..', 'k_dots', False, True)])
    wf, k = perf_view._ko_runs(td, [], [])
    assert wf['present'] is False and wf['reason']
    assert not k.get('runs')
    td2 = _wf_launch_repo(tmp_path / 'b', [('ko-r1', 'r-empty', 'k_empty', False, True)])
    (td2 / 'scratch' / 'ko-r1' / 'run' / 'r-empty' / 'memory').mkdir(parents=True)
    wf2, k2 = perf_view._ko_runs(td2, [], [])
    assert wf2['present'] is False and 'ko_exec.sh get' in wf2['reason']
    assert not k2.get('runs')


def test_wf_ko_agents():
    pf = perf_fixtures
    nodes = [pf.ko_base(0.5), pf.ko_node(1)]
    root, child = _ko_open()
    pf.ko_run(root, TASK, 'r_ag4', 'k_ag4', nodes, trace=[pf._ACC, pf._REF, ('design_agent', {})],
              launch_sub='ko-r9', inputs=('impl_agent',))
    ag = {a['role']: a for a in _sec_of(child)['workflow']['agents']}
    assert list(ag) == ['director', 'benchmark', 'design', 'impl', 'verify', 'integration']
    assert [ag[r]['state'] for r in ag] == ['done', 'done', 'done', 'active', 'not_run', 'not_run']
    assert ag['design']['outputs'] == 1 and ag['design']['last_step'] == 2 and ag['design']['reason'] is None
    assert ag['impl']['outputs'] == 0 and ag['impl']['last_step'] == 3 and ag['impl']['label'] == 'Impl'
    assert ag['verify']['reason'] == 'no trace file for this role'
    # no trace dir at all
    root2, child2 = _ko_open()
    pf.ko_run(root2, TASK, 'r_ag5', 'k_ag5', [], launch_sub='ko-r9')
    rows = _sec_of(child2)['workflow']['agents']
    assert [a['state'] for a in rows] == ['not_run'] * 6
    assert {a['reason'] for a in rows} == {'no trace/ directory in the run'}


def test_wf_ko_agent_at_nodes():
    """Each agents row lists, per output file in trace step order, the file's trace step and the node it names (null when none)."""
    ag = {a['role']: a for a in _sec('wf-r4-compute')['workflow']['agents']}
    for a in ag.values():
        assert len(a['at_nodes']) == a['outputs'] == len(a['at_steps'])
        assert a['at_steps'] == sorted(a['at_steps'])
    assert ag['design']['at_nodes'] == [1, 2, 3, 4] and ag['design']['at_steps'] == [22, 24, 26, 28]
    # a node id under `output.node_id` counts as well
    assert ag['verify']['at_nodes'] == [1, 2, 3, 4]
    assert ag['impl']['at_nodes'] == [1] and ag['impl']['at_steps'] == [20]
    assert ag['director']['at_nodes'] == [None] and ag['integration']['at_nodes'] == [None]
    assert ag['integration']['at_steps'] == [30]
    # a run whose outputs carry no node id: every entry is null
    pf = perf_fixtures
    root, child = _ko_open()
    pf.ko_run(root, TASK, 'r_ag6', 'k_ag6', [pf.ko_base(0.5), pf.ko_node(1)], trace=[pf._ACC, pf._REF, ('design_agent', {})],
              launch_sub='ko-r9')
    rows = {a['role']: a for a in _sec_of(child)['workflow']['agents']}
    assert rows['design']['at_nodes'] == [None] and rows['design']['at_steps'] == [2]
    assert rows['verify']['at_nodes'] == [] and rows['verify']['at_steps'] == []


def test_wf_ko_impl_tries_sources():
    pf = perf_fixtures
    nodes = [pf.ko_base(0.5), pf.ko_node(1),
             pf.ko_node(2, impl={'internal_attempts_used': 2}), pf.ko_node(3, impl={'attempts': 4}),
             pf.ko_node(4, impl={}), pf.ko_node(5, impl={}), pf.ko_node(6, impl={})]
    raw = {'16_impl_agent_output.json': {'role': 'impl_agent', 'node_id': 4, 'build': {'attempts': 3}},
           '17_impl_agent_output.json': {'role': 'impl_agent', 'output': {'node_id': 5, 'internal_attempts_used': 2}}}
    a = _att(nodes, raw_trace=raw)
    assert (a[1]['impl_tries'], a[1]['impl_tries_source']) == (1, 'node impl.build_attempts')
    assert (a[2]['impl_tries'], a[2]['impl_tries_source']) == (2, 'node impl.internal_attempts_used')
    assert (a[3]['impl_tries'], a[3]['impl_tries_source']) == (4, 'node impl.attempts')
    assert (a[4]['impl_tries'], a[4]['impl_tries_source']) == (3, 'trace 16_impl_agent_output build.attempts')
    assert (a[5]['impl_tries'], a[5]['impl_tries_source']) == (
        2, 'trace 17_impl_agent_output output.internal_attempts_used')
    assert a[6]['impl_tries'] is None and a[6]['impl_tries_source'] is None
    assert a[6]['impl_tries_reason'] == 'no impl tries in the node or its impl trace output'
    assert a[1]['impl_tries_reason'] is None
    assert a[1]['impl_tries_cap'] is None and a[1]['impl_tries_cap_reason'] == 'input contract carries no lite_mode'
    assert _att(nodes, trace_meta={'lite_mode': True})[1]['impl_tries_cap'] == 10
    assert _att(nodes, trace_meta={'lite_mode': False})[1]['impl_tries_cap'] == 40


def test_wf_ko_best_curve():
    pf = perf_fixtures
    nodes = [pf.ko_base(0.5), pf.ko_node(1, speedup=1.2), pf.ko_node(2, speedup=1.2),
             pf.ko_node(3, kept=False, speedup=1.5), pf.ko_node(4, speedup=1.4), pf.ko_node(5, speedup=None)]
    cur = _ko_sec(nodes)['workflow']['best_curve']
    assert [c['node'] for c in cur] == [1, 2, 3, 4, 5]
    assert [c['best'] for c in cur] == [1.2, 1.2, 1.2, 1.4, 1.4]
    assert [c['speedup'] for c in cur] == [1.2, 1.2, 1.5, 1.4, None]
    assert [c['kept'] for c in cur] == [True, True, False, True, True]
    assert _ko_sec([pf.ko_base(0.5)])['workflow']['best_curve'] == []


def test_wf_ko_trust():
    pf = perf_fixtures
    nodes = [pf.ko_base(0.5), pf.ko_node(1, perf_warmup=20, perf_iters=800,
                                         noise_check={'pairs': 5, 'gain_pct': 3.0, 'noise_pct': 1.0})]
    cache = {'l3_flush': True, 'shared_inputs': [{'name': 'a', 'status': 'cold'},
                                                 {'name': 'b', 'status': 'warm_justified'}],
             'counter_check': 'ok', 'cache_lint_ok': True}
    raw = {'05_benchmark_agent_output.json': {'role': 'benchmark_agent', 'meta': {'perf': {'cache_state': cache}}}}
    tr = _ko_sec(nodes, hw_numbers={'nominal_clock_mhz': 2100, 'measured_clock_mhz': 2500},
                 timing={'warmup': 20, 'iterations': 800}, raw_trace=raw)['workflow']['trust']
    assert tr['clock']['value'] == {'nominal_mhz': 2100, 'measured_mhz': 2500, 'equal': False}
    assert tr['clock']['reason'] is None and tr['clock']['source'] == 'trace/hw_numbers.json'
    assert tr['timing']['value'] == {'warmup': 20, 'iterations': 800}
    assert tr['best_perf']['value'] == {'warmup': 20, 'iters': 800}
    assert tr['cache']['value'] == {'l3_flush': True,
                                    'shared_inputs': {'count': 2, 'status': ['cold', 'warm_justified']},
                                    'counter_check': 'ok', 'cache_lint_ok': True}
    assert tr['noise']['value'] == {'pairs': 5, 'gain_pct': 3.0, 'noise_pct': 1.0}
    bare = _ko_sec([pf.ko_base(0.5), pf.ko_node(1)])['workflow']['trust']
    assert {k: v['value'] for k, v in bare.items()} == dict.fromkeys(('clock', 'timing', 'best_perf', 'cache', 'noise'))
    assert bare['clock']['reason'] == 'no clock in trace/hw_numbers.json'
    assert bare['timing']['reason'] == 'no memory/timing_convention.json'
    assert bare['best_perf']['reason'] == 'best node verify.perf has no warmup/iters'
    assert bare['cache']['reason'] == 'benchmark output has no perf.cache_state'
    assert bare['noise']['reason'] == 'best node has no verify.noise_check'


def test_wf_ko_contract_output_cards():
    pf = perf_fixtures
    nodes = [pf.ko_base(0.5), pf.ko_node(1)]
    tm = {'tolerance': {'metric': 'rel', 'value': 0.01}, 'budget': {'attempts': 5},
          'kernel': {'name': 'k', 'fusion_scope': 'mega'}, 'support_cases': [{'name': 's1'}], 'lite_mode': True}
    cm = {'tolerance': {'metric': 'abs', 'value': 9}}
    cc = _ko_sec(nodes, trace_meta=tm, contract_meta=cm)['workflow']['contract_card']
    assert cc['present'] is True and cc['source'] == 'meta.json' and cc['tolerance']['value'] == 0.01
    assert cc['budget'] == {'attempts': 5} and cc['fusion_scope'] == 'mega' and cc['support'] == ['s1']
    assert cc['lite_mode'] is True and cc['tolerance_reason'] is None
    cc = _ko_sec(nodes, contract_meta=cm)['workflow']['contract_card']
    assert cc['source'] == 'contract_meta.json' and cc['tolerance']['value'] == 9
    assert cc['fusion_scope'] is None and cc['fusion_scope_reason'] == 'not in contract_meta.json'
    cc = _ko_sec(nodes)['workflow']['contract_card']
    assert cc['present'] is False and cc['reason'] == 'no input contract meta in the run'
    full = {'role': 'integration_agent', 'meta': {
        'status': 'integrated', 'ran': True, 'bench_available': True,
        'pipeline': {'applied': True, 'commit': {'sha': 'abc', 'branch': 'b', 'files_changed': ['a', 'b']}}}}
    oc = _ko_sec(nodes, raw_trace={'09_integration_agent_output.json': full})['workflow']['output_card']
    assert oc['present'] is True and oc['status'] == 'integrated' and oc['status_reason'] is None
    assert oc['applied'] is True and oc['commit'] == {'sha': 'abc', 'branch': 'b', 'files_changed': 2}
    assert oc['ran'] is True and oc['bench_available'] is True
    bare = {'role': 'integration_agent', 'ran': False, 'description': 'integration did not run'}
    oc = _ko_sec(nodes, raw_trace={'09_integration_agent_output.json': bare})['workflow']['output_card']
    assert oc['status'] is None and oc['status_reason'] == 'integration output has no status'
    assert oc['ran'] is False and oc['description'] == 'integration did not run'
    oc = _ko_sec(nodes)['workflow']['output_card']
    assert oc['present'] is False and oc['reason'] == 'no integration_agent output in trace/'


def test_wf_ko_sweep_best_config_id():
    pf = perf_fixtures
    base = {'WG_M': 128, 'WG_N': 256, 'TM': 32, 'TN': 64, 'K_BLK': 32, 'SMALL_M_TILE': 8, 'SMALL_M_MAX': 32,
            'SMALL_WG_N': 128, 'SMALL_TN': 16, 'GRF_MODE': 'double'}

    def cfg(**kw):
        return dict(base, **kw)

    def cell(cid, config, ms, grf=None):
        return {'config_id': cid, 'config': config, 'grf': grf, 'build_ok': True, 'correctness_passed': True,
                'optimized_ms': ms}
    cells = [cell('c4', cfg(WG_M=256, WG_N=128), 0.339617), cell('c5', cfg(), 0.282943),
             cell('c10', cfg(WG_N=128), 0.287313)]

    def best(cs, bc):
        a = _att([pf.ko_base(0.5), pf.ko_node(1, node_type='sweep', sweep_results=cs, best_config=bc)])
        return [c['best'] for c in a[1]['sweep']['cells']], a[1]['sweep']['best_config']
    flags, bcfg = best(cells, dict(cfg(), config_id='c5'))  # (a) the id matches
    assert flags == [False, True, False] and bcfg['config_id'] == 'c5'
    assert best(cells, dict(cfg(), config_id='c9'))[0] == [False, False, False]  # (b) the id decides
    nocell = [dict(c, config_id=None) for c in cells]
    assert best(nocell, dict(cfg(), config_id='c5'))[0] == [False, True, False]  # (c) stripped compare
    r8 = [cell(None, {'FBT': 8}, 0.2, grf='double'), cell(None, {'FBT': 16}, 0.3, grf='double')]
    assert best(r8, {'FBT': 8})[0] == [True, False]  # (d) best_config names no grf
    merged = {'MERGE': 1, 'FB_ORDER': 0, 'PERSIST_THREADS': 2048, 'FBT': 8}
    deltas = [cell(None, {'MERGE': 1}, 0.2), cell(None, {'FBT': 16}, 0.3)]
    assert best(deltas, merged)[0] == [False, False]  # (e) no partial match


def test_wf_ko_sweep_hw_kpc():
    pf = perf_fixtures

    def cell(x, ms):
        return {'config': {'XPF': x}, 'grf': 'double', 'build_ok': True, 'correctness_passed': True,
                'optimized_ms': ms}
    cells = [cell(1, 0.4), cell(2, 0.3), cell(3, 0.35)]
    b0 = pf.ko_base(0.5)
    b0['verify']['hw_profile'] = {'stalls': {'sbid_pct': 10.0, 'barrier_pct': 5.0}, 'xve': {'active_pct': 50.0}}
    fusion = {'kernels_per_call': 3, 'max_kernels_per_call': 4, 'compliant': True}
    nodes = [b0,
             pf.ko_node(1, node_type='sweep', sweep_results=cells, best_config={'XPF': 2}),
             pf.ko_node(2, node_type='sweep', sweep_results=cells, best_config={}),
             pf.ko_node(3, node_type='sweep'),
             pf.ko_node(4, hw_profile={'stalls': {'sbid_pct': 30.0, 'barrier_pct': 4.0}, 'xve': {'active_pct': 60.0}},
                        fusion=fusion),
             pf.ko_node(5, hw_status='unavailable', hw_reason='no profiler')]
    a = _att(nodes)
    assert [c['best'] for c in a[1]['sweep']['cells']] == [False, True, False]
    assert a[1]['node_type'] == 'sweep' and a[1]['sweep']['cells'][1]['optimized_ms'] == 0.3
    assert a[1]['sweep']['best_config'] == {'XPF': 2} and a[1]['sweep_reason'] is None
    assert not any(c['best'] for c in a[2]['sweep']['cells'])
    assert a[3]['sweep'] is None and a[3]['sweep_reason'] == 'sweep node has no verify.sweep_results'
    assert a[4]['node_type'] == 'fixed' and a[4]['sweep'] is None and a[4]['sweep_reason'] == 'not a sweep node'
    assert a[4]['hw']['hot_stall'] == 'sbid_pct'
    assert a[4]['hw']['delta_to_base'] == {'sbid_pct': 20.0, 'barrier_pct': -1.0, 'active_pct': 10.0}
    assert a[5]['hw']['status'] == 'unavailable' and a[5]['hw']['hot_stall'] is None
    assert a[5]['hw']['absent_reason'] == 'hw_profile_status unavailable: no profiler'
    assert a[5]['hw']['delta_to_base'] == {}
    assert (a[4]['kernels_per_call'], a[4]['max_kernels_per_call'], a[4]['kpc_compliant']) == (3, 4, True)
    assert a[4]['kpc_reason'] is None
    assert a[5]['kernels_per_call'] is None and a[5]['kpc_reason'] == 'no verify.fusion_check in the node'
    assert a[4]['optimized_ms'] == 0.3 and a[4]['base_ms'] == 0.5


def test_wf_ko_r4_keys_per_run():
    sec = _sec('wf-multi-round')
    keys = ('agents', 'best_curve', 'trust', 'contract_card', 'output_card')
    assert all(k in sec['workflow'] for k in keys)
    runs = sec['kernels']['runs']
    assert runs
    for r in runs:
        assert all(k in r for k in keys), r['run_id']
        for a in r['attempts']:
            assert all(k in a for k in ('impl_tries', 'sweep', 'hw', 'kernels_per_call', 'optimized_ms', 'base_ms'))


def _r5_attempts(name):
    wf = _sec(name)['workflow']
    return {a['node']: a for a in wf['attempts']}


def test_wf_ko_r8_config():
    """The attempt carries its best_config as a dict (without config_id) so the page can diff it against the base."""
    pf = perf_fixtures
    a = _att([pf.ko_base(0.5), pf.ko_node(1, best_config={'a': 1, 'b': 2, 'config_id': 'c'}), pf.ko_node(2)])
    assert a[1]['config'] == {'a': 1, 'b': 2}, a[1]['config']
    assert a[2]['config'] is None
    assert any(f['label'] == 'config' for f in a[2]['facts_absent'])


def test_wf_ko_r5_facts():
    att = _r5_attempts('wf-r4-compute')
    a1 = att[1]
    got = [(f['label'], f['value'], f['source']) for f in a1['facts']]
    assert got == [
        ('GRF', 'double', 'verify.perf.grf_mode'),
        ('tunables', 'XPF', 'design.tunable_params[].name'),
        ('phase', 'mid', 'design.search_phase'),
        ('clock MHz', 2100, 'verify.perf.act_freq_mhz'),
        ('warmup / iters', '20 / 800', 'verify.perf.warmup and verify.perf.iters'),
        ('config', 'XPF=2 WG_M=256 TM=32', 'verify.best_config')], got
    absent = {f['label']: f['reason'] for f in a1['facts_absent']}
    assert absent['grid'] == 'no design.grid_geometry_change on node #1'
    assert absent['power'] == 'no verify.perf.power_state on node #1'
    assert absent['GRF spill'] == 'no impl.grf_spill on node #1'
    assert len(a1['facts']) + len(absent) == 9
    a2 = att[2]
    assert [f['label'] for f in a2['facts']] == ['phase']
    assert dict((f['label'], f['reason']) for f in a2['facts_absent'])['GRF'] == 'no verify.perf.grf_mode on node #2'
    # a design-only node lists the verify labels with the no-verify reason
    n = {'node_id': 7, 'design': {'search_phase': 'early'}}
    facts, absent = perf_view._ko_facts(n, n['design'], {}, {})
    assert [f['label'] for f in facts] == ['phase']
    nov = {f['label']: f['reason'] for f in absent}
    for lab in ('GRF', 'clock MHz', 'power', 'warmup / iters', 'config'):
        assert nov[lab] == 'node #7 has no verify section', lab


def test_wf_ko_r5_asm():
    att = _r5_attempts('wf-r4-compute')
    hw1, hw2 = att[1]['hw'], att[2]['hw']
    assert hw1['asm'] == dict(dpas_count=160, send_count=163, mov_count=685, spill_fill=False, kernels=[], notes=None)
    assert hw1['asm_reason'] is None
    assert hw1['stalls_note'] == 'sampled on one launch'
    assert hw2['asm'] is None and hw2['asm_reason'] == 'no hw_profile.asm on node #2'
    assert hw2['stalls_note'] is None
    for name in ('wf-r4-compute', 'wf-r4-memory', 'wf-r4-fused', 'wf-r4-moe'):
        for a in _r5_attempts(name).values():
            assert 'status' in a['hw'] and 'asm_reason' in a['hw'], (name, a['node'])
    assert att[1]['hw']['status'] is None and att[2]['hw']['absent_reason'] == 'no hw_profile and no hw_profile_status on node #2'


def test_wf_ko_budget_written():
    """`budget_written` is the number the run wrote in the design input that produced the next node; nothing is computed."""
    wf = _sec('wf-r4-compute')['workflow']
    by = {a['node']: a for a in wf['attempts']}
    # base: 0; node 1: 1; node 2: the `a` of the string `2/5`; node 3: its input has no budget_used; node 4: no next design output
    assert wf['base_step']['budget_written'] == 0 and wf['base_step']['budget_written_src'] == '22_design_agent_input.json'
    assert by[1]['budget_written'] == 1 and by[1]['budget_written_src'] == '24_design_agent_input.json'
    assert by[2]['budget_written'] == 2.0 and by[2]['budget_written_src'] == '26_design_agent_input.json'
    assert by[3]['budget_written'] is None and by[3]['budget_written_src'] is None
    assert by[3]['budget_written_reason'] == 'design input 28_design_agent_input.json has no budget_used'
    assert by[4]['budget_written'] is None
    assert by[4]['budget_written_reason'] == "the run writes budget_used only in the next node's design input; none after node 4"
    assert all(a['budget_written_reason'] is None for a in (by[1], by[2]))
    # the derived key is unchanged and the key reaches the kernels runs row
    assert by[4]['budget_used'] == wf['budget_used']
    assert _sec('wf-r4-compute')['kernels']['runs'][0]['base_step'] == wf['base_step']
    # a run with no design input file says so
    a = _att([perf_fixtures.ko_base(0.5), perf_fixtures.ko_node(1)])
    assert a[1]['budget_written'] is None and a[1]['budget_written_reason']


def test_wf_ko_correct_key():
    pf = perf_fixtures
    a = _att([pf.ko_base(0.5), pf.ko_node(1), pf.ko_node(2, kept=False, passed=False), pf.ko_node(3, kept=False, checked=False)])
    assert a[1]['correct'] is True and a[1]['correct_reason'] is None
    assert a[2]['correct'] is False and a[2]['correct_reason'] is None
    assert a[3]['correct'] is None and a[3]['correct_reason'] == 'correctness not checked'
    n4 = pf.ko_node(4)
    del n4['verify']['correctness']
    assert _att([pf.ko_base(0.5), n4])[4]['correct_reason'] == 'no verify.correctness.passed in the node'


def test_wf_ko_verdict_phrase():
    pf = perf_fixtures
    n_noise = pf.ko_node(7, base=1, kept=False, noise_bound=True)
    n_noise['verify']['noise_check'] = {'gain_pct': 1.0, 'noise_pct': 2.0}
    nodes = [pf.ko_base(0.5), pf.ko_node(1, base=0, speedup=1.4, over_base=1.4),
             pf.ko_node(2, base=1, kept=False, speedup=0.9, over_base=0.86),
             pf.ko_node(3, base=1, speedup=1.7, over_base=1.21),
             pf.ko_node(4, base=1, speedup=1.3, over_base=1.2),
             pf.ko_node(5, base=1, speedup=1.2),
             pf.ko_node(6, base=1, kept=False, passed=False), n_noise,
             pf.ko_node(8, base=1, kept=False, support={'ok': False, 'cases': []}),
             pf.ko_node(9, stage='impl')]
    a = _att(nodes)
    assert a[1]['verdict_phrase'] == 'new best'
    assert a[2]['verdict_phrase'] == 'slower than base #1 \u2192 rejected, kept as a leaf'
    assert a[4]['verdict_phrase'] == 'beats base #1, below best #3 \u2192 kept as a branch'
    assert a[5]['verdict_phrase'] == 'kept, below best #3'
    assert a[6]['verdict_phrase'] == 'wrong result \u2192 rejected, kept as a leaf'
    assert a[7]['verdict_phrase'] == 'gain 1% vs noise 2% \u2192 noise-bound, rejected'
    assert a[8]['verdict_phrase'] == 'support cases failed \u2192 rejected, kept as a leaf'
    assert a[9]['verdict_phrase'] is None and a[9]['verdict_phrase_reason'] == 'no verdict for the node'
    assert all(x['verdict_phrase_reason'] is None for k, x in a.items() if k != 9)


def test_wf_ko_case_floor():
    """`case_base` lists the benchmark's support then boundary cases with the floor each one names; nothing is computed."""
    wf = _sec('wf-r4-compute')['workflow']
    cb = {c['name']: c for c in wf['case_base']}
    assert [c['name'] for c in wf['case_base']] == ['m8', 'm512', 'b257']
    assert [c['role'] for c in wf['case_base']] == ['support', 'support', 'boundary']
    assert [c['base_ms'] for c in wf['case_base']] == [0.12, 0.6, 0.2]
    assert wf['case_base_reason'] is None
    assert cb['m512']['floor_ms'] == 0.25 and cb['m512']['floor_src'] == 'trace/roofline_case_m512.json'
    assert cb['m512']['floor_bound'] == 'compute' and cb['m512']['floor_reason'] is None
    assert cb['m8']['floor_ms'] == 0.05 and cb['m8']['floor_src'] == 'benchmark support_cases[].roofline_ms'
    assert cb['b257']['floor_ms'] is None and cb['b257']['floor_src'] is None
    assert cb['b257']['floor_reason'] == 'no trace/roofline_case_b257.json and roofline_ms is null in the benchmark case'
    assert _sec('wf-r4-compute')['kernels']['runs'][0]['case_base'] == wf['case_base']
    # the Now-panel tuning of the open round carries the same case lanes as the workflow view
    tu = _sec('wf-r4-compute')['inprogress']['open_round']['tuning']
    assert tu['case_base'] == wf['case_base'] and tu['case_base_reason'] == wf['case_base_reason']
    cases = {a['node']: {c['name']: c for c in a['support']['cases']} for a in wf['attempts']}
    assert cases[1]['m512']['floor_ms'] == 0.25 and cases[1]['m512']['floor_above'] is False
    assert cases[1]['m8']['floor_above'] is False
    assert cases[4]['m8']['floor_above'] is True
    assert cases[1]['b257']['floor_above'] is None and cases[1]['b257']['floor_reason'] == cb['b257']['floor_reason']
    assert cases[2]['m512']['status'] == 'slower_warn'
    tree = _sec('wf-tree')['workflow']
    assert tree['case_base'] == []
    assert tree['case_base_reason'] == 'the benchmark output lists no support_cases or boundary_cases'
    # a name that cannot be a file name never reaches a path
    assert perf_view._ko_case_floor(Path('.'), '../x', {'roofline_ms': 1.0}, 'support_cases')[3] ==         'case name not usable as a file name'


def test_wf_ko_sweep_spill():
    wf = _sec('wf-r4-compute')['workflow']
    cells = {a['node']: a for a in wf['attempts']}[1]['sweep']['cells']
    assert [c['spill_bytes'] for c in cells] == [4096, 0, 0]
    n = {'node_id': 1, 'node_type': 'sweep', 'verify': {'sweep_results': [{'config': {'a': 1}, 'optimized_ms': 0.3}]}}
    assert perf_view._ko_attempt(n)['sweep']['cells'][0]['spill_bytes'] is None
