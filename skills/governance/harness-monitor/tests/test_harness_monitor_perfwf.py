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
