# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP10 (L05/L08/L15/L16): simulated-harness scenarios S1-S10 against the real server.py / collector / page."""
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402

INDEX = hs.SERVER.parent / 'static' / 'index.html'
NEEDS_CHROME = pytest.mark.skipif(not hs.CHROME.exists(), reason='Chrome not installed')


@pytest.fixture(scope='module')
def snaps(tmp_path_factory):
    base = tmp_path_factory.mktemp('sim')
    cache = {}

    def get(name):
        if name not in cache:
            root = base / name
            sim = hs.build_scenario(name, root)
            before = hs.tree_hash(root)
            out = base / (name + '_out')
            r = subprocess.run([sys.executable, str(hs.SERVER), '--once', '--out', str(out), *sim.args()],
                               capture_output=True, text=True, timeout=120)
            assert r.returncode == 0, r.stderr
            assert hs.tree_hash(root) == before, 'collector wrote into the workspace'
            cache[name] = json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))
            cache[name + '_path'] = out / 'snapshot.json'
        return cache[name]
    get.cache = cache
    return get


def _dbg(s):
    """Debug-problem rows; the fixture task predates the scope stage, so a plan spawn adds a scope-legacy info row."""
    return [p for p in s['problems'] if not p.get('kind')]


def _st(s):
    return {n['id']: n['state'] for n in s['flow']['nodes'] if n['group'] != 'external'}


def test_s1_fresh_start(snaps):
    s = snaps('S1')
    assert s['header']['resolve_state'] == 'running' and s['header']['cost_usd'] == 0.6
    st = _st(s)
    assert st['plan'] == 'running' and s['flow']['active_groups'] == ['main']
    needs = {'plan_review', 'prep', 'smoke', 'full', 'tier2', 'dbg_fix_verify', 'dbg_rerun_stale', 'dbg_promote_commit', 'fix_plan_review'}  # flow.json needs_testset
    assert all(v in ('idle', 'skipped', 'unobserved') for k, v in st.items() if k != 'plan')  # WP31: no test set yet
    assert all(v != 'unobserved' or k in needs for k, v in st.items())
    assert not s['subtasks']['rows'] and not s['validation']['committed']['rows']
    assert [p['kind'] for p in s['problems']] == ['scope-legacy'] and s['problems'][0]['state'] == 'info'
    assert _dbg(s) == [] and not s['debug_graph']['present']


def test_s2_plan_review_implement_midrun_subtask(snaps):
    s = snaps('S2')
    st = _st(s)
    assert (st['plan'], st['plan_review'], st['implement']) == ('done', 'done', 'running')
    assert s['header']['plan_review_fail'] == 1
    rows = {r['id']: r for r in s['subtasks']['rows']}
    assert rows['t1']['cost_usd'] == 2.0 and rows['t2']['status'] == 'running'
    assert rows['t5']['added_mid_run'] is True and not rows['t1']['added_mid_run']
    assert [r['seq'] for r in s['subtasks']['rows']] == [5, 4, 3, 2, 1]  # newest first


def test_s3_code_review_and_smoke_sweep(snaps):
    s = snaps('S3')
    st = _st(s)
    assert (st['code_review'], st['smoke']) == ('done', 'running')
    v = s['validation']
    assert v['running_case'] == 'C04' and v['sweep_running'] is True
    assert [r['running'] for r in v['committed']['rows']].count(True) == 1
    assert {r['type'] for r in v['committed']['rows']} >= {'ult'}


def test_s4_failure_opens_debug_loop(snaps):
    s = snaps('S4')
    st = _st(s)
    assert st['smoke'] == 'failed' and st['dbg_debug'] == 'running' and s['flow']['active_groups'] == ['debug']
    assert 'fix_implement' not in st or st['fix_implement'] == 'idle'
    p = _dbg(s)
    assert len(p) == 1 and p[0]['state'] == 'fixing' and p[0]['cases'] == ['C04']
    g = s['debug_graph']
    assert g['present'] and g['live'] and len(g['nodes']) == 6
    pend = {r['id']: r for r in s['validation']['pending']['rows']}
    assert set(pend) == {'C04', 'C09'} and pend['C09']['new'] is True
    c04 = [r for r in s['validation']['committed']['rows'] if r['id'] == 'C04'][0]
    assert c04['fix_count'] == 1 and c04['run_count'] == 4 and c04['status'] == 'fail'
    assert s['header']['problems_open'] == 1 and s['header']['pending_records'] == 2


def test_s5_replan_and_fix_implement_loop(snaps):
    s = snaps('S5')
    st = _st(s)
    # one loop group: was ['fixloop']
    assert s['flow']['active_groups'] == ['debug'] and st['fix_implement'] == 'running'
    assert st['fix_plan'] == 'done' and st['dbg_debug'] != 'running'
    h = s['header']
    assert h['plan_review_fail'] == 2 and h['code_review_fail'] == 1
    assert s['problems'][0]['state'] == 'open' and not s['debug_graph']['live']


def test_s6_fix_proven_promoted_loops_unhighlighted(snaps):
    s = snaps('S6')
    st = _st(s)
    assert s['flow']['active_groups'] == []
    assert all(st[k] == 'done' for k in ('dbg_debug', 'dbg_fix_verify', 'dbg_rerun_stale', 'dbg_promote_commit',
                                          'dbg_code_gate'))
    p = s['problems'][0]
    assert p['state'] == 'fixed' and p['root_cause'] and p['solution']
    assert s['debug_graph']['present'] and not s['debug_graph']['live']
    assert s['header']['problems_fixed'] == 1 and s['header']['problems_open'] == 0


def test_smoke_failure_recovers_once_later_stage_ran(snaps):
    # regression: a smoke FAIL that debug fixed stayed red forever, so a finished run was never all green
    assert _st(snaps('S4'))['smoke'] == 'failed'
    s7 = snaps('S7')
    assert _st(s7)['smoke'] == 'done'


def test_s7_finished_all_green(snaps):
    s = snaps('S7')
    h = s['header']
    st = _st(s)
    assert h['resolve_state'] == 'ended' and h['stop_reason'] == 'completed'
    assert (h['cases_pass'], h['cases_total']) == (6, 6) and h['gate_clear']
    assert all(st[k] == 'done' for k in ('plan', 'implement', 'code_review', 'smoke', 'full', 'result_review',
                                          'finish'))
    assert not any(v in ('running', 'failed') for v in st.values())
    assert s['flow']['active_groups'] == [] and h['cost_usd'] == 15.6 and h['elapsed_s'] == 5000.0
    assert s['validation']['running_case'] is None and not s['validation']['sweep_running']


@pytest.mark.parametrize('name,stop', [('S8a', 'cost_limit'), ('S8b', 'timeout'), ('S8c', 'cancelled'),
                                       ('S8d', 'completed')])
def test_s8_endings(snaps, name, stop):
    s = snaps(name)
    h = s['header']
    assert h['resolve_state'] == 'ended' and h['stop_reason'] == stop
    assert s['flow']['active_groups'] == [] and not s['validation']['running_case']
    if name == 'S8d':
        assert h['cost_source'] == 'estimate' and h['cost_usd'] > 0
        assert any('telemetry absent' in w for w in s['warnings'])
    else:
        assert h['cost_usd'] == 12.6


def test_s9_empty_and_minimal(snaps):
    e = snaps('S9a')
    assert e['header']['resolve_state'] == 'waiting' and e['header']['elapsed_s'] == 0 and not any(n['state'] != 'idle' for n in e['flow']['nodes'] if n['group'] != 'external')
    m = snaps('S9e')
    assert m['header']['cost_source'] == 'estimate' and m['header']['cost_usd'] > 0 and _st(m)['plan'] == 'running'
    assert not m['subtasks']['rows'] and not m['validation']['committed']['rows']


def test_s9_corrupt_files_do_not_crash(snaps):
    s = snaps('S9b')
    assert _st(s)['dbg_debug'] == 'running' and s['header']['cost_usd'] == 12.6
    assert not s['debug_graph']['present'] and any('debug_graph' in w for w in s['warnings'])
    assert not s['subtasks']['rows'] and not s['validation']['committed']['rows']


def test_s9_big_and_unicode(snaps):
    s = snaps('S9c')
    assert len(s['subtasks']['rows']) == 30 and len(s['validation']['committed']['rows']) == 45
    assert len(s['validation']['pending']['rows']) == 12 and len(s['debug_graph']['nodes']) == 1001
    u = snaps('S9d')
    assert u['problems'][0]['state'] == 'fixed' and len(u['validation']['committed']['rows']) == 2


def test_page_css_and_poll_guards():
    t = INDEX.read_text(encoding='utf-8')
    assert 'overflow-wrap:anywhere' in t  # long unbroken text must not clip table cells
    assert re.search(r'#dg\{[^}]*overflow:auto', t) and 'root.style.maxHeight=list.length>10' in t  # huge debug graph scrolls
    assert 'capRows(w,10)' in t  # >10 rows scroll (measured cap, WP17)
    assert 'function schedulePoll' in t and 'setTimeout' in t and 'snap.refresh_s' in t  # refresh_s-driven poll (default 60 s)


def _live(out, sim, env):
    sim.env = env
    p = subprocess.Popen([sys.executable, str(hs.SERVER), '--port', '0', '--host', '127.0.0.1', '--out', str(out),
                          *sim.args()], stdout=subprocess.PIPE, text=True)
    port = int(re.search(r'listening on (\d+)', p.stdout.readline()).group(1))
    for _ in range(150):
        h = json.load(urllib.request.urlopen('http://127.0.0.1:%d/api/health' % port))
        if h['generated_at']:
            break
        time.sleep(0.2)
    return p, port


def test_s10_two_servers_do_not_interfere_and_stay_read_only(tmp_path):
    a = hs.build_scenario('S4', tmp_path / 'a')
    b = hs.build_scenario('S7', tmp_path / 'b')
    ha, hb = hs.tree_hash(tmp_path / 'a'), hs.tree_hash(tmp_path / 'b')
    pa, porta = _live(tmp_path / 'oa', a, 'ptl-linux')
    pb, portb = _live(tmp_path / 'ob', b, 'use-remote-test-client')
    try:
        assert porta != portb
        sa = json.load(urllib.request.urlopen('http://127.0.0.1:%d/api/state' % porta))
        sb = json.load(urllib.request.urlopen('http://127.0.0.1:%d/api/state' % portb))
        assert sa['header']['env'] == 'ptl-linux' and sb['header']['env'] == 'use-remote-test-client'
        assert sa['header']['resolve_state'] == 'running' and sb['header']['resolve_state'] == 'ended'
        assert b'<html' in urllib.request.urlopen('http://127.0.0.1:%d/' % porta).read().lower()
    finally:
        for p in (pa, pb):
            p.terminate()
            p.wait(15)
    for o in ('oa', 'ob'):
        assert (tmp_path / o / 'snapshot.json').is_file()
        assert 'listening on' in (tmp_path / o / 'server.log').read_text(encoding='utf-8')
    assert hs.tree_hash(tmp_path / 'a') == ha and hs.tree_hash(tmp_path / 'b') == hb


# ---------------------------------------------------------------- real Chrome DOM probes
@pytest.fixture(scope='module')
def dom(tmp_path_factory, snaps):
    base = tmp_path_factory.mktemp('dom')
    cache = {}

    def get(name):
        if name not in cache:
            s = snaps(name)
            snaps(name); cache[name] = hs.dom_probe(snaps.cache[name + '_path'], base / name)
            assert cache[name] is not None, 'chrome probe returned nothing'
            assert cache[name]['errors'] == []
        return cache[name]
    return get


@NEEDS_CHROME
def test_dom_s4_flow_and_rows(dom):
    d = dom('S4')
    assert d['flow']['dbg_debug'] == 'running' and d['flow']['smoke'] == 'failed' and d['flow']['plan'] == 'done'
    assert sum('on' in c.split() for c in d['gframes']) == 1
    assert d['tables']['t-sub'][-1]['cls'] != d['tables']['t-sub'][0]['cls']  # mid-run subtask coloured
    vc = {r['cells'][0]: r for r in d['tables']['t-vc']}
    # C04 re-runs on the uncommitted fix (it has a pending record): `running` only in the uncommitted table, keeping its
    # last result there; the committed row shows its committed result, not running
    assert 'running' not in vc['C04']['cls'] and vc['C04']['cells'][4] == 'fail'
    vp = {r['cells'][0]: r for r in d['tables']['t-vp']}
    assert 'running' in vp['C04']['cls'] and 'was pass' in vp['C04']['cells'][4]
    assert [r['cells'][0] for r in d['tables']['t-vp']] == ['C04', 'C09']  # running case on top (scope D25), rest newest run first
    assert d['tables']['t-vp'][0]['cls'] != d['tables']['t-vp'][1]['cls']  # new case coloured
    assert 'running' in d['tables']['t-prob'][0]['cls'] and d['dg']['nodes'] == 6


@NEEDS_CHROME
def test_dom_s6_green_problem_graph_not_greyed(dom):
    d = dom('S6')
    assert 'done' in d['tables']['t-prob'][0]['cls'] and 'grey' not in d['dg']['cls']
    assert not any('on' in c.split() for c in d['gframes']) and 'running' not in d['flow'].values()


@NEEDS_CHROME
def test_dom_s9_scrollbars(dom):
    d = dom('S9c')
    for k in ('t-sub', 't-vc', 't-vp'):
        sc = d['tables'][k + '_scroll']
        assert sc['oy'] == 'auto' and sc['sh'] > sc['ch'], (k, sc)
    assert len(d['tables']['t-sub']) == 30 and len(d['tables']['t-vc']) == 45


def test_s11_per_problem_graphs_and_agent_type(snaps):
    s = snaps('S11')
    assert [p['state'] for p in _dbg(s)] == ['fixing', 'fixed']  # D4 newest first
    ps = sorted(_dbg(s), key=lambda p: p['ordinal'])
    assert [p['state'] for p in ps] == ['fixed', 'fixing'] and ps[0]['graph'] != ps[1]['graph']
    gs = s['debug_graph']['graphs']
    assert len(gs) == 2 and all(g['path'] for g in gs)
    assert gs[ps[0]['graph']]['bug'] == 'C02 crash' and not gs[ps[0]['graph']]['live']
    assert gs[ps[1]['graph']]['bug'] == 'C04 wrong output' and gs[ps[1]['graph']]['live']
    assert s['debug_graph']['selected'] == ps[1]['graph'] and s['debug_graph']['bug'] == 'C04 wrong output'
    assert all(r['agent_type'] for r in s['subtasks']['rows'])
    assert sorted(g['problem_ids'] for g in gs) == [['C02'], ['C04']]  # echoed from the graph files


def test_agent_type_comes_from_transcript_not_owner(tmp_path):
    sim = hs.Sim(tmp_path / 'at')
    aid = sim.agent('check', 'SUBTASK: t1' + chr(10) + 'review the change', [('Bash', dict(command='git diff'))],
                    handback='done')
    sim.subtask(1, 'reviewed by check', owner='main', agent_ids=[aid])
    sim.subtask(2, 'no agent', status='pending', owner='plan', started=False)
    sim.flush()
    out = tmp_path / 'at_out'
    r = subprocess.run([sys.executable, str(hs.SERVER), '--once', '--out', str(out), *sim.args()],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    rows = json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))['subtasks']['rows']
    by = {x['id']: x for x in rows}
    assert by['t1']['owner'] == 'main' and by['t1']['agent_type'] == 'check', by['t1']
    assert by['t2']['agent_type'] == by['t2']['owner'] == 'plan', by['t2']


def _flow_clean(s):
    f = s['flow']
    assert f['drift'] == [] and f['drift_kind'] is None and f['stale'] is False, (f['drift'], f['drift_kind'])


@pytest.mark.parametrize('name', ['S1', 'S15'])
def test_sim_flow_has_no_drift(snaps, name):
    _flow_clean(snaps(name))


@NEEDS_CHROME
def test_dom_s15_no_flow_banner(dom):
    assert dom('S15')['bannerLines'] == 0


@NEEDS_CHROME
def test_dom_early_sync_error_is_captured(snaps, tmp_path):
    snaps('S1')
    d = hs.dom_probe(snaps.cache['S1_path'], tmp_path / 'sync',
                     page_edit=lambda p: p.replace('<script>', '<script>throw new Error("hm-sync-probe");</script><script>', 1))
    assert d is not None and any('hm-sync-probe' in e for e in d['errors']), d and d['errors']
    plain = hs.dom_probe(snaps.cache['S1_path'], tmp_path / 'plain')
    assert plain['errors'] == []


@NEEDS_CHROME
def test_dom_s11_click_problem1_shows_own_graph(snaps, tmp_path):
    snaps('S11')
    d = hs.dom_probe(snaps.cache['S11_path'], tmp_path / 'click', click_row=1)
    assert d and d['errors'] == []
    s = d['dgSnap']
    assert s is not None, 'PROBE_JS did not collect #dg-snap'
    assert 'problem #2' in s['text'] and 'C02 crash' in s['text'] and 'C04 wrong' not in s['text'], s['text']
    assert 'grey' not in s['cls'] and 'dg-exec' not in s['cls'], s['cls']   # fixed problem: not greyed, not framed
    assert 'problem #3' in d['dg']['text'] and 'C04 wrong output' in d['dg']['text'] and 'grey' not in d['dg']['cls']  # CURRENT unchanged
    assert 'sel' in d['tables']['t-prob'][1]['cls']
    assert (tmp_path / 'click' / 'probe.png').stat().st_size > 1000
    print('SCREENSHOT', tmp_path / 'click' / 'probe.png')


@NEEDS_CHROME
def test_dom_s11_problem_columns_and_graph(dom):
    d = dom('S11')
    assert 'C04 wrong output' in d['dg']['text'] and 'grey' not in d['dg']['cls']
    rows = d['tables']['t-prob']
    assert len(rows) == 3 and len(rows[0]['cells']) == 6  # + report column; row 3 = the scope-legacy info row
    assert 'scope-legacy' in ' '.join(rows[2]['cells'])
    assert 'running' in rows[0]['cls'] and 'done' in rows[1]['cls']
    assert 'was fail' in {r['cells'][0]: r for r in d['tables']['t-vc']}['C04']['cells'][4]


def _d1_states(tmp_path, later_remaining):
    sim = hs.Sim(tmp_path / 'w', elapsed=3000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 2)
    t_check = sim.t
    sim.agent('check', 'CHECK-MODE: review abc123', [('Read', dict(file_path='a.rs')), hs.mf.record_call('review', 'not_clear')],
              handback='FINDING MED a.rs:1 x\nFIX brief wp/FIX1.md', dur=600)
    sim.t = t_check + 20  # smoke dispatched in parallel with the review
    sim.runner(f'{hs.TASKRUN} --tier smoke', handback='smoke ok', dur=300)
    sim.t = t_check + 700
    if later_remaining:
        # a real --remaining sweep runs a tier1 case: its run record lies in the runner window (K6)
        sim.case(5, tier='tier1', outcome='PASS')
        sim.runs.append(dict(case='C05', outcome='PASS', commit='abc123', tier='tier1', machine='local',
                             duration_s=10, tree='t', timestamp=hs.mf._iso(t_check + 750)))
        sim.runner(f'{hs.TASKRUN} --remaining', handback='remaining ok', dur=100)
        sim.t += 20
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/FIX1.md', [('Edit', dict(file_path='a.rs'))],
              running=True)
    sim.flush()
    out = tmp_path / 'o'
    r = subprocess.run([sys.executable, str(hs.SERVER), '--once', '--out', str(out), *sim.args()],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return _st(json.loads((out / 'snapshot.json').read_text(encoding='utf-8')))


def test_d1_parallel_successor_does_not_recover_failed_review(tmp_path):
    st = _d1_states(tmp_path, False)
    assert st['code_review'] == 'failed' and st['fix_implement'] == 'running'


def test_d1_successor_after_review_end_recovers(tmp_path):
    assert _d1_states(tmp_path, True)['code_review'] == 'done'


def test_s14_replan_review_and_main_hands_on(snaps):
    s = snaps('S14')
    fl = s['flow']
    st = _st(s)
    nd = {n['id']: n for n in fl['nodes']}
    assert st['fix_plan_review'] == 'done' or (nd['fix_plan_review'].get('runs') or 0) >= 1
    assert st['fix_implement'] == 'running'
    cnt = {(e['from'], e['to']): e.get('count', 0) for e in fl['edges']}
    assert cnt[('fix_plan', 'fix_plan_review')] >= 1 and cnt[('fix_plan_review', 'fix_implement')] >= 1
    assert 'fix_implement' in str(fl['position'])
    mw = fl['main_work']
    assert mw['status'] == 'ok' and mw['items'] and all('during' in it for it in mw['items'])
    rels = {g['rel'] for g in mw['during_summary']}
    assert mw['during_summary'] and {'in', 'after'} <= rels


def test_s15_debug_experiments_stay_in_debug_loop(snaps):
    """external run #60: debug-graph experiment runners (`run <id> --at-base`) and a re-probe-then-smoke runner after a
    debug were attributed to Plan review, so the page showed debug -> Plan. They are fix-verify / smoke acts."""
    s = snaps('S15')
    fl = s['flow']
    nd = {n['id']: n for n in fl['nodes']}
    cnt = {(e['from'], e['to']): e.get('count', 0) for e in fl['edges']}
    assert nd['plan_review']['runs'] == 2 and nd['plan']['runs'] == 2  # red-team, pre-debug WP-V base runner; L2-RT plan now on plan (C-LOOP)
    assert nd['dbg_debug']['runs'] == 2 and nd['dbg_fix_verify']['runs'] == 2
    assert cnt[('dbg_debug', 'dbg_fix_verify')] >= 1
    assert nd['smoke']['runs'] == 2 and nd['smoke']['state'] == 'running'
    assert 'plan_review' not in fl['position'] and 'smoke' in fl['position']
    assert nd['fix_plan']['runs'] == 0 and nd['fix_plan_review']['runs'] == 0  # no re-plan happened


def test_s15_runner_list(snaps):
    rw = snaps('S15')['flow']['runner_work']
    items = sorted(rw['items'], key=lambda i: i['t'])
    assert rw['count'] == 5
    assert [i['for'] for i in items] == ['main', 'debug', 'debug', 'debug', 'main']
    assert [i['status'] for i in items] == ['done', 'background', 'background', 'done', 'running']
    assert [i['nodes'] for i in items] == [['plan_review'], ['dbg_fix_verify'], ['dbg_fix_verify'], ['smoke'], ['smoke']]


def _s15_variant(snaps, tmp_path, edit):
    snaps('S15')
    s = json.loads(Path(snaps.cache['S15_path']).read_text(encoding='utf-8'))
    edit(s['flow'])
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = tmp_path / 'v.json'
    p.write_text(json.dumps(s), encoding='utf-8')
    d = hs.dom_probe(p, tmp_path / 'probe')
    assert d is not None and d['errors'] == []
    return d


@NEEDS_CHROME
def test_dom_s15_runner_box_rows_and_active(dom):
    d = dom('S15')
    assert 'Runner ×5' in d['runnerBox'] and d['runnerOverlap'] == []
    assert 'Runner ×5probe then smoke…running now' in d['runnerBox']  # 20-char sub line cut on a word ('probe then smoke sweep' is 22)
    assert len(d['runnerRows']) == 5 and d['runnerClickToggled']
    assert [r[1] for r in d['runnerRows']] == ['main', 'debug', 'debug', 'debug', 'main'][::-1]
    assert d['runnerActive'] and d['runnerTitle'].startswith('running now:')
    assert 'for main' in d['runnerTitle'] and 'smoke sweep' in d['runnerTitle']


@NEEDS_CHROME
def test_dom_s15_runner_variants(snaps, tmp_path):
    def old(fl):
        del fl['runner_work']
    d = _s15_variant(snaps, tmp_path / 'old', old)
    assert d['runnerBox'] is None and d['runnerRows'] == []

    def done(fl):
        rw = fl['runner_work']
        for i in rw['items']:
            i['status'] = 'done'
        rw['by_status'] = {'done': 5}
    d = _s15_variant(snaps, tmp_path / 'done', done)
    assert not d['runnerActive'] and d['runnerTitle'].startswith('runners:')

    def exp(fl):
        done(fl)
        rw = fl['runner_work']
        i = [x for x in rw['items'] if x['aid'] == 'a011runn'][0]
        i.update(exp='exp-2', exp_running=True)
        rw['exp_running'] = 1
    d = _s15_variant(snaps, tmp_path / 'exp', exp)
    assert d['runnerActive'] and 'experiment exp-2 still running' in d['runnerTitle']

    def nomain(fl):
        fl['nodes'] = [n for n in fl['nodes'] if n['id'] != 'main_agent']
    d = _s15_variant(snaps, tmp_path / 'nomain', nomain)
    assert d['runnerBox'] and d['runnerOverlap'] == []


def _req_variant(snaps, tmp_path, requesters=(), byp=False, page_edit=None, node_edit=None):
    """S15 snapshot + requesters injected into runner_work.by_for_node; byp adds a cross-row bypass Smoke -> Debug
    (gutter left of the Debug column). page_edit edits the rendered page text."""
    snaps('S15')
    s = json.loads(Path(snaps.cache['S15_path']).read_text(encoding='utf-8'))
    fl = s['flow']
    if byp:
        fl['edges'].append({'from': 'smoke', 'to': 'dbg_debug', 'kind': 'bypass', 'state': 'traversed', 'count': 1, 'skipped': ['full']})
    for r in requesters:
        fl['runner_work']['by_for_node'][r] = {'count': 1, 'running': 0}
    if node_edit:
        node_edit(fl)
    tmp_path.mkdir(parents=True, exist_ok=True)
    p = tmp_path / 'v.json'
    p.write_text(json.dumps(s), encoding='utf-8')
    d = hs.dom_probe(p, tmp_path / 'probe', page_edit=page_edit)
    assert d is not None and d['errors'] == []
    return d


def _byp_variant(snaps, tmp_path, requester=None, page_edit=None):
    return _req_variant(snaps, tmp_path, [requester] if requester else [], byp=True, page_edit=page_edit)


@NEEDS_CHROME
def test_dom_s15_runner_requester_edges(dom, snaps, tmp_path):
    d = dom('S15')  # (e1)
    cls = {e['from']: e['cls'] for e in d['rwEdges']}
    assert set(cls) == {'main_agent', 'dbg_debug'}
    assert 'e-active' in cls['main_agent'].split() and 'e-idle' in cls['dbg_debug'].split()
    assert all('rwedge' in c.split() and 'e-cur' not in c.split() for c in cls.values())
    assert d['rwRoute'] == {'main_agent': 'main', 'dbg_debug': 'bottom'}
    assert d['rwEdgeHits'] == []
    # (e2) a snapshot that draws a cross-row bypass beside the requester's gap column
    b = _byp_variant(snaps, tmp_path / 'byp')
    assert b['rwGutters'] and b['rwEdgeHits'] == []
    xs = [float(x) for e in b['rwEdges'] for x in re.findall(r'[ML](-?[\d.]+) ', e['d'])]
    assert all(abs(x - g) > 3 for x in xs for g in b['rwGutters'])
    # (e3') negative control: the page's clearance check switched off draws the old bottom route through the flow
    c = _byp_variant(snaps, tmp_path / 'unsafe', requester='code_review',
                     page_edit=lambda pg: _must_edit(pg, 'var rwSafe=true;', 'var rwSafe=false;'))
    assert {h['kind'] for h in c['rwEdgeHits']} & {'collinear', 'arc', 'cross', 'label'}


def _must_edit(pg, old, new):
    assert old in pg, old
    return pg.replace(old, new)


# return lane above the top row spans Implement..riser (plan.md C-ROUTE, 10-22 Amendment t21); code_review/smoke are enclosed, so the mark is the clear fallback; was `top` (10-14 plan.md R5e.9)
_E5_ROUTE = {'implement': 'top', 'code_review': 'mark', 'smoke': 'mark'}
_E5_LABEL = {'code_review': 'Code review', 'smoke': 'Tier 0'}


@NEEDS_CHROME
@pytest.mark.parametrize('byp', [False, True])
@pytest.mark.parametrize('req', ['code_review', 'smoke', 'implement'])
def test_dom_s15_requester_route_clear(snaps, tmp_path, req, byp):  # (e5)
    d = _req_variant(snaps, tmp_path / req, [req], byp=byp)
    print(req, 'byp', byp, 'route', d['rwRoute'])
    assert d['rwRoute'][req] == _E5_ROUTE[req]
    assert d['rwEdgeHits'] == []
    if _E5_ROUTE[req] == 'mark':
        assert [m for m in d['rwMarks'] if m['from'] == req]
        assert d['rwNone'] == [req]
        assert 'no clear route: ' + _E5_LABEL[req] in d['runnerTitle']
    else:
        assert d['rwNone'] == []


@NEEDS_CHROME
def test_dom_s15_requester_fix_loop_row(snaps, tmp_path):  # (e6')
    d = _req_variant(snaps, tmp_path / 'fx', ['fix_implement'])
    print('fix_implement route', d['rwRoute'])
    assert d['rwRoute'].get('fix_implement') in ('bottom', 'top', 'mark')
    assert d['rwEdgeHits'] == []
    if d['rwRoute']['fix_implement'] == 'mark':
        assert [m for m in d['rwMarks'] if m['from'] == 'fix_implement']
        assert d['rwNone'] == ['fix_implement']
        assert 'no clear route: Implement Fix' in d['runnerTitle']  # label: was 'Implement FIX brief' (WP2a C-LAYOUT)


@NEEDS_CHROME
def test_dom_s15_requester_mark_fallback(snaps, tmp_path):  # (e7')
    d = _req_variant(snaps, tmp_path / 'mark', ['code_review', 'fix_implement'],
                     page_edit=lambda pg: _must_edit(pg, "var rwRoutes=['bottom','top'];", 'var rwRoutes=[];'))
    print('marks', d['rwRoute'], 'none', d['rwNone'])
    nonmain = {k: r for k, r in d['rwRoute'].items() if k != 'main_agent'}
    want = {'code_review', 'fix_implement', 'dbg_debug'}
    assert set(nonmain) == want and all(r == 'mark' for r in nonmain.values())
    assert sorted(d['rwNone']) == sorted(want)
    assert d['rwEdgeHits'] == [] and '⇢R×n' in d['legend']
    assert d['rwMarks'] and all(m['w'] >= m['tl'] + 5.5 for m in d['rwMarks']), d['rwMarks']  # FIX44: the badge fits its own text
    assert {m['from'] for m in d['rwMarks']} == want


@NEEDS_CHROME
@pytest.mark.parametrize('safe', [True, False])
def test_dom_s15_requester_mark_own_text(snaps, tmp_path, safe):  # (e8)
    def wide(fl):
        for n in fl['nodes']:
            if n['id'] == 'fix_implement':
                n['runs'], n['fails'] = 12000, 4500

    def edit(pg):
        pg = _must_edit(pg, "var rwRoutes=['bottom','top'];", 'var rwRoutes=[];')
        return pg if safe else _must_edit(pg, 'var rwSafe=true;', 'var rwSafe=false;')
    d = _req_variant(snaps, tmp_path / ('s%d' % safe), ['fix_implement'], page_edit=edit, node_edit=wide)
    print('safe', safe, d['rwMarks'], d['rwEdgeHits'])
    if safe:
        assert [m['text'] for m in d['rwMarks'] if m['from'] == 'fix_implement'] == ['⇢']
        assert d['rwEdgeHits'] == []
    else:
        assert any(h['kind'] == 'mark' and h['from'] == 'fix_implement' for h in d['rwEdgeHits'])


@NEEDS_CHROME
def test_dom_s15_old_snapshot_no_requester_edges(snaps, tmp_path):
    def old(fl):
        del fl['runner_work']['by_for_node']
    d = _s15_variant(snaps, tmp_path / 'old', old)  # (e4)
    assert d['rwEdges'] == [] and d['runnerBox']
    assert 'asked a runner' not in d['legend']


def _frozen_snap(var):
    import os
    from argparse import Namespace
    sys.path.insert(0, str(HERE.parent / 'scripts'))
    import collect
    c = os.environ.get(var)
    if not c:
        pytest.skip(var + ' unset')
    base = dict(dump=None, work=None, projects_dir=None, task_dir=None, issue=None, build=None, run_url=None, env='local', model=None,
                timeout_h=None, cost_limit=None, out=None, interval=5, max_hours=None, artifacts=None, path_map=None)
    jk = dict(home=c + '/harness-home', laiath=c + '/laiath-nohistory', artifacts=c + '/artifacts',
              path_map='/work/laiath=%s/laiath-nohistory,/work/home=%s/harness-home,/work/artifacts=%s/artifacts' % (c, c, c))
    if var == 'HM_J59_COPY':
        base.update(jk, now=1792082366.0, issue='1569', build='59', env='ptl-linux', model='sonnet', timeout_h=10.0, cost_limit='80')
    elif var == 'HM_J60_COPY':
        # now = 12 s after the copy's newest transcript event (1792153288.2): elapsed and last activity read realistic
        base.update(jk, now=1792153300.0, issue='1490', build='60', env='use-remote-test-client', model='sonnet', timeout_h=10.0, cost_limit='100')
    else:
        base.update(home=c + '/home', laiath=c + '/repo', projects_dir=c + '/proj',
                    task_dir=c + '/repo/.laiath/tasks/10-14-harness-monitor-page', now=float(Path(c, 'now.txt').read_text()))
    return collect.build_snapshot(collect.load_ctx(__import__('argparse').Namespace(**base)))


@NEEDS_CHROME
def test_dom_scope_stages(dom, snaps):
    """WP15 (C-VIEW): the stages table has a scope row with tokens, and the tiles show the snapshot values."""
    s = snaps('S20')
    assert s['stages']['scope']['billable'] > 0
    d = dom('S20')
    rows = {r['cells'][0]: r['cells'] for r in d['tables']['t-st']}
    assert 'scope' in rows and rows['scope'][4].strip() not in ('', '-'), rows
    assert 'billable' in rows['scope'][4]
    sc = s['header']['scope']
    tiles = d['stTiles']
    assert f"scope: {sc['components']} components, {sc['needs_user']} needs-user" in tiles, tiles
    assert f"research_requested: {str(sc['research_requested']).lower()}" in tiles or 'research_requested: true' in tiles, tiles
    assert 'token_efficiency:' in tiles


@NEEDS_CHROME
@pytest.mark.parametrize('var', ['HM_J59_COPY', 'HM_J60_COPY', 'HM_LOCAL_COPY'])
def test_dom_frozen_requester_edges_clear(var, tmp_path):
    snap = _frozen_snap(var)
    p = tmp_path / 'v.json'
    p.write_text(json.dumps(snap), encoding='utf-8')
    d = hs.dom_probe(p, tmp_path / 'probe')
    assert d is not None and d['errors'] == []
    assert d['rwEdges'], 'no requester edge drawn'
    print(var, 'rwEdges', [e['from'] for e in d['rwEdges']], 'rwRoute', d['rwRoute'], 'rwCross', d['rwCross'], 'hits', d['rwEdgeHits'])
    assert d['rwEdgeHits'] == []
    assert all(m['w'] >= m['tl'] + 5.5 for m in d['rwMarks']), d['rwMarks']  # FIX44: the badge fits its own text
    assert all(abs(float(x) - g) > 3 for e in d['rwEdges'] for x in re.findall(r'[ML](-?[\d.]+) ', e['d']) for g in d['rwGutters'])


def _layout_facts(d):
    """WP44 pins on one probe at 1600 px: the flow fits its box (no horizontal scroll), no Subtasks '#' / id cell wraps,
    the 'now' tag keeps clear of every edge end (arrowhead)."""
    ff = d['flowFit']
    assert ff['scrollW'] <= ff['clientW'], ff
    assert all(c['h'] < 1.5 * c['lh'] for c in d['subSeqH']), [c for c in d['subSeqH'] if c['h'] >= 1.5 * c['lh']]  # text height: one line each
    for t in d['nowTags']:
        for e in d['edgeEnds']:
            ex, ey = e['end']
            assert not (t['x0'] - 6 < ex < t['x1'] + 6 and t['y0'] - 6 < ey < t['y1'] + 6), (t, e)
            bad = [p for p in e['edgePts'] if t['x0'] - 2 < p[0] < t['x1'] + 2 and t['y0'] - 2 < p[1] < t['y1'] + 2]
            assert not bad, ('edge line under the now tag', t, bad[:3])


@NEEDS_CHROME
@pytest.mark.parametrize('name', ['S15', 'S16'])
def test_dom_wp44_layout_sim(dom, name):
    d = dom(name)
    assert d['nowTags']
    _layout_facts(d)


@NEEDS_CHROME
@pytest.mark.parametrize('var', ['HM_J59_COPY', 'HM_J60_COPY', 'HM_LOCAL_COPY'])
def test_dom_wp44_layout_frozen(var, tmp_path):
    snap = _frozen_snap(var)
    p = tmp_path / 'v.json'
    p.write_text(json.dumps(snap), encoding='utf-8')
    d = hs.dom_probe(p, tmp_path / 'probe')
    assert d is not None and d['errors'] == []
    assert d['subSeqH'], 'no subtask rows'
    _layout_facts(d)


@NEEDS_CHROME
def test_dom_s14_no_js_errors(dom):
    assert dom('S14')['errors'] == []


def test_s16_smoke_parallel_review_reads_implement_review_smoke_debug(snaps):
    """external run #60: the check review dispatched with smoke after a debug was taken for the code gate, the smoke runner
    1 s ahead of it entered from Main, and the nohup smoke whose poll showed `C04 smoke gpu FAIL` was not failed, so
    Implement -> Code review -> Smoke stayed grey and Smoke -> Debug was missing."""
    s = snaps('S16')
    fl = s['flow']
    nd = {n['id']: n for n in fl['nodes']}
    cnt = {(e['from'], e['to']): e.get('count', 0) for e in fl['edges']}
    assert nd['code_review']['runs'] == 1 and nd['dbg_code_gate']['runs'] == 0
    assert nd['smoke']['runs'] == 2 and nd['smoke']['fails'] == 1  # REFUSED(6) / EXIT=7 is not a FAIL row
    assert cnt[('implement', 'code_review')] >= 1
    assert cnt[('code_review', 'smoke')] == 2
    assert cnt[('smoke', 'dbg_debug')] == 1
    assert cnt.get(('main_agent', 'smoke'), 0) == 0
    assert 'dbg_debug' in fl['position']


def test_s17_target_lost_recovering(snaps):
    """Plan A10/A13: inline recover running; the probe runner's output ends with the INFRA recovering line."""
    s = snaps('S17a')
    h, rw = s['header'], s['flow']['runner_work']
    assert h['infra']['state'] == 'recovering' and h['infra']['kind'] == 'container-exited'
    assert h['infra']['recover_attempts'] == 1 and h['infra']['stale'] is False  # fresh recovering is not red (A13)
    assert 'infra' not in rw and all('infra' not in i for i in rw['items'])


def test_s17_target_recovered_continues(snaps):
    """Plan A10 / RT-S2: lost case re-run PASSed after the recover, next case PASSed: no banner, no red runner."""
    s = snaps('S17b')
    h, rw = s['header'], s['flow']['runner_work']
    assert h['infra'] is None and h['progress_level'] == 'ok'
    assert 'infra' not in rw and all('infra' not in i for i in rw['items'])
    assert all('infra' not in e for e in rw['by_for_node'].values())


def test_s18_target_down_stalled(snaps):
    """external run #60: target down 50 min, 22 failures; the stale (50 min) running marker must not hold progress ok."""
    s = snaps('S18a')
    h, rw = s['header'], s['flow']['runner_work']
    assert h['infra']['state'] == 'target-down' and h['infra']['consecutive_failures'] == 22
    assert h['infra']['host_uptime_s'] == 3000 and h['infra']['age_s'] >= 2900
    assert h['progress_level'] == 'stall'
    assert h['last_activity_age_s'] is not None and h['last_activity_age_s'] < 120
    assert '22 consecutive probe/sync failures' in rw['infra']
    assert any(i['status'] == 'running' and i.get('infra') for i in rw['items'])
    assert any(e.get('infra') for e in rw['by_for_node'].values())


def test_s18_target_down_aborted(snaps):
    s = snaps('S18b')
    h = s['header']
    assert h['stop_reason'] == 'infra_abort'
    assert h['infra']['state'] == 'abort' and 'recover exhausted' in h['infra']['abort_reason']


@NEEDS_CHROME
def test_dom_s18_infra_banner_and_red(dom):
    d = dom('S18a')['infraDom']
    assert len(d['banner']) == 1 and d['banner'][0]['cls'] == 'banner infra' and d['banner'][0]['fits']
    t = d['banner'][0]['text']
    assert 'INFRASTRUCTURE: target container-exited' in t and 'since ' in t and '22 consecutive probe/sync failures' in t
    assert 'host rebooted' in t and 'recover 2/2' in t
    assert d['rwInfra'] and d['nodeInfra'] and 'infrastructure failure' in d['nodeInfra'][0]['title']
    assert d['prog'] and d['prog'][0]['cls'].endswith('prog-stall') and d['prog'][0]['text'].startswith('no progress')
    assert d['prog'][0]['title'] and d['prog'][0]['inside']
    ab = dom('S18b')['infraDom']['banner']
    assert 'run aborted: ' in ab[0]['text'] and 'recover exhausted' in ab[0]['text']
    assert 'rebooted' not in d['banner'][0]['cls'] and 'REBOOTED' not in t and 'REBOOTED' not in ab[0]['text']


def test_s21_host_rebooted_live(snaps):
    s = snaps('S21a')
    h, rw = s['header'], s['flow']['runner_work']
    inf = h['infra']
    assert inf['state'] == 'abort' and inf['kind'] == 'host-rebooted' and inf['abort_reason'] == 'host-rebooted'
    assert inf['boot_id'].startswith('9d41b7a2') and inf['boot_id_baseline'].startswith('3f2a9c1e')
    assert inf['reboot_by']['user'] == 'usr' and inf['reboot_by']['from'] == '<ip-6>'
    assert inf['detected_at'] == '2026-10-18T01:48:10Z'
    assert h['stop_reason'] != 'infra_abort'
    assert 'rebooted by someone else' in rw['infra'] and 'usr' in rw['infra']


def test_s21_host_rebooted_final(snaps):
    s = snaps('S21b')
    h = s['header']
    assert h['stop_reason'] == 'infra_abort'
    assert h['infra']['kind'] == 'host-rebooted' and h['infra']['reboot_by']['from'] == '<ip-6>'


def _check_rebooted_banner(d):
    assert len(d['banner']) == 1 and 'rebooted' in d['banner'][0]['cls'] and d['banner'][0]['fits']
    t = d['banner'][0]['text']
    assert 'REBOOTED by someone else' in t and 'usr' in t and '<ip-6>' in t
    assert '3f2a9c1e' in t and '9d41b7a2' in t
    return t


@NEEDS_CHROME
def test_dom_s21_rebooted_banner(dom):
    _check_rebooted_banner(dom('S21a')['infraDom'])


@NEEDS_CHROME
def test_dom_s21_final_page(dom):
    _check_rebooted_banner(dom('S21a')['infraDom'])
    assert 'run aborted' in _check_rebooted_banner(dom('S21b')['infraDom'])


@NEEDS_CHROME
def test_dom_s17_banner_states(dom):
    a = dom('S17a')['infraDom']
    assert len(a['banner']) == 1 and a['banner'][0]['cls'] == 'banner infra recovering'  # fresh recovery: amber, not red
    assert not a['rwInfra'] and not a['nodeInfra']
    b = dom('S17b')['infraDom']
    assert b['banner'] == [] and not b['rwInfra'] and not b['nodeInfra']


def test_s19_driver_edited_rows(snaps):
    rows = {r['id']: r for r in snaps('S19')['validation']['pending']['rows']}
    assert rows['C01']['uncommitted'] == 'driver edited'
    assert rows['C02']['uncommitted'] == 'code edited, testset edited'
    assert rows['C03']['uncommitted'] == 'code edited'
    assert all(r['uncommitted'] is None for r in snaps('S19')['validation']['committed']['rows'])


@NEEDS_CHROME
def test_dom_s19_uncommitted_reason(dom):
    vp = {r['cells'][0]: r for r in dom('S19')['tables']['t-vp']}
    assert 'driver edited' in vp['C01']['cells'][-1] or any('driver edited' in c for c in vp['C01']['cells'])
    assert any('code edited, testset edited' in c for c in vp['C02']['cells'])
