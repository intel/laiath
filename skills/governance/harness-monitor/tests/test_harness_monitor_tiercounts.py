# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""V18 (R18 R19 R20): per-tier pass/total on the tier node labels, committed tier join by case id, and the order of
both validation tables (running case, in-debug cases, newest run, never-run last)."""
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402
import test_harness_monitor_page as tp  # noqa: E402
import test_harness_monitor_position as tpos  # noqa: E402

sys.path.insert(0, str(hs.SERVER.parent))
import collect  # noqa: E402
import server  # noqa: E402

mf = hs.mf
heavy = pytest.mark.heavy  # collect spawns git / node here; the smoke guard only lets marked tests do that

G2_WIN = f'C:\\work\\repo2\\.laiath\\tasks\\{hs.TASK}\\debug-graph-2.json'
G2 = f'/work/laiath/.laiath/tasks/{hs.TASK}/debug-graph-2.json'
WAIT1 = f'WAITING ON EXPERIMENT e1 — {G2_WIN}\n\nthe driver cannot find the CLI'


def _ctx(sim):
    sim.flush()
    args = server.parse_args(['--once', '--out', str(sim.root / 'out'), *sim.args()])
    return collect.load_ctx(args)


def _ids(rows):
    return [r['id'] for r in rows]


# ---------------------------------------------------------------- R18 tier counts

@heavy
def test_tier_counts(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    sim.case(1, tier='smoke', outcome='PASS')
    sim.case(2, tier='smoke')                          # not run committed ...
    sim.case(3, tier='smoke', outcome='PASS', state='stale')
    sim.case(4, tier='tier1', outcome='PASS')
    sim.case(5, tier='full', outcome='FAIL')           # legacy name, light -> tier1
    sim.pend('C02', 'PASS')                            # ... with a pending-only PASS: not counted (RT-18)
    ctx = _ctx(sim)
    td = ctx.task_dir
    assert collect.tier_counts(td, ['tier0']) == (1, 3)
    assert collect.tier_counts(td, ['smoke']) == (1, 3)
    assert collect.tier_counts(td, ['tier1']) == (1, 2)
    assert collect.tier_counts(td, ['tier2']) == (0, 0)
    assert collect.tier_counts(td, ['full']) == (1, 2)
    assert collect.tier_counts(td, ['tier1', 'tier2']) == (1, 2)
    flow = json.loads((collect._HERE / 'flow.json').read_text(encoding='utf-8'))
    tiered = [n for n in flow['nodes'] if n.get('committed_tiers')]
    assert tiered
    sec = collect.flow_section(ctx)
    again = collect.flow_section(ctx)                  # cached result: the field is set idempotently
    byid = {n['id']: n for n in sec['nodes']}
    assert byid['smoke']['cases'] == {'pass': 1, 'total': 3}
    for n in tiered:
        want = collect.tier_counts(td, n['committed_tiers'])
        assert byid[n['id']]['cases'] == {'pass': want[0], 'total': want[1]}, n['id']
        assert {x['id']: x for x in again['nodes']}[n['id']]['cases'] == byid[n['id']]['cases']
    assert not [n for n in sec['nodes'] if 'cases' in n and n['id'] not in {t['id'] for t in tiered}]
    # no testset bound: no field
    bare = hs.Sim(tmp_path / 'nt', elapsed=4000)
    assert not [n for n in collect.flow_section(_ctx(bare))['nodes'] if 'cases' in n]


def test_committed_tier2_join(tmp_path):
    td = tmp_path
    (td / 'validation-testset.yaml').write_text(
        'cases:\n'
        '  - id: S1\n    tier: smoke\n'
        '  - id: L1\n    tier: full\n    est_min: 2\n'
        '  - id: H1\n    tier: full\n    est_min: 20\n', encoding='utf-8')
    ents = [dict(id='S1', state='fresh', last_outcome='PASS', smoke=True),
            dict(id='L1', state='fresh', last_outcome='FAIL'),   # no tier / est_min on a status entry
            dict(id='H1', state='fresh', last_outcome='PASS'),
            dict(id='X9', state='fresh', last_outcome='FAIL', smoke=True)]  # not in the testset: entry fallback
    (td / 'validation-status.json').write_text(json.dumps(dict(taxonomy={'g': {'s': ents}})), encoding='utf-8')
    assert collect._case_tiers(td) == {'S1': 'tier0', 'L1': 'tier1', 'H1': 'tier2'}
    assert collect.tier_counts(td, ['tier2']) == (1, 1)
    assert collect.tier_counts(td, ['tier1']) == (0, 1)
    assert collect.committed_backed(td, ['tier2']) is True      # H1 counts toward tier2 ...
    assert collect.committed_backed(td, ['tier1']) is False     # ... and not toward tier1 (L1 FAILs)
    assert collect.committed_failed(td, ['tier1']) is True
    assert collect.committed_failed(td, ['tier2']) is False
    assert collect.committed_failed(td, ['tier0']) is True      # X9 reads tier0 through its own entry


@heavy
def test_page_label_counts(tmp_path):
    node = shutil.which('node')
    if not node:
        pytest.skip('node not on PATH')
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    sim.case(1, tier='smoke', outcome='PASS')
    sim.case(2, tier='smoke', outcome='PASS')
    sim.case(3, tier='smoke', outcome='FAIL')
    sim.case(4, tier='tier1', outcome='PASS')
    sp, _snap = tpos._snap(sim, tmp_path)
    page = tmp_path / 'final.html'
    subprocess.run([sys.executable, str(hs.SERVER.parent / 'render_static.py'), '--snapshot', str(sp), '--out', str(page)],
                   check=True, timeout=60)
    tail = r"""
function walk(n,f){f(n);n.children.forEach(c=>walk(c,f));}
const out={};
walk(ids.flowwrap.children[0],n=>{if(n.tag==='g'&&n.attrs['data-id']){const t=n.children.find(c=>c.tag==='text');
  out[n.attrs['data-id']]={cls:n.attrs['class'],label:t?t.textContent:''};}});
console.log(JSON.stringify(out));
"""
    r = subprocess.run([node, '-e', tp._STUB[:tp._STUB.index('function walk')] + tail, str(page)],
                       capture_output=True, text=True, encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    assert d['smoke']['label'] == 'Tier 0 (2/3)'
    assert 'n-zero' not in d['smoke']['cls'].split()
    assert d['tier2']['label'] == 'Tier 2 (0/0)'          # an empty tier keeps its node, muted
    assert 'n-zero' in d['tier2']['cls'].split()


# ---------------------------------------------------------------- R19 R20 table order

def _order_sim(tmp, mode, running):
    """C01 oldest run, C03 middle, C02 newest; C04 / C05 never run. Marker names `running`; no resolve_meta."""
    sim = hs.Sim(tmp, elapsed=4000)
    for n in range(1, 6):
        sim.case(n, outcome='PASS')
    ago = (('C01', 900), ('C03', 500), ('C02', 100))
    if mode == 'committed':
        for c, a in ago:
            sim.run_at(c, 'PASS', a)
    else:
        for c, a in ago:
            sim.pending.append(dict(case=c, outcome='PASS', commit='abc125', timestamp=mf._iso(sim.now - a)))
        mf._wjson(sim.td / 'validation-status.verify.json', dict(
            schema='validation-status/v1', generated_at=mf._iso(sim.now - 2000),
            taxonomy={'g': {'s': [dict(id='C04', state='not_run', last_outcome=None, pid='ci/t1-unit', smoke=True)]}}))
    sim.marker(running)
    return sim


@heavy
@pytest.mark.parametrize('mode', ['committed', 'pending'])
def test_table_order(tmp_path, mode):
    if mode == 'committed':
        scen = [('C05', ['C05', 'C02', 'C03', 'C01', 'C04']),   # running never-run case on top
                ('C01', ['C01', 'C02', 'C03', 'C05', 'C04'])]   # running re-run case older than the rest
    else:
        # C04 has no pending record (verify.json only): its run records committed, so it does not lead this table
        scen = [('C04', ['C02', 'C03', 'C01', 'C04']),
                ('C01', ['C01', 'C02', 'C03', 'C04'])]          # P's pending record older than the others
    for k, (running, want) in enumerate(scen):
        ctx = _ctx(_order_sim(tmp_path / f's{k}', mode, running))
        out = collect.validation_rows(ctx)
        assert out['running_case'] == running
        rows = out[mode]['rows']
        assert _ids(rows) == want
        here = out['running_in'] == mode                          # the running case runs in ONE table only
        assert out['running_in'] == ('pending' if mode == 'pending' and running == 'C01' else 'committed')
        assert [r['id'] for r in rows if r['running']] == ([running] if here else [])
        other = out['pending' if mode == 'committed' else 'committed']
        assert [r['id'] for r in other['rows'] if r['running']] == ([] if here else [running])
        has = [r['last_run_at'] is not None for r in rows[1:]]
        assert has == sorted(has, reverse=True)                   # rows without last_run_at last
    if mode == 'committed':
        ctx = _ctx(_order_sim(tmp_path / 'direct', mode, 'C05'))
        rows = collect.validation_rows(ctx)['committed']['rows']
        old = sorted(rows, key=lambda r: (r['last_run_at'] is not None, r['last_run_at'] or 0, collect._natkey(r['id'])),
                     reverse=True)
        assert _ids(collect._newest_first(rows)) == _ids(old)
        assert _ids(collect._newest_first(rows, running=None, debug=None)) == _ids(old)
        assert _ids(collect._newest_first(rows, running='C05', debug={'C03': 1.0})) == ['C05', 'C03', 'C02', 'C01', 'C04']
        assert _ids(collect._newest_first(rows, debug={'C01': 1.0, 'C03': 9.0})) == ['C03', 'C01', 'C02', 'C05', 'C04']
        assert _ids(collect._newest_first(rows, running='C01', debug={'C01': 1.0, 'C03': 9.0})) == [
            'C01', 'C03', 'C02', 'C05', 'C04']


def _debug_sim(tmp, phase):
    """_s4_base cases C01..C06: X = C04 (last run start+680) is OLDER than Y = C01 (start+1040); C05 is the running
    case (marker). Both tables hold X, Y and the running case."""
    sim = hs._s4_base(tmp / 'ws', 4000)
    for c, a in (('C04', 900), ('C01', 100), ('C05', 500)):
        sim.pending.append(dict(case=c, outcome='PASS', commit='abc125', timestamp=mf._iso(sim.now - a)))
    sim.marker('C05')
    task = 'SUBTASK: t6\ndebug C04 FAIL\nObserved: wrong output on C04'
    tools = [('Bash', dict(command='x'))]
    if phase == 'first_spawn':
        sim.agent('debug', task, tools, running=True)
    elif phase == 'first_done':
        sim.agent('debug', task, tools, handback=hs.FIXED('C04'))
    elif phase == 'resume_spawn':
        sim.agent('debug', task, tools, handback=WAIT1)
        sim.agent('runner', f'SUBTASK: t7\nExperiment e1 in {G2.replace("/work/laiath", "C:/work/repo2")} '
                  '(read that entry; run exactly its command).', [('Bash', dict(command='run C04'))],
                  handback='C04 FAIL exit=1')
        sim.agent('debug', f'SUBTASK: t8\nresume-debug {G2_WIN}\ne1 is done (status done, raw_data_path set)', tools,
                  running=True)
        sim.graph([dict(id='e1', hypothesis='H1 discovery', command='run C04', status='done',
                        conclusion='REFUTED new defect'),
                   dict(id='e2', hypothesis='H2 wording', command='run C04', status='pending')],
                  bug='C04 wrong output', name='debug-graph-2.json', problem_ids=[])
    else:  # a SendMessage resume: the handback, then a new user turn and tool calls in the same transcript
        graph = phase == 'sendmessage_graph'
        aid = sim.agent('debug', task, tools,
                        handback=WAIT1 if graph else 'Observed: wrong output on C04\nRoot cause: not yet known')
        if graph:
            sim.graph([dict(id='e1', hypothesis='H1 discovery', command='run C04', status='running')],
                      bug='C04 wrong output', name='debug-graph-2.json', problem_ids=[])
        t = sim.now - 120
        recs = [mf._user(t, 'continue on C04', 'pr_resume'),
                mf._asst(t + 5, 'm_resume', [mf._tu('resume_t0', 'Bash', command='x')], cc=100),
                mf._result(t + 10, 'resume_t0', 'ok')]
        f = sim.sub / f'agent-{aid}.jsonl'
        with open(f, 'a', encoding='utf-8', newline='') as fh:
            fh.write(mf._jl(recs))
        os.utime(f, (sim.now - 5, sim.now - 5))   # fresh: younger than RUNNING_STALE_S
    return collect.build_snapshot(_ctx(sim))


def _order(snap):
    assert snap['validation']['running_case'] == 'C05'
    return {k: _ids(snap['validation'][k]['rows']) for k in ('committed', 'pending')}


@heavy
@pytest.mark.parametrize('phase', ['first_spawn', 'resume_spawn', 'sendmessage_graph', 'sendmessage_nograph'])
def test_snapshot_pins_debug_case(tmp_path, phase):
    snap = _debug_sim(tmp_path / 'a', phase)
    assert any(p.get('in_debug') and 'C04' in (p['cases'] or p.get('graph_ids') or []) for p in snap['problems'])
    for k, ids in _order(snap).items():
        # C05 has a pending record: it runs (and leads) in the uncommitted table only
        if k == 'pending':
            assert ids[:2] == ['C05', 'C04'], k                    # pinned directly below the running case
        else:
            assert ids[0] == 'C04', k                              # no running row here: the pinned case leads
        assert ids.index('C04') < ids.index('C01'), k              # above the newer finished row
    if phase == 'first_spawn':                                      # the debug hands back FIXED: nothing pinned
        done = _debug_sim(tmp_path / 'b', 'first_done')
        assert not any(p.get('in_debug') for p in done['problems'])
        for k, ids in _order(done).items():
            assert (ids[0] == 'C05') is (k == 'pending'), k
            assert ids.index('C04') > ids.index('C01'), k


@heavy
def test_snapshot_order_guard(tmp_path, monkeypatch):
    sim = hs._s4_base(tmp_path / 'ws', 4000)
    sim.marker('C05')
    ctx = _ctx(sim)
    want = collect.validation_rows(ctx)
    monkeypatch.setattr(collect, 'SECTIONS', [
        (k, (lambda c: [{'state': 'fixing', 'in_debug': True}]) if k == 'problems' else fn) for k, fn in collect.SECTIONS])
    snap = collect.build_snapshot(ctx)                              # no exception
    assert any(w.startswith('table order:') for w in snap['warnings'])
    for k in ('committed', 'pending'):
        assert _ids(snap['validation'][k]['rows']) == _ids(want[k]['rows'])

def test_resumed_pending_tool_window(tmp_path):
    import time
    import types
    import problems
    tp_ = tmp_path / 'agent.jsonl'
    tp_.write_text('{}', encoding='utf-8')
    now = time.time()

    def agent(last_handback, answered):
        seq = [(1.0, 'SubagentHandback', {'message': 'x'}, 'm1'), (2.0, 'Bash', {'command': 'x'}, 'm2')]
        if last_handback:
            seq.reverse()
        results = {'u1': 'ok'}
        if answered:
            results['u2'] = 'ok'
        return types.SimpleNamespace(seq=seq, tu={'u1': ('SubagentHandback', {}), 'u2': ('Bash', {})}, results=results)

    def resumed(a, age):
        os.utime(tp_, (now - age, now - age))
        return problems._resumed(a, tp_, now, False)

    assert resumed(agent(False, False), 900) is True
    assert resumed(agent(False, True), 900) is False
    assert resumed(agent(False, False), 1300) is False
    assert resumed(agent(False, True), 100) is True
    assert resumed(agent(True, True), 100) is False
