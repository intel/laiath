# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""L52 (WP30d): stage attribution of Main's hands-on calls (plan R5b D41 / D41a), BADGE_POLICY, hra_lib segments."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
sys.path.insert(0, str(HERE.parents[1] / 'harness-run-analysis' / 'scripts'))
import harness_sim as hs  # noqa: E402
import main_work as mw  # noqa: E402
import test_harness_monitor_position as tpos  # noqa: E402
import hra_lib  # noqa: E402

mf = hs.mf
P = mw.collect.RUNNING_PENDING_TOOL_S
T0 = 1000.0


def ag(aid, typ, segs, t1=None, running=False):
    t1 = t1 if t1 is not None else max((s[1] if s[1] is not None else s[0]) for s in segs)
    return dict(aid=aid, type=typ, t0=segs[0][0], t1=t1, running=running, segments=[list(s) for s in segs])


def act(nid, a):
    return {nid: [dict(aid=a['aid'], t=a['t0'])]}


def run(agents, acts, t, cls='source read', events=(), **kw):
    it = dict(t=t, node=None, tool='Read', denied=kw.get('denied', False), why=kw.get('why', ''), call='x', **{'class': cls})
    mw.attribute([it], agents, acts, list(events))
    return it['node'], it['why']


def acts_of(*pairs):
    out = {}
    for nid, a in pairs:
        out.setdefault(nid, []).append(dict(aid=a['aid'], t=a['t0']))
    return out


IMPL = ag('aaaaaaaa11', 'implement', [[T0, T0 + 100]])
PLAN = ag('bbbbbbbb22', 'plan', [[T0, T0 + 100]])
RES = ag('rrrrrrrr33', 'research', [[T0 + 10, T0 + 50]])


def test_policy_table_is_the_d41_yes_rows():
    flow = json.loads((HERE.parent / 'scripts' / 'flow.json').read_text(encoding='utf-8'))
    ids = {n['id'] for n in flow['nodes']}
    assert set(mw.BADGE_POLICY) == {'implement', 'fix_implement', 'dbg_debug', 'plan', 'gguf', 'fix_plan', 'code_review',
                                    'result_review', 'dbg_code_gate'}
    assert set(mw.BADGE_POLICY) <= ids
    allc = {'source read', 'source edit', 'cargo', 'gpu exec', 'check verdict', 'repo-root search'}
    rd = {'source read', 'repo-root search'}
    assert mw.BADGE_POLICY == {
        'implement': allc, 'fix_implement': allc, 'dbg_debug': {'source read', 'source edit', 'cargo', 'gpu exec'},
        'plan': rd, 'gguf': rd, 'fix_plan': rd,
        'code_review': {'check verdict'}, 'result_review': {'check verdict'}, 'dbg_code_gate': {'check verdict'}}
    src = (HERE.parent / 'scripts' / 'main_work.py').read_text(encoding='utf-8')
    assert 'GRACE' not in src.upper().replace('GRACE 0', '')


def test_handback_of_none_ended_other_agent():
    impl = ag('aaaaaaaa11', 'implement', [[1000, None]], t1=1100)
    res = ag('rrrrrrrr33', 'research', [[1010, None]], t1=1050)
    assert run([impl, res], act('implement', impl), 1080) == (None, 'handback of research at 00:17:30 inside the window')


def test_running_other_agent_inside_bound_is_open_not_handback():
    impl = ag('aaaaaaaa11', 'implement', [[1000, None]], t1=1100)
    res = ag('rrrrrrrr33', 'research', [[1010, None]], t1=1070, running=True)
    node, why = run([impl, res], act('implement', impl), 1080)
    assert node is None and why == 'ambiguous: 2 open (implement, research)'


def test_lone_implement_badges_every_class():
    for cls in ('source read', 'source edit', 'cargo', 'gpu exec', 'check verdict', 'repo-root search'):
        assert run([IMPL], act('implement', IMPL), T0 + 50, cls) == ('implement', 'only open act aaaaaaaa implement, class ' + cls)


def test_gap_after_t1_has_no_grace():
    node, why = run([IMPL], act('implement', IMPL), T0 + 105)
    assert node is None and why == 'no open act: implement ended 5s earlier'


def test_before_first_act():
    assert run([IMPL], act('implement', IMPL), T0 - 5) == (None, 'no open act: before the first act')


def test_two_open_is_ambiguous():
    node, why = run([IMPL, RES], acts_of(('implement', IMPL)), T0 + 20)
    assert node is None and why == 'ambiguous: 2 open (implement, research)'


def test_lone_non_node_agent():
    node, why = run([RES], {}, T0 + 20)
    assert node is None and why == 'open agent research is not a stage act'


def test_plan_policy():
    a = act('plan', PLAN)
    assert run([PLAN], a, T0 + 5, 'source read')[0] == 'plan'
    assert run([PLAN], a, T0 + 5, 'repo-root search')[0] == 'plan'
    assert run([PLAN], a, T0 + 5, 'source edit') == (None, 'plan does not badge source edit')
    assert run([PLAN], a, T0 + 5, 'cargo') == (None, 'plan does not badge cargo')


def test_code_review_policy():
    cr = ag('cccccccc44', 'check', [[T0, T0 + 100]])
    a = act('code_review', cr)
    assert run([cr], a, T0 + 5, 'check verdict')[0] == 'code_review'
    assert run([cr], a, T0 + 5, 'source read') == (None, 'code_review does not badge source read')


@pytest.mark.parametrize('nid,typ', [('smoke', 'runner'), ('plan_review', 'red-team'), ('full', 'runner'), ('finish', 'runner')])
def test_no_badge_stages(nid, typ):
    a = ag('dddddddd55', typ, [[T0, T0 + 100]])
    for cls in ('source read', 'cargo', 'check verdict'):
        node, why = run([a], act(nid, a), T0 + 5, cls)
        assert node is None and why == '%s does not badge %s' % (nid, cls)


def test_debug_in_window_only():
    d = ag('eeeeeeee66', 'debug', [[T0, T0 + 100]])
    a = act('dbg_debug', d)
    assert run([d], a, T0 + 50, 'source edit')[0] == 'dbg_debug'
    assert run([d], a, T0 + 101, 'source edit') == (None, 'no open act: dbg_debug ended 1s earlier')


def test_user_message_in_window_before_the_call():
    node, why = run([IMPL], act('implement', IMPL), T0 + 50, events=[(T0 + 30, 'message')])
    assert node is None and why.startswith('user input at ') and why.endswith(' inside the window')
    assert run([IMPL], act('implement', IMPL), T0 + 50, events=[(T0 - 1, 'message')])[0] == 'implement'
    assert run([IMPL], act('implement', IMPL), T0 + 50, events=[(T0 + 60, 'interrupt')])[0] == 'implement'  # after the call


def test_denied_call_keeps_its_reason_and_never_badges():
    assert run([IMPL], act('implement', IMPL), T0 + 50, denied=True, why='denied by headless-main-gate') == (
        None, 'denied by headless-main-gate')


def test_point_main_acts_never_open_a_window():
    # only agents are passed: a MAIN-detected act (point act) is not an agent, so nothing is open
    assert run([], {'smoke': [dict(aid='MAIN', t=T0 + 50)]}, T0 + 50) == (None, 'no open act: before the first act')


def test_running_agent_open_until_the_bound():
    r = ag('ffffffff77', 'implement', [[T0, None]], t1=T0 + 100, running=True)
    a = act('implement', r)
    assert run([r], a, T0 + 100 + P - 1)[0] == 'implement'
    node, why = run([r], a, T0 + 100 + P + 10)
    assert node is None and why == 'no open act: implement ended %ds earlier' % (P + 10)
    idle = ag('ffffffff77', 'implement', [[T0, None]], t1=T0 + 100, running=False)
    assert run([idle], act('implement', idle), T0 + 150)[1] == 'no open act: implement ended 50s earlier'


def test_resumed_agent_idle_gap():
    r = ag('gggggggg88', 'implement', [[T0, T0 + 50], [T0 + 200, T0 + 300]])
    a = act('implement', r)
    node, why = run([r], a, T0 + 100)
    assert node is None and why == 'no open act: implement ended 50s earlier'
    assert run([r], a, T0 + 250)[0] == 'implement'


def test_other_agents_handback_in_window():
    res = ag('rrrrrrrr33', 'research', [[T0 + 10, T0 + 50]])
    node, why = run([IMPL, res], acts_of(('implement', IMPL)), T0 + 80)
    assert node is None and why.startswith('handback of research at ') and why.endswith(' inside the window')
    # research ended before the implement window opened -> not in the window
    late = ag('aaaaaaaa11', 'implement', [[T0 + 60, T0 + 200]])
    assert run([late, res], acts_of(('implement', late)), T0 + 80)[0] == 'implement'


def test_outside_repo_not_executed_escalation_record():
    a = act('implement', IMPL)
    assert run([IMPL], a, T0 + 50, 'outside the repo') == (None, 'outside the repo')
    assert run([IMPL], a, T0 + 50, 'source read', denied=True, why='rejected by the user') == (None, 'rejected by the user')
    cr = ag('cccccccc44', 'check', [[T0, T0 + 100]])
    assert run([cr], act('code_review', cr), T0 + 5, 'escalation record') == (None, 'code_review does not badge escalation record')


def test_user_message_after_segment_start_of_resumed_agent():
    r = ag('gggggggg88', 'implement', [[T0, T0 + 50], [T0 + 200, T0 + 300]])
    node, why = run([r], act('implement', r), T0 + 250, events=[(T0 + 100, 'message')])  # before the open segment: ignored
    assert node == 'implement'
    node, why = run([r], act('implement', r), T0 + 250, events=[(T0 + 210, 'message')])
    assert node is None and why.startswith('user input at ')


# ---------------------------------------------------------------- hra_lib segments

def _write_agent(tmp_path, recs):
    f = tmp_path / 'agent-x.jsonl'
    f.write_text(mf._jl(recs), encoding='utf-8')
    return hra_lib._load_agent('x', f, {})


def _end_turn(t, mid):
    r = mf._asst(t, mid, [{'type': 'text', 'text': 'done'}])
    r['message']['stop_reason'] = 'end_turn'
    return r


def test_hra_segments_two_turns(tmp_path):
    recs = [mf._user(T0, 'go'), mf._asst(T0 + 5, 'm1', [mf._tu('t1', 'Bash', command='x')]), mf._result(T0 + 6, 't1', 'ok'),
            _end_turn(T0 + 10, 'm2'), mf._user(T0 + 100, 'again'), _end_turn(T0 + 120, 'm3')]
    a = _write_agent(tmp_path, recs)
    assert [[round(s - T0), None if e is None else round(e - T0)] for s, e in a.segments] == [[0, 10], [100, 120]]


def _hb_result(t, tid):
    r = mf._result(t, tid, 'handed back')
    r['toolEndsTurn'] = True
    return r


def _segs(a):
    return [[round(s - T0), None if e is None else round(e - T0)] for s, e in a.segments]


def test_hra_segments_handback_tool_ends_turn(tmp_path):
    recs = [mf._user(T0, 'go'), mf._asst(T0 + 5, 'm1', [mf._tu('t1', 'SubagentHandback', message='x')]),
            _hb_result(T0 + 6, 't1'), mf._user(T0 + 100, 'again'), _end_turn(T0 + 120, 'm2')]
    assert _segs(_write_agent(tmp_path, recs)) == [[0, 6], [100, 120]]


def test_hra_segments_two_handbacks(tmp_path):
    recs = [mf._user(T0, 'go'), mf._asst(T0 + 5, 'm1', [mf._tu('t1', 'SubagentHandback', message='x')]),
            _hb_result(T0 + 6, 't1'), mf._user(T0 + 30, 'more'),
            mf._asst(T0 + 70, 'm2', [mf._tu('t2', 'SubagentHandback', message='y')]), _hb_result(T0 + 71, 't2')]
    assert _segs(_write_agent(tmp_path, recs)) == [[0, 6], [30, 71]]


def test_hra_segments_no_turn_end(tmp_path):
    a = _write_agent(tmp_path, [mf._user(T0, 'go'), mf._asst(T0 + 5, 'm1', [mf._tu('t1', 'Bash', command='x')])])
    assert [[round(s - T0), e] for s, e in a.segments] == [[0, None]]


# ---------------------------------------------------------------- sim snapshot

def test_sim_snapshot_attribution(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    t0 = sim.t
    sim.agent('implement', 'SUBTASK: t1\nWP-BRIEF: .laiath/tasks/%s/wp/WP1.md' % hs.TASK, [('Edit', dict(file_path='f1.rs'))],
              handback='WP1 done', dur=60.0)
    sim.main.append(mf._asst(t0 + 20, 'mmr1', [mf._tu('tu_r1', 'Read', file_path='laiath/crates/x.rs')], cc=300))
    sim.main.append(mf._result(t0 + 21, 'tu_r1', 'ok'))
    sim.main.append(mf._asst(t0 + 200, 'mmr2', [mf._tu('tu_r2', 'Read', file_path='laiath/crates/y.rs')], cc=300))
    sim.main.append(mf._result(t0 + 201, 'tu_r2', 'ok'))
    _p, snap = tpos._snap(sim, tmp_path)
    nodes, _ed = tpos._parts(snap)
    items = snap['flow']['main_work']['items']
    assert len(items) == 2 and all(i['why'] for i in items)
    assert sum(n['hands_on'] for n in nodes.values() if not n.get('external')) <= nodes['main_agent']['hands_on']
    by_t = sorted(items, key=lambda i: i['t'])
    assert by_t[0]['node'] == 'implement' and by_t[1]['node'] is None
    assert nodes['implement']['hands_on'] == 1 and nodes['main_agent']['hands_on'] == 2


# ---------------------------------------------------------------- Prep stage (plan.md §6.7, WP5a1)

_PREP_FLOW = json.loads((HERE.parent / 'scripts' / 'flow.json').read_text(encoding='utf-8'))
_PREP_RUN = hs.TASKRUN
_PREP_ROW = 'C01 prep gpu FAIL 9 /work/p/C01.log\ngate_ready=false'


def _prep_sim(tmp_path, name='w'):
    """Plan + one implement WP, C01 = a prep case (PASS), C02 = a tier0 case (not run)."""
    sim = hs.Sim(tmp_path / name, elapsed=6000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.case(1, tier='prep', outcome='PASS', state='fresh')
    sim.case(2, tier='smoke', outcome=None, state='not_run')
    return sim


def _prep_started(sim, case, tier, back=5):
    sim.runs.append(dict(case=case, outcome='PASS', commit='abc123', tier=tier, machine='gpu', duration_s=10,
                         tree='t', timestamp=mf._iso(sim.t - back)))


def _prep_nodes(sim, tmp_path):
    tmp_path.mkdir(parents=True, exist_ok=True)
    _p, snap = tpos._snap(sim, tmp_path)
    return tpos._parts(snap)


def test_prep_node_in_implement_loop():
    ids = [n['id'] for n in _PREP_FLOW['nodes']]
    nodes = {n['id']: n for n in _PREP_FLOW['nodes']}
    # the node list order is unchanged (it drives skipped / recovered states); the x order is the loop: build_ult, prep, code_review
    assert ids.index('code_review') + 1 == ids.index('prep') and ids.index('prep') + 1 == ids.index('smoke')
    prep = nodes['prep']
    assert (prep['label'], prep['group'], prep['optional'], prep['needs_testset']) == ('Prep', 'main', True, True)
    assert prep['committed_tiers'] == ['prep']
    assert [nodes[k]['x'] for k in ('implement', 'build_ult', 'prep', 'code_review', 'smoke', 'full', 'tier2', 'result_review', 'finish')] == [5, 6, 7, 8, 9, 10, 11, 12, 13]
    assert nodes['dbg_fix_verify']['x'] == 8  # the debug row keeps its x
    assert all('--tier prep' in d['bash_re'] or d.get('span') == ['prep'] for d in prep['detect'])
    assert sorted(d['agent'] for d in prep['detect']) == ['MAIN', 'MAIN', 'runner', 'runner']
    assert 'prep' in nodes['implement']['detect'][0]['unless_later']
    excl = next(d['exclude_re'] for d in nodes['plan_review']['detect'] if d.get('exclude_re'))
    assert 'smoke|full|prep)' in excl
    edges = {(e['from'], e['to']): e['kind'] for e in _PREP_FLOW['edges']}
    assert ('prep', 'code_review') not in edges  # prep only proves an earlier phase: the review follows the last Build+ULT
    for k, kind in [(('build_ult', 'prep'), 'next'), (('build_ult', 'code_review'), 'next'), (('prep', 'implement'), 'return'),
                    (('prep', 'dbg_debug'), 'fail'), (('code_review', 'smoke'), 'next')]:
        assert edges[k] == kind, k


def test_flow_phase_loop_edges_positions():
    loop = {'implement', 'build_ult', 'prep', 'code_review'}
    es = [e for e in _PREP_FLOW['edges'] if e['from'] in loop and e['to'] in loop]
    assert sorted((e['from'], e['to']) for e in es) == sorted(
        [('implement', 'build_ult'), ('build_ult', 'prep'), ('prep', 'implement'), ('build_ult', 'code_review')])
    assert [e['phase_open'] for e in es if (e['from'], e['to']) == ('prep', 'implement')] == [True]
    assert not [e for e in es if (e['from'], e['to']) != ('prep', 'implement') and e.get('phase_open')]
    x = {n['id']: n['x'] for n in _PREP_FLOW['nodes'] if n['id'] in loop}
    assert x == {'implement': 5, 'build_ult': 6, 'prep': 7, 'code_review': 8}


def test_review_after_prep_via_build_ult(tmp_path):
    # the code review that follows Build+ULT and a green prep sweep is credited through build_ult -> code_review
    assert ('prep', 'code_review') not in {(e['from'], e['to']) for e in _PREP_FLOW['edges']}
    sim = _prep_sim(tmp_path)
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP-BUILD-ULT-1.md', [('Bash', dict(command='echo u1'))],
              handback='stage done')
    sim.runner(f'{_PREP_RUN} --tier prep', handback='exit 0')
    hs._review_ok(sim)
    nodes, ed = _prep_nodes(sim, tmp_path)
    assert (nodes['build_ult']['runs'], nodes['prep']['runs'], nodes['code_review']['runs']) == (1, 1, 1)
    assert ('prep', 'code_review') not in ed
    assert ed[('build_ult', 'code_review')]['count'] == 1 and ed[('build_ult', 'code_review')]['state'] != 'idle'
    # fix-loop variant (RT-7): a failed prep sweep, the debug fix, MAIN promote + commit, then the review: still build_ult -> code_review
    sim = _prep_sim(tmp_path, 'fl')
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP-BUILD-ULT-1.md', [('Bash', dict(command='echo u1'))],
              handback='stage done')
    sim.runner(f'{_PREP_RUN} --tier prep', handback='prep FAIL', results=_PREP_ROW)
    sim.agent('debug', 'debug C01 failure' + chr(10) + 'Observed: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C01'))
    sim.main_bash(f'python .laiath/scripts/validation_status.py promote .laiath/tasks/{hs.TASK} --target C01 && git commit -m fix')
    hs._review_ok(sim)
    _nodes, ed = _prep_nodes(sim, tmp_path / 'fl_out')
    assert ed[('build_ult', 'code_review')]['count'] == 1
    assert ('prep', 'code_review') not in ed


def test_prep_sweep_attributed_to_prep(tmp_path):
    sim = _prep_sim(tmp_path)
    sim.runner(f'{_PREP_RUN} --tier prep', handback='exit 0')
    nodes, _ed = _prep_nodes(sim, tmp_path)
    assert (nodes['prep']['runs'], nodes['prep']['fails']) == (1, 0)
    assert nodes['prep']['state'] not in ('idle', 'failed', 'skipped')
    assert nodes['smoke']['runs'] == 0


def test_prep_named_case_attributed_to_prep(tmp_path):
    # a named run of the prep case C01 lands on Prep (its testset tier, via committed_tiers); a named run of the tier0 case C02 does not
    sim = _prep_sim(tmp_path)
    sim.runner(f'{_PREP_RUN} C01', handback='exit 0')
    _prep_started(sim, 'C01', 'prep')
    nodes, _ed = _prep_nodes(sim, tmp_path / 'a')
    assert (nodes['prep']['runs'], nodes['prep']['fails']) == (1, 0)
    assert nodes['smoke']['runs'] == 0 and nodes['prep']['state'] not in ('idle', 'skipped')
    sim.runner(f'{_PREP_RUN} C02', handback='exit 0')
    _prep_started(sim, 'C02', 'smoke')
    nodes2, _ed2 = _prep_nodes(sim, tmp_path / 'b')
    assert nodes2['prep']['runs'] == 1


def test_prep_sweep_fail_routed_to_prep(tmp_path):
    sim = _prep_sim(tmp_path)
    sim.runner(f'{_PREP_RUN} --tier prep', handback='prep FAIL', results=_PREP_ROW)
    sim.agent('debug', 'debug C01 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C01'))
    nodes, ed = _prep_nodes(sim, tmp_path)
    assert (nodes['prep']['runs'], nodes['prep']['fails'], nodes['prep']['state']) == (1, 1, 'failed')
    assert nodes['smoke']['fails'] == 0 and nodes['smoke']['runs'] == 0
    assert ed[('prep', 'dbg_debug')]['count'] == 1
