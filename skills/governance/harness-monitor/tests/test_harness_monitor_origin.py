# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP45: every agent step shows where it came from (flow continuity), off-route starts are flagged, text stays in its box."""
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import flow_state  # noqa: E402
import harness_sim as hs  # noqa: E402

NEEDS_CHROME = pytest.mark.skipif(not hs.CHROME.exists(), reason='Chrome not installed')
REPLAY = Path(os.environ.get('HM_J60_REPLAY') or Path(__file__).resolve().parents[4] / '.laiath' / 'tmp' / 'j60dbg' / 'replay1')


def _nodes(tmp_path, name):
    sim = hs.build_scenario(name, tmp_path / name)
    import subprocess
    out = tmp_path / (name + '_out')
    r = subprocess.run([sys.executable, str(hs.SERVER), '--once', '--out', str(out), *sim.args()], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    snap = json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))
    return snap, {n['id']: n for n in snap['flow']['nodes']}


def test_trigger_text_rules():
    e_next = {'kind': 'next', 'label': ''}
    e_fail = {'kind': 'fail', 'label': 'FAIL'}
    assert flow_state._trigger('x\nNEXT: plan V13 \u2014 TESTSET-WRONG prd.md:198-200 (plan.md:131 D8)', '', e_next, 'plan') == 'TESTSET-WRONG V13'
    assert flow_state._trigger('no next', 'blah', e_fail, 'debug') == 'FAIL'
    assert flow_state._trigger('', 'ctx\nWP-BRIEF: .laiath/tasks/t/wp/WP3.md', e_next, 'implement') == 'WP-BRIEF WP3'
    assert flow_state._trigger('', 'see wp/FIX7.md', e_next, 'implement') == 'FIX7 brief'
    assert flow_state._trigger('x\nNEXT: resume-debug E12 then CANNOT-FIX V13', '', {'kind': 'next', 'label': ''}, 'plan') == 'CANNOT-FIX V13'
    # a keyword in a debug / implement prompt boilerplate is not a trigger (only plan spawns and edge-less starts read it)
    assert flow_state._trigger('', 'handles TESTSET-WRONG too', e_next, 'debug') == ''


def test_regular_route_has_origin_and_no_off_route(tmp_path):
    _s, nd = _nodes(tmp_path, 'S14')
    assert nd['implement']['origin']['frm'] == 'plan_review' and not nd['implement']['origin']['off_route']
    # the latest Re-plan act is the L2-RT disposition spawn, which returns from Re-plan review (C-LOOP)
    assert nd['fix_plan']['origin']['frm'] == 'fix_plan_review' and nd['fix_plan']['origin']['trigger'] == 'red-team items / level-2'
    assert all(not n.get('origin', {}).get('off_route') for n in nd.values())
    assert 'origin' not in nd['smoke']  # runner acts keep the Runner box attribution


def test_off_route_plan_spawn_is_flagged(tmp_path):
    _s, nd = _nodes(tmp_path, 'S17')
    offs = {k: n['origin'] for k, n in nd.items() if n.get('origin', {}).get('off_route')}
    assert offs, 'the unrequested plan spawn was not flagged'
    o = next(iter(offs.values()))
    assert o['trigger'] == flow_state.NO_REQUEST and o['why']


def test_self_claimed_keyword_in_main_prompt_is_off_route(tmp_path):
    sim = hs.build_scenario('S17', tmp_path / 'S17v')
    sim.agent('plan', 'Plan it: TESTSET-WRONG C04 (fix the test set)', [('Edit', dict(file_path='plan.md'))], running=True)
    import subprocess
    out = tmp_path / 'v_out'
    r = subprocess.run([sys.executable, str(hs.SERVER), '--once', '--out', str(out), *sim.args()], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    nd = {n['id']: n for n in json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))['flow']['nodes']}
    trigs = [n['origin']['trigger'] for n in nd.values() if n.get('origin', {}).get('off_route')]
    assert any(t.startswith('main: TESTSET-WRONG C04') and t.endswith('(no open request names it)') for t in trigs), trigs


def test_negated_keyword_in_earlier_report_does_not_name_it(tmp_path):
    for report, off in (('Contract validity: holds, no contract-wrong', True), ('verdict: (`contract-wrong`)', False),
                        ('findings: (contract-wrong, no brief)', False), ('**`contract-wrong`: the contract is off**', False),
                        ('this is not contract-wrong', True), ('a non-contract-wrong finding', True)):
        sim = hs.build_scenario('S17', tmp_path / ('n%d' % int(off) + str(abs(hash(report)))))
        sim.agent('check', 'CHECK-MODE: review abc400', [('Read', dict(file_path='a.rs'))], handback=report)
        sim.agent('plan', 'Re-plan: contract-wrong', [('Edit', dict(file_path='plan.md'))], running=True)
        import subprocess
        out = tmp_path / ('o%d' % int(off) + str(abs(hash(report))))
        r = subprocess.run([sys.executable, str(hs.SERVER), '--once', '--out', str(out), *sim.args()], capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stderr
        nd = {n['id']: n for n in json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))['flow']['nodes']}
        trigs = [n['origin']['trigger'] for n in nd.values() if n.get('origin', {}).get('off_route')]
        assert any(t == 'main: contract-wrong (no open request names it)' for t in trigs) == off, (report, trigs)


def test_names_tok_negation():
    n = flow_state._names_tok
    assert not n('holds, no contract-wrong', 'contract-wrong', True)
    assert not n('(`no` `contract-wrong`)', 'contract-wrong', True) and not n('Never contract-wrong', 'contract-wrong', True)
    assert n('(`contract-wrong`)', 'contract-wrong', True) and n('(contract-wrong, no brief)', 'contract-wrong', True)
    assert n('no x\ncontract-wrong', 'contract-wrong', True) and n('no contract-wrong C04', 'C04', False)
    assert not n('Non-contract-wrong', 'contract-wrong', True)


@pytest.mark.skipif(not REPLAY.exists(), reason='#60 replay copy missing')
def test_j60_replay_1736_plan_spawn_origin_is_debug_testset_wrong_v13():
    c = REPLAY.as_posix()
    base = dict(dump=None, work=None, projects_dir=None, task_dir=None, issue='1490', build='60', run_url=None, env='use-remote-test-client',
                model='sonnet', timeout_h=10.0, cost_limit='100', out=None, interval=5, max_hours=None, artifacts=c + '/artifacts',
                home=c + '/home', laiath=c + '/laiath', now=1792172700.0,
                path_map='/work/laiath=%s/laiath,/work/home=%s/home,/work/artifacts=%s/artifacts' % (c, c, c))
    snap = collect.build_snapshot(collect.load_ctx(Namespace(**base)))
    nd = {n['id']: n for n in snap['flow']['nodes']}
    o = nd['fix_plan']['origin']
    assert (o['frm'], o['trigger'], o['off_route']) == ('dbg_debug', 'TESTSET-WRONG V13', False)
    assert nd['fix_plan']['off_routes'] == 0
    assert o['chain'][0].startswith('Re-plan') and 'TESTSET-WRONG V13' in o['chain'][0]


def _labels_inside(d):
    labs = d['origLabels']
    assert labs, 'no origin label drawn'
    for a in labs:
        assert a['x0'] >= a['bx0'] + 1 and a['x1'] <= a['bx1'] - 1 and a['y0'] >= a['by0'] and a['y1'] <= a['by1'], a
        assert a['t'].startswith(('from ', '\u26a0 from '))
    for ob in d.get('origBoxes', []):
        for p in d.get('origObst', []):
            assert not (ob['x0'] < p['x1'] and ob['x1'] > p['x0'] and ob['y0'] < p['y1'] and ob['y1'] > p['y0']), (ob, p)
    for i, a in enumerate(labs):
        for b in labs[i + 1:]:
            assert not (a['x0'] < b['x1'] and a['x1'] > b['x0'] and a['y0'] < b['y1'] and a['y1'] > b['y0']), (a, b)


@NEEDS_CHROME
@pytest.mark.parametrize('name', ['S14', 'S16', 'S17'])
def test_dom_origin_labels_inside_boxes_sim(name, tmp_path):
    snap, _nd = _nodes(tmp_path, name)
    p = tmp_path / (name + '_out') / 'snapshot.json'
    if name == 'S14':  # main-did-it pills on the origin boxes
        for n in snap['flow']['nodes']:
            if n.get('origin') and not n.get('external'):
                n['hands_on'] = 3
        p = tmp_path / 'pills.json'
        p.write_text(json.dumps(snap), encoding='utf-8')
    d = hs.dom_probe(p, tmp_path / 'probe')
    assert d is not None and d['errors'] == []
    _labels_inside(d)
    if name == 'S14':
        assert any(o['c'] == 'hbadge' for o in d['origObst']), 'no pill drawn'
    if name == 'S17':
        assert any(a['off'] and a['t'].startswith('\u26a0') and 'OFF-ROUTE' in a['title'] for a in d['origLabels'])


@NEEDS_CHROME
@pytest.mark.skipif(not REPLAY.exists(), reason='#60 replay copy missing')
def test_dom_origin_labels_inside_boxes_replay(tmp_path):
    import test_harness_monitor_sim as ts
    snap = ts._frozen_snap('HM_J60_COPY') if os.environ.get('HM_J60_COPY') else None
    if snap is None:
        pytest.skip('HM_J60_COPY unset')
    p = tmp_path / 'v.json'
    p.write_text(json.dumps(snap), encoding='utf-8')
    d = hs.dom_probe(p, tmp_path / 'probe')
    assert d is not None and d['errors'] == []
    _labels_inside(d)
