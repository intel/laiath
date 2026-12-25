# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""L24/L08 (WP16): debug graph tree nodes / `now` (collector) and the SVG graph + per-problem click-through (page)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402

sys.path.insert(0, str(hs.SERVER.parent))
import problems  # noqa: E402

NEEDS_CHROME = pytest.mark.skipif(not hs.CHROME.exists(), reason='Chrome not installed')
SHOTS = Path(__file__).resolve().parents[4] / '.laiath' / 'tmp' / 'shots'


def _graph(tmp_path, exps, **extra):
    p = tmp_path / 'debug-graph.json'
    p.write_text(json.dumps(dict(bug='bug C04', experiments=exps, **extra)), encoding='utf-8')
    ctx = SimpleNamespace(warnings=[])
    g = problems._one_graph(ctx, p)
    assert g is not None and not ctx.warnings
    return g


def _by_kind(g, kind):
    return [n for n in g['nodes'] if n['kind'] == kind]


def test_shared_hypothesis_one_node_and_tree_shape(tmp_path):
    g = _graph(tmp_path, [dict(id='e1', hypothesis=' h1 ', status='done', conclusion='CONFIRMED yes', technique='t', layer='L'),
                          dict(id='e2', hypothesis='h1', status='done'),
                          dict(id='e3', status='pending')], branch='br', problem_ids=['C04'])
    bug, hyps, exps = _by_kind(g, 'bug')[0], _by_kind(g, 'hypothesis'), _by_kind(g, 'experiment')
    assert bug['parent'] is None and bug['sub'] == 'br C04'
    assert [h['label'] for h in hyps] == ['h1', '(no hypothesis)'] and all(h['parent'] == 'bug' for h in hyps)
    assert [e['parent'] for e in exps] == [hyps[0]['id'], hyps[0]['id'], hyps[1]['id']]
    assert exps[0]['sub'] == 't · L' and exps[0]['conclusion'] == 'CONFIRMED' and exps[0]['note'] == 'yes'
    for n in g['nodes']:
        assert {'id', 'parent', 'label', 'tooltip', 'status', 'kind', 'sub', 'cmd', 'conclusion', 'note'} <= set(n)


def test_conclusion_parsing_and_truncation(tmp_path):
    g = _graph(tmp_path, [dict(id='a', status='done', conclusion='refuted: x'),
                          dict(id='b', status='done', conclusion='looks fine to me'),
                          dict(id='c', status='failed', failure_reason='boom ' * 40, command='c' * 90)])
    a, b, c = _by_kind(g, 'experiment')
    assert a['conclusion'] == 'REFUTED' and a['note'] == 'x'
    assert b['conclusion'] is None and b['note'] == 'looks fine to me'
    assert c['conclusion'] is None and len(c['note']) == 80 and len(c['cmd']) == 60


def test_hypothesis_status(tmp_path):
    def hs_of(exps):
        return _by_kind(_graph(tmp_path, exps), 'hypothesis')[0]['status']
    assert hs_of([dict(id='a', hypothesis='h', status='done', conclusion='CONFIRMED'),
                  dict(id='b', hypothesis='h', status='running')]) == 'confirmed'
    assert hs_of([dict(id='a', hypothesis='h', status='done', conclusion='REFUTED'),
                  dict(id='b', hypothesis='h', status='failed')]) == 'refuted'
    assert hs_of([dict(id='a', hypothesis='h', status='done', conclusion='REFUTED'),
                  dict(id='b', hypothesis='h', status='running')]) == 'open'
    assert hs_of([dict(id='a', hypothesis='h', status='done')]) == 'open'
    D = lambda *cs: [dict(id=f'k{i}', hypothesis='h', status='done', conclusion=c) for i, c in enumerate(cs)]
    assert hs_of(D('REFUTED', 'SUPPORTED')) == 'open'  # RT-5: last SUPPORTED/REFUTED kid decides
    assert hs_of(D('SUPPORTED')) == 'open'
    assert hs_of(D('SUPPORTED', 'REFUTED')) == 'refuted'


def test_now_text(tmp_path):
    n = _graph(tmp_path, [dict(id='a', status='done', conclusion='CONFIRMED z'),
                          dict(id='b', status='running', command='run it'), dict(id='c', status='pending')])['now']
    assert n['running'] == ['b'] and n['pending'] == ['c'] and n['last'] == 'a' and n['text'] == 'running b: run it'
    n = _graph(tmp_path, [dict(id='a', status='done'), dict(id='c', status='pending'), dict(id='d', status='pending')])['now']
    assert n['text'] == 'waiting: 2 pending (c, d)' and n['running'] == []
    n = _graph(tmp_path, [dict(id='a', status='done', conclusion='REFUTED q'), dict(id='b', status='done')])['now']
    assert n['text'] == 'last: b done' and n['last'] == 'b'
    n = _graph(tmp_path, [dict(id='a', status='done', conclusion='REFUTED q')])['now']
    assert n['text'] == 'last: a REFUTED'
    n = _graph(tmp_path, [])['now']
    assert n == dict(running=[], pending=[], last=None, text='no experiments')


def test_now_file_order_with_interleaved_hypotheses(tmp_path):
    n = _graph(tmp_path, [dict(id='exp-1', hypothesis='A', status='done', conclusion='REFUTED a'),
                          dict(id='exp-2', hypothesis='B', status='done', conclusion='REFUTED b'),
                          dict(id='exp-3', hypothesis='A', status='done', conclusion='CONFIRMED c')])['now']
    assert n['last'] == 'exp-3' and n['text'] == 'last: exp-3 CONFIRMED'
    n = _graph(tmp_path, [dict(id='p1', hypothesis='A', status='pending'), dict(id='p2', hypothesis='B', status='pending'),
                          dict(id='p3', hypothesis='A', status='pending')])['now']
    assert n['pending'] == ['p1', 'p2', 'p3']


@pytest.fixture(scope='module')
def dom(tmp_path_factory):
    base = tmp_path_factory.mktemp('graph')
    cache = {}

    def get(name, click=-1):
        key = (name, click)
        if key not in cache:
            root = base / name
            if not root.exists():
                sim = hs.build_scenario(name, root)
                out = base / (name + '_out')
                r = subprocess.run([sys.executable, str(hs.SERVER), '--once', '--out', str(out), *sim.args()],
                                   capture_output=True, text=True, timeout=120)
                assert r.returncode == 0, r.stderr
            wd = base / f'{name}_{click}'
            d = hs.dom_probe(base / (name + '_out') / 'snapshot.json', wd, click_row=click)
            assert d is not None and d['errors'] == []
            try:  # best-effort copy for eyeballing
                SHOTS.mkdir(parents=True, exist_ok=True)
                shutil.copy(wd / 'probe.png', SHOTS / f'r2_WP16_{name.lower()}_click{click}.png')
            except OSError:
                pass
            cache[key] = d
        return cache[key]
    return get


@NEEDS_CHROME
def test_dom_s4_svg_graph(dom):
    d = dom('S4')['dg']
    assert d['svg'] and 'debug agent now: running' in d['text']
    assert d['nodes'] == 6 and d['kinds'].count('n-exp') == 3 and d['kinds'].count('n-hyp') == 2
    assert 'grey' not in d['cls']


@NEEDS_CHROME
def test_dom_s11_click_leaves_current_graph(dom):
    # CURRENT always shows the live problem's graph; a row click only selects the SNAPSHOT pane (test_harness_monitor_panes)
    d = dom('S11', 1)
    assert 'problem #3' in d['dg']['text'] and 'grey' not in d['dg']['cls'] and 'C04 wrong output' in d['dg']['text']
    assert 'sel' in d['tables']['t-prob'][1]['cls'] and 'sel' not in d['tables']['t-prob'][0]['cls']
    d = dom('S11')  # no click: the live (fixing) problem's graph
    assert 'problem #3' in d['dg']['text'] and 'grey' not in d['dg']['cls']
    assert 'dg-exec' in d['tables']['t-prob'][0]['cls']


@NEEDS_CHROME
def test_dom_s9c_bug_root_inside_capped_view(dom):
    d = dom('S9c')['dg']
    assert d['bugTop'] is not None and d['bugTop'] < 10 * 44


@NEEDS_CHROME
def test_dom_s13_zero_experiment_bug_root_not_clipped(dom):
    d = dom('S13')['dg']
    assert d['kinds'] == ['n-bug'] and d['bugTop'] >= 0


@NEEDS_CHROME
def test_dom_s5_archived_graph_shows_stopped(dom):
    d = dom('S5')['dg']
    assert 'grey' not in d['cls'] and 'archived' in d['text']  # the newest graph is never greyed
    assert 'debug agent stopped: e3 was running' in d['text'] and 'STOPPED' in d['text']
    assert 'RUNNING' not in d['text'] and 'now: running' not in d['text']


@NEEDS_CHROME
def test_dom_s9d_long_labels_truncated_with_title(dom):
    d = dom('S9d')
    assert '…' in d['dg']['text'] and d['dgTitled'] >= 1


@NEEDS_CHROME
def test_dom_s9a_drift_banner_collapsed(dom):
    d = dom('S9a')
    assert d['bannerLines'] <= 3 and 'MISSING-FILE' in ' '.join(d['banner']) and 'show all' in ' '.join(d['banner'])
    assert 'MISSING-ANCHOR' not in ' '.join(d['banner'])


@NEEDS_CHROME
def test_dom_s8b_timeout_marks_elapsed_red(dom):
    c = dom('S8b')['cardCls']
    assert 'bad' in c['elapsed'] and 'bad' not in c['cost']


def _exp(g):
    return {n['id'][4:]: n for n in _by_kind(g, 'experiment')}


def test_experiment_what_title_fallback(tmp_path):
    g = _exp(_graph(tmp_path, [
        dict(id='t1', hypothesis='shared', title='my title', command='cmd-a'),
        dict(id='t2', hypothesis='shared', title='x' * 100, command='cmd-b'),
        dict(id='t3', hypothesis='shared', title='   ', command='cmd-c'),
        dict(id='t4', hypothesis='shared', title=['x'], command='cmd-d'),
        dict(id='s1', hypothesis='a' * 15, command='c' * 90),
        dict(id='s2', hypothesis='b' * 40, command='c' * 90)]))
    assert g['t1']['what'] == 'my title'
    assert len(g['t2']['what']) == 80 and g['t2']['what'].endswith('…')
    assert g['t3']['what'] == 'cmd-c' and g['t4']['what'] == 'cmd-d'  # RT-62
    assert g['s1']['what'] == ('c' * 90)[:60]
    assert g['s2']['what'] == problems._trunc('b' * 40)  # RT-57

    shared = '"$CLAUDE_CODE_EXECPATH"'  # RT-58: literal copies of the real V13 debug-graph rows
    run = 'python .laiath/scripts/validation_status.py run .laiath/tasks/10-17-harness-scope-stage V13'
    real = _exp(_graph(tmp_path, [
        dict(id='exp-v13-canary', hypothesis='H1: driver failure is CLI discovery only; nested claude -p with inherited env works',
             command=shared + " -p 'Reply with the single word OK.' --model haiku --output-format json"),
        dict(id='exp-v13-fix-r1', hypothesis='fix-verify run 1: find_claude() falls back to CLAUDE_CODE_EXECPATH; live scope stage runs and V13 passes', command=run),
        dict(id='exp-v13-fix2-r1', hypothesis='fix-verify run 1 after scope.md requires-wording fix: the KV deliverable in the GDN component records requires on the GDN deliverable; V13 passes', command=run),
        dict(id='exp-v13-fix3-r1', hypothesis='fix-verify run 1 after scope.md sibling-part split rule: agent writes separate KV and GDN deliverables in one include component, KV requires GDN with evidence; V13 passes', command=run)]))
    w = [n['what'] for n in real.values()]
    assert len(set(w)) == 4 and run[:60] not in w and len({x[:60] for x in w}) == 4

    pair = _exp(_graph(tmp_path, [dict(id='p-r1', hypothesis='same', command='c' * 90),
                                  dict(id='p-r2', hypothesis='same', command='c' * 90)]))
    assert all(n['what'] == ('c' * 90)[:60] for n in pair.values())

    n = _graph(tmp_path, [dict(id='r', status='running', title='T-NOW', command='c')])['now']
    assert 'T-NOW' in n['text']  # RT-59
    g = _exp(_graph(tmp_path, [dict(id='a', hypothesis='sh', command='c-one'), dict(id='b', hypothesis='sh', command='c-two'),
                               dict(id='c')]))
    assert g['a']['what'] == 'c-one' and g['b']['what'] == 'c-two' and g['c']['what'] is None
    gg = _graph(tmp_path, [dict(id='x', hypothesis='h' * 40, technique='tq', command='cm', title='T')])
    x = _exp(gg)['x']
    assert x['cmd'] == 'cm' and x['label'] == 'x tq' and x['sub'] == 'tq' and 'what' in x
    assert 'title: T' in x['tooltip']


def test_debug_md_title_duty():
    text = (Path(__file__).resolve().parents[4] / '.claude' / 'agents' / 'debug.md').read_text(encoding='utf-8')
    i = text.index('"bug": "<short description>"')
    start = text.rindex('```json', 0, i) + len('```json')
    schema = json.loads(text[start:text.index('```', start)])
    exp = schema['experiments'][0]
    assert exp['title'].startswith('<optional')
    own = text[text.index('Field ownership'):]
    assert any('title' in ln and 'debug writes' in ln for ln in own.replace('\n  ', ' ').split('\n'))
    for k in ('id', 'hypothesis', 'title', 'command', 'technique', 'layer', 'status', 'conclusion', 'failure_reason', 'covers'):
        assert k in exp, k


@NEEDS_CHROME
def test_dom_s11_experiment_row_what(dom, tmp_path):
    d = dom('S11', 1)
    assert d['dgExpSub'] == ['T-SENTINEL try cold cache', 'run C04 --no-cache', 'run C04 --tile 16']
    root = tmp_path / 'S11'
    sim = hs.build_scenario('S11', root)
    out = tmp_path / 'out'
    r = subprocess.run([sys.executable, str(hs.SERVER), '--once', '--out', str(out), *sim.args()],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    snap = json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))
    n = 0

    def strip(o):
        nonlocal n
        if isinstance(o, dict):
            if o.pop('what', None) is not None:
                n += 1
            for v in o.values():
                strip(v)
        elif isinstance(o, list):
            for v in o:
                strip(v)
    strip(snap)
    assert n >= 3
    sp = tmp_path / 'old.json'
    sp.write_text(json.dumps(snap), encoding='utf-8')
    d2 = hs.dom_probe(sp, tmp_path / 'old_wd', click_row=1)
    assert d2 is not None and d2['errors'] == []
    assert d2['dgExpSub'] == ['run C04 --cold-cache', 'run C04 --no-cache', 'run C04 --tile 16']


def test_supported_conclusion(tmp_path):
    a, = _by_kind(_graph(tmp_path, [dict(id='a', status='done', conclusion='supported: next defect')]), 'experiment')
    assert a['conclusion'] == 'SUPPORTED' and a['note'] == 'next defect'


def test_conclusion_colors_static():
    t = (Path(hs.SERVER).parent / 'static' / 'index.html').read_text(encoding='utf-8')
    assert '.cb-SUPPORTED{fill:#9acd32}' in t and ':is(#dg,#dg-snap) .dgedge.c-SUPPORTED{stroke:#9acd32}' in t
    assert "['SUPPORTED','#9acd32']" in t
    assert '.cb-REFUTED{fill:#a05550}' in t and "['REFUTED','#a05550']" in t


def test_debug_md_supported_duty():
    agents_dir = Path(__file__).resolve().parents[4] / '.claude' / 'agents'
    text = '\n'.join(
        p.read_text(encoding='utf-8')
        for p in (agents_dir / 'debug.md', agents_dir / 'references' / 'debug-modes-and-handoffs.md')
        if p.is_file()
    )
    i = text.index('"bug": "<short description>"')
    start = text.rindex('```json', 0, i) + len('```json')
    exp = json.loads(text[start:text.index('```', start)])['experiments'][0]
    assert 'SUPPORTED' in exp['conclusion'] and 'REFUTED' in exp['conclusion']
    flat = ' '.join(text.split())
    assert 'REFUTED` = the root-cause direction is ruled out' in flat
    assert 'SUPPORTED` = the direction holds but this attempt is not passing yet' in flat
    assert 'CONFIRMED|UNCONFIRMED|REFUTED' in text


@NEEDS_CHROME
def test_dom_supported_badge(tmp_path):
    root = tmp_path / 'S11'
    sim = hs.build_scenario('S11', root)
    out = tmp_path / 'out'
    r = subprocess.run([sys.executable, str(hs.SERVER), '--once', '--out', str(out), *sim.args()],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    snap = json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))
    n = 0

    def mut(o):
        nonlocal n
        if isinstance(o, dict):
            if o.get('kind') == 'experiment' and o.get('id') == 'exp:b2':
                o['conclusion'] = 'SUPPORTED'
                n += 1
            for v in o.values():
                mut(v)
        elif isinstance(o, list):
            for v in o:
                mut(v)
    mut(snap)
    assert n >= 1
    sp = tmp_path / 'sup.json'
    sp.write_text(json.dumps(snap), encoding='utf-8')
    d = hs.dom_probe(sp, tmp_path / 'sup_wd', click_row=1)
    assert d is not None and d['errors'] == []
    t = d['dg']['text']
    assert t.count('SUPPORTED') >= 2 and t.count('REFUTED') >= 2  # badge + legend each
