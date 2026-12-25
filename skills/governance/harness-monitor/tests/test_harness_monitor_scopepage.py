# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Page half of the Scope conclusions section: renderScope in a node stub DOM (task 10-18-harness-monitor-scope-section).

Node is required (no skips): V02's cmd fails when node is absent.
"""
import copy
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
HM = HERE.parent
SCRIPTS = HM / 'scripts'
INDEX = SCRIPTS / 'static' / 'index.html'
REPO = HERE.parents[3]
R17 = REPO / '.laiath' / 'scripts' / 'tests' / 'fixtures' / 'scope' / 'r17'
sys.path.insert(0, str(SCRIPTS))
import collect  # noqa: E402
import render_static  # noqa: E402

_STUB = r"""
const fs=require('fs'),vm=require('vm');
const html=fs.readFileSync(process.argv[1],'utf8');
const snap=html.match(/<script id="snapshot" type="application\/json">([\s\S]*?)<\/script>/)[1];
let js=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].pop()[1];
js=js.replace('window.__monitor={','window.__monitor={render:render,');
class N{constructor(t){this.tag=t;this.children=[];this.attrs={};this.style={};this._t='';this.className='';}
 appendChild(c){this.children.push(c);return c;} removeChild(c){this.children=this.children.filter(x=>x!==c);}
 querySelectorAll(){return [];} addEventListener(){}
 get firstChild(){return this.children[0]||null;} get lastChild(){return this.children[this.children.length-1]||null;}
 setAttribute(k,v){this.attrs[k]=String(v);} set textContent(v){this._t=String(v);this.children=[];}
 get textContent(){return this._t+this.children.map(c=>c.textContent).join('');}}
const ids={};['hdr','drift','flowwrap','leg-sub','t-sub','leg-vc','t-vc','t-vp','t-prob','t-ag','dg','scope'].forEach(i=>ids[i]=new N('div'));
ids.snapshot={textContent:snap};
const win={};
vm.runInNewContext(js,{document:{createElement:t=>new N(t),createElementNS:(n,t)=>new N(t),
 createTextNode:t=>{const n=new N('#');n._t=t;return n;},getElementById:i=>ids[i]},window:win,
 fetch:()=>new Promise(()=>{}),setInterval:()=>0,Date,JSON,Math,Number,String,isNaN,Object,Array});
function walk(n,f){f(n);n.children.forEach(c=>walk(c,f));}
const out={first:ids.scope.textContent,blocks:0,planTexts:[],pendingTexts:[],liTexts:[]};
walk(ids.scope,n=>{if(/sc-comp/.test(n.className))out.blocks++;if(/sc-plan/.test(n.className))out.planTexts.push(n.textContent);if(/sc-pending/.test(n.className))out.pendingTexts.push(n.textContent);if(String(n.tag).toLowerCase()==='li')out.liTexts.push(n.textContent);});
let fd=null;walk(ids.scope,n=>{if(!fd&&n.tag==='details')fd=n;});out.nrOpen=fd?fd.open:null;out.detailsText=fd?fd.textContent:'';
if(process.argv[2]==='twice'){win.__monitor.render(JSON.parse(snap));out.second=ids.scope.textContent;}
let rows=0;walk(ids['t-sub'],n=>{if(n.tag==='tr')rows++;});out.rows=rows;
out.text=ids.scope.textContent;
console.log(JSON.stringify(out));
"""

DEC = ['include', 'exclude', 'needs-user']
FORBIDDEN_KEYS = ['decision', 'rationale', 'ref_research', 'config_dimensions', 'borrowable', 'non_requirement_lines',
                  'reference_findings', 'open_questions', 'path_line', 'written_at', 'not_requirements', 'counts']
FORBIDDEN_ENUMS = ['needs-user', 'none-found', 'not-needed', 'partial', 'fresh', 'stale', 'deferred', 'auto-decide']
FORBIDDEN_TOKENS = ['[object Object]', 'undefined', 'null', 'NaN', '{']
# C-TEXT phrases that legitimately contain a forbidden word; removed before the scan.
ALLOWED_PHRASES = ['Needs your decision', 'waiting for your decision', 'Decision: ', 'plan, auto-decided']


def _need_node():
    node = shutil.which('node')
    assert node, 'node not on PATH'
    return node


def _node(tmp_path, snapshot, name='p', mode=''):
    snap = tmp_path / (name + '.json')
    snap.write_text(json.dumps(snapshot, ensure_ascii=False), encoding='utf-8')
    page = tmp_path / (name + '.html')
    page.write_text(render_static.render_snapshot(snap), encoding='utf-8')
    r = subprocess.run([_need_node(), '-e', _STUB, str(page), mode], capture_output=True, text=True,
                       encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    d['page'] = page.read_text(encoding='utf-8')
    return d


def _run_once(root, out):
    subprocess.run([sys.executable, str(HM / 'scripts' / 'server.py'), '--home', str(root / 'home'), '--laiath',
                    str(root / 'laiath'), '--artifacts', str(root / 'artifacts'), '--out', str(out), '--once',
                    '--path-map', f'/work/laiath={root / "laiath"},/work/home={root / "home"}'],
                   check=True, timeout=120)
    return json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))


def _fixture_root(tmp_path):
    spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
    mf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mf)
    root = tmp_path / 'fx'
    mf.build(root, 'debugging', time.time())
    return root, root / 'laiath' / '.laiath' / 'tasks' / mf.TASK


@pytest.fixture(scope='module')
def base_snapshot(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('base')
    root, _ = _fixture_root(tmp)
    return _run_once(root, tmp / 'out')


def _with_scope(base, scope):
    s = copy.deepcopy(base)
    if scope is None:
        s.pop('scope', None)
    else:
        s['scope'] = scope
    return s


def _ok(**kw):
    sc = dict(state='ok', present=True, file='t/scope/scope.json', revision=1, written_at=None,
              counts=dict(include=0, exclude=0, needs_user=0, other=0), components=[],
              findings=[], questions=[], proposals=[], not_requirements=[])
    sc.update(kw)
    return sc


def _concl(**kw):
    c = dict(source='chapter', must_do=[], not_done=[], not_done_note='', reference=dict(used=[], conclusion=''),
             assumptions=[], deferred=[])
    c.update(kw)
    return c


def _comp(cid, name, decision, **kw):
    c = dict(id=cid, name=name, decision=decision, rationale='because ' + name, prd=[dict(lines='1-2', quote='quote of ' + name)],
             deliverables=[dict(id=cid + 'd', what='deliver ' + name)], research=None)
    c.update(kw)
    return c


def _scrub(text):
    for p in ALLOWED_PHRASES:
        text = text.replace(p, '')
    return text


def _forbidden_hits(text, free_text=''):
    text = _scrub(text)
    hits = []
    for k in FORBIDDEN_KEYS + FORBIDDEN_ENUMS + FORBIDDEN_TOKENS:
        if k in free_text:
            continue
        if k in text:
            hits.append(k)
    for w in ('true', 'false'):
        if w not in free_text and re.search(r'\b%s\b' % w, text):
            hits.append(w)
    return hits


def test_scope_page_static_dump(tmp_path):
    root, td = _fixture_root(tmp_path)
    (td / 'scope').mkdir(exist_ok=True)
    (td / 'scope' / 'scope.json').write_bytes((R17 / 'scope.json').read_bytes())
    (td / 'prd.md').write_bytes((R17 / 'prd.md').read_bytes())
    out = tmp_path / 'out'
    _run_once(root, out)
    page = tmp_path / 'final.html'
    subprocess.run([sys.executable, str(SCRIPTS / 'render_static.py'), '--snapshot', str(out / 'snapshot.json'),
                    '--out', str(page)], check=True, timeout=60)
    html = page.read_text(encoding='utf-8')
    assert re.search(r'<section id="s-scope"><details id="scope-fold"><summary><h2>Scope conclusions</h2></summary>', html)
    r = subprocess.run([_need_node(), '-e', _STUB, str(page), ''], capture_output=True, text=True,
                       encoding='utf-8', timeout=60)
    assert r.returncode == 0, r.stderr
    d = json.loads(r.stdout)
    sc = json.loads((R17 / 'scope.json').read_text(encoding='utf-8'))
    text = d['text']
    assert text.startswith('Revision %s:' % sc['revision'])
    assert 'Scope conclusions' not in text
    for c in sc['components']:
        assert 'In scope: ' + c['name'] in text
        for s in c['source']:
            assert s['quote'] in text
    assert 'What will be delivered:' in text
    f1 = sc['reference_findings'][0]
    assert f1['repo'] in text and f1['path_line'] in text
    skip = {'decision', 'kind', 'class', 'status', 'borrowable', 'by', 'from', 'to', 'schema', 'agent', 'applies',
            'blocking', 'assumed'}

    def leaves(v):
        if isinstance(v, str):
            yield v
        elif isinstance(v, dict):
            for k, x in v.items():
                if k not in skip:
                    yield from leaves(x)
        elif isinstance(v, list):
            for x in v:
                yield from leaves(x)

    free = '\n'.join(leaves(sc)) + (R17 / 'prd.md').read_text(encoding='utf-8')
    assert _forbidden_hits(text, free) == []


def _dq(qid, route='design', plan_decision=None, **kw):
    q = dict(id=qid, component='x1', question='Which one?', route=route, missing='the target',
             why_scope_cannot='nothing in the code says', design_will_have='the real touched files',
             why_user_only='product choice', options=['red', 'blue'], default='red', plan_decision=plan_decision)
    q.update(kw)
    return q


def _pd(by='plan', outcome='include', current=True, revision=1):
    return dict(choice='red', outcome=outcome, basis='the touched files need it', by=by, revision=revision,
                current=current)


def _full_concl():
    return _concl(
        must_do=[dict(component='x1', name='Alpha part', deliverables=[dict(id='D1', what='deliver alpha')])],
        not_done=[dict(component='x2', name='Beta part', reason='not needed here', prd=dict(lines=[3], quote='skip beta'),
                       no_dependency=dict(checked=['x1'], how='alpha stands alone'))],
        not_done_note='',
        reference=dict(used=[dict(finding='f1', must_do='x1', how='copy the loop', repo='eng-a', where='a.rs:1', what='thing one')],
                       conclusion=''),
        assumptions=[dict(id='a1', component='x1', assumption='assume ten items', by='scope', correct_if_wrong=True)],
        deferred=[_dq('q1', route='user')])


def test_scope_page_conclusions_order(tmp_path, base_snapshot):
    comps = [_comp('x1', 'Alpha part', 'include'), _comp('x2', 'Beta part', 'exclude')]
    sc = _ok(counts=dict(include=1, exclude=1, needs_user=0, other=0), components=comps, conclusions=_full_concl())
    t = _node(tmp_path, _with_scope(base_snapshot, sc))['text']
    heads = ['Revision 1:', 'Must do', 'Alpha part (x1)', 'Delivers D1: deliver alpha', 'Not done', 'Beta part (x2)',
             'Reason: not needed here', 'Nothing that must be done depends on it (checked: x1): alpha stands alone.',
             'Reference repos', 'eng-a a.rs:1: thing one - used in x1: copy the loop',
             'Assumptions scope made (correct if wrong)', 'a1 (x1): assume ten items', 'Left to the design stage',
             'Missing information: the target', 'Why scope could not decide: nothing in the code says', 'Only you can answer: product choice',
             'Options: red / blue',
             'Scope recommends: red', 'How scope got there']
    pos = -1
    for h in heads:
        i = t.find(h, pos + 1)
        assert i > pos, h
        pos = i
    cc = _concl(reference=dict(used=[], conclusion='no reference needed'))
    t2 = _node(tmp_path, _with_scope(base_snapshot, _ok(conclusions=cc)), 'nr')['text']
    assert 'Nothing referenced - no reference needed' in t2


def test_scope_page_deferred_decided(tmp_path, base_snapshot):
    cc = _concl(assumptions=[dict(id='a1', component='x1', assumption='assume ten items', by='scope',
                                  correct_if_wrong=True)],
                deferred=[_dq('Q1', plan_decision=_pd('auto-decide', 'exclude')),
                          _dq('Q2', route='user', plan_decision=_pd('user', 'include'))])
    sc = _ok(counts=dict(include=1, exclude=0, needs_user=0, other=0, deferred=2, decided=2),
             components=[_comp('x1', 'Alpha part', 'include')], conclusions=cc)
    d = _node(tmp_path, _with_scope(base_snapshot, sc))
    t = d['text']
    assert t.find('Left to the design stage') > t.find('Assumptions scope made') > 0
    assert 'Revision 1: 1 in scope, 0 out of scope, 2 left to design (2 decided)' in t
    assert d['planTexts'] == [
        'Design decision (plan, auto-decided): red -> out of scope. Basis: the touched files need it',
        'Design decision (you): red -> in scope. Basis: the touched files need it']
    assert d['pendingTexts'] == []
    outside = t
    for p in d['planTexts']:
        outside = outside.replace(p, '')
    for w in ('Missing information: the target', 'Why scope could not decide', 'Options: red / blue', 'Scope recommends: red', 'Design will have: the real touched files',
              'Only you can answer: product choice'):
        assert w in outside, w
    assert 'Design decision' not in outside
    assert 'Missing information: the target' in d['liTexts']
    assert 'Why scope could not decide: nothing in the code says' in d['liTexts']
    assert 'the target nothing in the code says' not in t


def test_scope_page_deferred_pending(tmp_path, base_snapshot):
    cc = _concl(deferred=[_dq('Q1'), _dq('Q2', plan_decision=_pd(current=False, revision=1))])
    sc = _ok(revision=2, counts=dict(include=0, exclude=0, needs_user=0, other=0, deferred=2, decided=0), conclusions=cc)
    d = _node(tmp_path, _with_scope(base_snapshot, sc))
    assert d['planTexts'] == []
    assert d['pendingTexts'] == ['Pending: the design stage has not decided this yet.',
                                 'Pending: decided on scope revision 1, scope is now revision 2.']
    assert 'Revision 2: 0 in scope, 0 out of scope, 2 left to design (0 decided)' in d['text']
    e = _node(tmp_path, _with_scope(base_snapshot, _ok(conclusions=_concl())), 'empty')
    assert 'Scope left nothing to the design stage.' in e['text']
    assert e['pendingTexts'] == [] and e['planTexts'] == []


def test_scope_page_derivation_collapsed(tmp_path, base_snapshot):
    comps = [_comp('x1', 'Alpha part', 'include')]
    sc = _ok(components=comps, conclusions=_concl(),
             findings=[dict(id='f1', component='x1', repo='eng-a', where='a.rs:1', what='w', reusable='yes', why='y')],
             not_requirements=[dict(lines='5', kind='context', text='some context line')])
    d = _node(tmp_path, _with_scope(base_snapshot, sc))
    assert d['nrOpen'] is False
    dt = d['detailsText']
    assert dt.startswith('How scope got there')
    for s in ['quote of Alpha part', 'a.rs:1', 'some context line', 'PRD lines not treated as requirements (1)']:
        assert s in dt, s


def test_scope_page_no_config_block(tmp_path, base_snapshot):
    sc = _ok(conclusions=_full_concl(), dimensions=[dict(id='dim-a', applies=True, reason='r')],
             engines=[dict(repo='eng-c', status='missing')])
    t = _node(tmp_path, _with_scope(base_snapshot, sc))['text']
    assert 'Configuration' not in t and 'copy not available' not in t and 'dim-a' not in t


def test_scope_page_derived_note(tmp_path, base_snapshot):
    comps = [_comp('x1', 'Alpha part', 'include')]
    cc = _concl(source='derived', must_do=[dict(component='x1', name='Alpha part', deliverables=[])])
    t = _node(tmp_path, _with_scope(base_snapshot, _ok(components=comps, conclusions=cc)))['text']
    assert 'Must do' in t and 'Alpha part (x1)' in t and 'predates the conclusions chapter' in t
    t = _node(tmp_path, _with_scope(base_snapshot, _ok(components=comps, conclusions=_concl())), 'chap')['text']
    assert 'predates the conclusions chapter' not in t
    d = _node(tmp_path, _with_scope(base_snapshot, _ok(components=comps)), 'oldsnap')
    assert d['text'].startswith('Revision 1:') and 'Must do' not in d['text']

def test_scope_page_reference_prefix_once(tmp_path, base_snapshot):
    cc = _concl(reference=dict(used=[], conclusion='Nothing referenced - harness only task here'))
    t = _node(tmp_path, _with_scope(base_snapshot, _ok(conclusions=cc)), 'pfx')['text']
    assert t.count('Nothing referenced - harness only task here') == 1
    assert 'Nothing referenced - Nothing referenced' not in t
    cc = _concl(source='derived', reference=dict(used=[], conclusion=''))
    t = _node(tmp_path, _with_scope(base_snapshot, _ok(conclusions=cc)), 'drv')['text']
    assert 'Reference conclusion not recorded in this older file.' in t
    assert 'Nothing referenced - no reason given.' not in t


def test_scope_page_reference_marks(tmp_path, base_snapshot):
    """Used findings show the LAIATH side and plan/diff marks (none when unknown); not-used findings and the
    searched paths are listed."""
    used = [dict(finding='F1', must_do='C1', how='h1', repo='eng-a', where='a.cpp:1', what='w1',
                 counterpart='laiath/crates/x/w.rs:10-20', in_plan=True, in_diff=False),
            dict(finding='F2', must_do='C2', how='h2', repo='eng-a', where='b.cpp:2', what='w2', counterpart='',
                 in_plan=None, in_diff=None)]
    cc = _concl(reference=dict(used=used, not_used=[dict(finding='F4', why='other backend', repo='eng-b',
                                                         where='c.py:3', what='w4')], conclusion=''))
    comps = [_comp('x1', 'Alpha part', 'include', research=dict(status='done', reason='r', searched=['eng-a:a.cpp',
                                                                                                    'eng-a:b.cpp']))]
    snap = _with_scope(base_snapshot, _ok(components=comps, conclusions=cc))
    snap['header']['scope'] = dict(snap['header'].get('scope') or {}, ref_status={'eng-a': 'fresh', 'eng-b': 'stale'})
    d = _node(tmp_path, snap, 'marks')
    li = d['liTexts']
    rs = d['text'].find('ref_status: eng-a=fresh, eng-b=stale')
    assert 0 <= d['text'].find('Reference repos') < rs < d['text'].find('Not used: ')
    assert 'eng-a a.cpp:1: w1 - used in C1: h1 (LAIATH side: laiath/crates/x/w.rs:10-20) [plan✓ diff✗]' in li
    assert 'eng-a b.cpp:2: w2 - used in C2: h2' in li
    assert 'Not used: eng-b c.py:3: w4 - other backend' in li
    assert 'Reference engines: searched, findings below - r (looked at: eng-a:a.cpp, eng-a:b.cpp)' in d['text']
    assert _forbidden_hits(d['text'], 'ref_status: eng-a=fresh, eng-b=stale') == []


def test_scope_page_states(tmp_path, base_snapshot):
    msgs = {
        'no-task': 'No task folder found yet, so there are no scope conclusions to show.',
        'legacy': 'This task was created before the scope stage existed, so it has no scope conclusions.',
        'missing': 'The scope stage has not written its conclusions yet. They appear here as soon as scope/scope.json exists.',
        'unreadable': 'scope/scope.json exists but could not be read. The scope stage may still be writing it.',
        'error': 'The monitor could not read the scope conclusions (see the warnings line).',
    }
    for state, msg in msgs.items():
        sc = collect.DEFAULTS['scope'](None)
        sc['state'] = state
        d = _node(tmp_path, _with_scope(base_snapshot, sc), 's-' + state)
        assert d['text'] == msg, state
        assert d['blocks'] == 0


def test_scope_page_plain_language(tmp_path, base_snapshot):
    comps = [_comp('x1', 'Alpha part', 'include', research=dict(status='done', reason='looked around')),
             _comp('x2', 'Beta part', 'exclude', research=dict(status='none-found', reason='nothing')),
             _comp('x3', 'Gamma part', 'needs-user', research=dict(status='not-needed', reason='')),
             _comp('x4', 'Delta part', 'weird')]
    sc = _ok(counts=dict(include=1, exclude=1, needs_user=1, other=1), components=comps,
             findings=[dict(id='f1', component='x1', repo='eng-a', where='a.rs:1', what='thing one', reusable='yes', why='fits'),
                       dict(id='f2', component='x1', repo='eng-a', where='b.rs:2', what='thing two', reusable='partial', why='half'),
                       dict(id='f3', component='x2', repo='eng-b', where='c.rs:3', what='thing three', reusable='no', why='differs')],
             questions=[dict(id='q1', component='x1', question='Which one?', blocking=True, assumed=True),
                        dict(id='q2', component='x2', question='How many?', blocking=False, assumed=True),
                        dict(id='q3', component='x3', question='Why?', blocking=False, assumed=False)],
             proposals=[dict(id='p1', kind='feature', label='new label', why='since'),
                        dict(id='p2', kind='config_dimension', label='dim label', why='because dim')],
             not_requirements=[dict(lines='5', kind='context', text='some context line')])
    d = _node(tmp_path, _with_scope(base_snapshot, sc))
    text = d['text']
    assert d['blocks'] == 4
    assert _forbidden_hits(text) == []
    for line in ['In scope: Alpha part (x1)', 'Out of scope: Beta part (x2)', 'Needs your decision: Gamma part (x3)',
                 'Decision: weird: Delta part (x4)',
                 'Revision 1: 1 in scope, 1 out of scope, 1 waiting for your decision.',
                 'Why: because Alpha part', 'What the PRD says:', 'line 1-2: "quote of Alpha part"',
                 'What will be delivered:', 'x1d: deliver Alpha part',
                 'Reference engines: searched, findings below - looked around',
                 'Reference engines: searched, nothing reusable found - nothing', 'Reference engines: not needed',
                 'eng-a a.rs:1: thing one. Reusable: yes.', 'Reusable: partly.', 'Reusable: no.',
                 'Proposed registry additions', 'p1 (feature): new label - since',
                 'p2 (configuration setting): dim label - because dim',
                 'PRD lines not treated as requirements (1)', 'line 5 (context): some context line']:
        assert line in text, line
    assert 'config_dimension' not in text
    assert 'copy not available' not in text and 'Configuration' not in text
    assert d['nrOpen'] is False
    # exclude components do not list deliverables
    assert text.count('What will be delivered:') == 1
    assert 'x2d: deliver Beta part' not in text
    assert 'Which one?' not in text


def test_scope_page_empty_lists(tmp_path, base_snapshot):
    d = _node(tmp_path, _with_scope(base_snapshot, _ok(revision=2)))
    t = d['text']
    assert t.startswith('Revision 2: 0 in scope, 0 out of scope, 0 left to design (0 decided)')
    for s in ['Scope listed no issue parts.', 'How scope got there']:
        assert s in t, s
    for s in ['Configuration', 'Reference engines', 'Questions scope asked']:
        assert s not in t, s
    d = _node(tmp_path, _with_scope(base_snapshot, _ok(conclusions=_concl())), 'el2')
    for s in ['Must do', 'Nothing is marked as must do.', 'Nothing is left out.', 'Nothing referenced - no reason given.',
              'Scope made no assumptions.', 'Scope left nothing to the design stage.']:
        assert s in d['text'], s
    assert 'Proposed registry additions' not in t
    assert 'PRD lines not treated as requirements' not in t


def test_scope_page_old_snapshot(tmp_path, base_snapshot):
    d = _node(tmp_path, _with_scope(base_snapshot, None))
    assert d['text'] == 'This snapshot has no scope conclusions (made by an older monitor).'


def test_scope_page_malformed_no_throw(tmp_path, base_snapshot):
    sc = dict(state='ok', components='oops', conclusions=['x'], dimensions={'a': 1}, engines=5, findings=[1, None, 'x', {'repo': None}],
              questions=[{'blocking': 'yes'}], proposals=None, not_requirements=[[1]], counts=None, revision=None)
    d = _node(tmp_path, _with_scope(base_snapshot, sc))
    assert d['text'].startswith('Revision ?:')
    assert d['rows'] > 0
    d = _node(tmp_path, _with_scope(base_snapshot, ['not', 'an', 'object']), 'm2')
    assert d['rows'] > 0
    d = _node(tmp_path, _with_scope(base_snapshot, dict(state='ok', components=[dict(prd={'a': 1}, deliverables='z', research='r')])), 'm3')
    assert d['blocks'] == 1 and d['rows'] > 0


def _check_fold(html):
    tags = re.findall(r'<details id="scope-fold"[^>]*>', html)
    assert len(tags) == 1 and 'open' not in tags[0], tags
    i = html.index(tags[0])
    j = html.index('</details>', i)
    seg = html[i:j]
    assert '<summary><h2>Scope conclusions</h2></summary>' in seg
    assert seg.index('</summary>') < seg.index('<div id="scope">')
    for body in re.findall(r'<script>([\s\S]*?)</script>', html):
        assert 'scope-fold' not in body


def test_scope_page_collapsed_default(tmp_path, base_snapshot):
    _check_fold(INDEX.read_text(encoding='utf-8'))
    comps = [_comp('x1', 'Alpha part', 'include'), _comp('x2', 'Beta part', 'exclude')]
    sc = _ok(counts=dict(include=1, exclude=1, needs_user=0, other=0), components=comps, conclusions=_full_concl())
    d = _node(tmp_path, _with_scope(base_snapshot, sc), 'fold', 'twice')
    _check_fold(d['page'])
    assert d['second'] == d['first']
    assert d['first'].find('Must do') >= 0
    assert d['first'].find('Must do') < d['first'].find('How scope got there')


def test_scope_section_placement():
    html = INDEX.read_text(encoding='utf-8')
    i = html.index('id="s-st"')
    j = html.index('<section', i)
    assert html[j:].startswith('<section id="s-scope"><details id="scope-fold"><summary><h2>Scope conclusions</h2></summary><div id="scope"></div></details></section>')
    assert 'renderStages(s);renderScope(s);' in html
    m = re.search(r"var TOP_KEYS=\[([^\]]*)\]", html)
    assert "'scope'" in m.group(1)


def test_scope_page_generic(tmp_path, base_snapshot):
    a = _ok(components=[_comp('k1', 'Zebra module', 'include')])
    b = _ok(components=[_comp('k9', 'Quartz module', 'exclude')])
    da = _node(tmp_path, _with_scope(base_snapshot, a), 'ga')['text']
    db = _node(tmp_path, _with_scope(base_snapshot, b), 'gb')['text']
    assert 'Zebra module' in da and 'Quartz module' not in da
    assert 'Quartz module' in db and 'Zebra module' not in db


def test_scope_page_rerender(tmp_path, base_snapshot):
    sc = _ok(counts=dict(include=2, exclude=0, needs_user=0, other=0),
             components=[_comp('a1', 'First thing', 'include', rationale='r1', prd=[], deliverables=[]),
                         _comp('a2', 'Second thing', 'include', rationale='r2', prd=[], deliverables=[])],
             findings=[dict(id='f1', component='a1', repo='eng', where='x:1', what='w', reusable='yes', why='y')],
             questions=[dict(id='q1', component='a1', question='Q?', blocking=False, assumed=False)])
    d = _node(tmp_path, _with_scope(base_snapshot, sc), 'rr', 'twice')
    assert d['first'] == d['second']
    for n in ('First thing', 'Second thing'):
        assert d['second'].count(n) == 1
    assert d['second'].count('Revision 1:') == 1


def test_scope_page_cjk(tmp_path, base_snapshot):
    td = tmp_path / 'task'
    (td / 'scope').mkdir(parents=True)
    quote = '增加第三层主机内存缓存'
    nonreq = '这一行只是背景说明'
    (td / 'prd.md').write_text('# t\n' + nonreq + '\n', encoding='utf-8')
    (td / 'task.json').write_text(json.dumps({'createdTs': '2026-10-18T00:00:00Z'}), encoding='utf-8')
    (td / 'scope' / 'scope.json').write_text(json.dumps(dict(
        schema='laiath.scope/v1', revision=1,
        components=[dict(id='c', name='cjk part', decision='include', rationale='r', source=[dict(lines='1', quote=quote)],
                         deliverables=[])],
        non_requirement_lines=[dict(lines='2', **{'class': 'context'})]), ensure_ascii=False), encoding='utf-8')
    sc = collect.scope_section(types.SimpleNamespace(task_dir=td))
    assert sc['state'] == 'ok'
    d = _node(tmp_path, _with_scope(base_snapshot, sc), 'cjk')
    assert quote in d['text'] and nonreq in d['text']


_LIT = re.compile("'((?:[^'\\\n]|\\.)*)'|\"((?:[^\"\\\n]|\\.)*)\"")


def _literals(block):
    return [a or b for a, b in _LIT.findall(block)]


def test_scope_source_generic():
    html = INDEX.read_text(encoding='utf-8')
    js = html[html.index('// --- scope conclusions ---'):html.index('// --- end scope conclusions ---')]
    py = (SCRIPTS / 'collect.py').read_text(encoding='utf-8')
    pyb = py[py.index('# --- scope conclusions ---'):py.index('# --- end scope conclusions ---')]
    banned = set()
    reg = (REPO / 'docs' / 'features' / 'feature-registry.yaml').read_text(encoding='utf-8')
    banned.update(re.findall(r'^\s*-\s*feature_id:\s*(\S+)', reg, re.M))
    props = json.loads((REPO / 'docs' / 'features' / 'platform-properties.json').read_text(encoding='utf-8'))['properties']
    banned.update(x['id'] for x in props)
    assert banned
    repos = json.loads((REPO / '.laiath' / 'reference-repos.example.json').read_text(encoding='utf-8'))['repos']
    for r in repos:
        banned.add(r['id'])
        m = re.match(r'\w+://([^/]+)', r.get('url', ''))
        if m:
            banned.add(m.group(1))
    sc = json.loads((R17 / 'scope.json').read_text(encoding='utf-8'))
    banned.update(e['repo'] for e in sc.get('reference_engines', []) if isinstance(e, dict) and 'repo' in e)
    for name, block in (('index.html', js), ('collect.py', pyb)):
        assert block.strip(), name
        for lit in _literals(block):
            assert lit not in banned, (name, lit)
            assert not re.search(r'\d\d-\d\d-', lit), (name, lit)
            assert not re.fullmatch(r'[CDFQP]\d+', lit), (name, lit)
