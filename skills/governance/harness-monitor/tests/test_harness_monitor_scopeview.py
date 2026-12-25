# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Collector `scope` snapshot key: states, normalised conclusions, tolerant inputs (task 10-18-harness-monitor-scope-section)."""
import dataclasses
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
sys.path.insert(0, str(HM))
sys.path.insert(0, str(HERE))
import test_harness_monitor_fixgaps as fg  # noqa: E402

collect = fg.collect
R17 = HERE.parents[3] / '.laiath' / 'scripts' / 'tests' / 'fixtures' / 'scope' / 'r17'
LISTS = ('components', 'findings', 'questions', 'proposals', 'not_requirements')
I1490 = HERE.parents[3] / '.laiath' / 'scripts' / 'tests' / 'fixtures' / 'scope' / 'i1490'
CL_LISTS = ('must_do', 'not_done', 'assumptions', 'deferred')
NEW = '2026-10-18T00:00:00Z'


def _base(tmp_path):
    return fg._ctx(tmp_path / 'fx')


def _task(tmp_path, name='wtask', scope=None, prd=None, created=NEW, raw=None):
    td = tmp_path / name
    td.mkdir(parents=True, exist_ok=True)
    (td / 'task.json').write_text(json.dumps({'createdTs': created} if created else {}), encoding='utf-8')
    if prd is not None:
        (td / 'prd.md').write_text(prd, encoding='utf-8')
    if scope is not None or raw is not None:
        (td / 'scope').mkdir(exist_ok=True)
        (td / 'scope' / 'scope.json').write_text(raw if raw is not None else json.dumps(scope), encoding='utf-8')
    return td


def _section(tmp_path, td):
    return collect.scope_section(dataclasses.replace(_base(tmp_path), task_dir=td))


def _min():
    return {'schema': 'laiath.scope/v1', 'revision': 1, 'components': []}


def test_scope_section_states(tmp_path):
    cases = [
        ('no-task', None),
        ('legacy', _task(tmp_path, 'a', created='2026-10-16T00:00:00Z')),
        ('missing', _task(tmp_path, 'b')),
        ('unreadable', _task(tmp_path, 'c', raw='{not json')),
        ('unreadable', _task(tmp_path, 'd', raw='[1, 2]')),
        ('ok', _task(tmp_path, 'e', scope=_min())),
    ]
    for want, td in cases:
        s = _section(tmp_path, td)
        assert s['state'] == want, (want, s['state'])
        assert s['present'] == (want == 'ok')
        if want != 'ok':
            assert all(s[k] == [] for k in LISTS)
            assert s['counts'] == dict(include=0, exclude=0, needs_user=0, other=0, deferred=0, decided=0)


def test_scope_section_full(tmp_path):
    prd = 'line one\n范围之外的说明\nthird line\nfourth\n'
    sc = {
        'revision': 3, 'produced_by': {'agent': 'scope', 'ended_at': '2026-10-18T01:00:00Z'},
        'components': [
            {'id': 'C1', 'name': 'Widget cache', 'decision': 'include', 'rationale': 'asked for',
             'source': [{'lines': '1', 'quote': '范围 quote'}],
             'deliverables': [{'id': 'D1', 'what': 'add cache', 'source': {}}],
             'ref_research': {'status': 'done', 'reason': 'searched'}},
            {'id': 'C2', 'name': 'Gadget', 'decision': 'exclude', 'rationale': 'no', 'source': []},
            {'id': 'C3', 'name': 'Doohickey', 'decision': 'needs-user', 'rationale': 'unclear', 'source': []},
            {'id': 'C4', 'name': 'Thing', 'decision': 'weird', 'rationale': 'x', 'source': []},
        ],
        'non_requirement_lines': [{'lines': '2', 'class': 'context'}, {'lines': '3-4', 'class': 'meta'}],
        'registry_proposals': [{'id': 'P1', 'kind': 'feature', 'label': 'L', 'why': 'w'}],
        'reference_findings': [{'id': 'F1', 'component': 'C1', 'repo': 'example-engine', 'path_line': 'a/b.py:1',
                                'what': 'pool', 'borrowable': 'partial', 'why': 'shape'}],
        'open_questions': [{'id': 'Q1', 'component': 'C1', 'question': 'which?', 'blocking': True},
                           {'id': 'Q2', 'component': 'C2', 'question': 'why?', 'blocking': False, 'assumed': True}],
    }
    s = _section(tmp_path, _task(tmp_path, scope=sc, prd=prd))
    assert s['state'] == 'ok' and s['present'] and s['file'] == 'wtask/scope/scope.json'
    assert s['revision'] == 3 and s['written_at'] == '2026-10-18T01:00:00Z'
    assert s['counts'] == dict(include=1, exclude=1, needs_user=1, other=1, deferred=1, decided=0)
    assert s['components'][0] == dict(
        id='C1', name='Widget cache', decision='include', rationale='asked for',
        prd=[dict(lines='1', quote='范围 quote')], deliverables=[dict(id='D1', what='add cache')],
        research=dict(status='done', reason='searched', searched=[]))
    assert s['components'][1]['research'] is None and s['components'][3]['decision'] == 'weird'
    assert 'dimensions' not in s and 'engines' not in s
    assert s['findings'] == [dict(id='F1', component='C1', repo='example-engine', where='a/b.py:1', what='pool',
                                  reusable='partial', why='shape', counterpart='')]
    assert s['questions'] == [dict(id='Q1', component='C1', question='which?', blocking=True, assumed=False),
                              dict(id='Q2', component='C2', question='why?', blocking=False, assumed=True)]
    assert s['proposals'] == [dict(id='P1', kind='feature', label='L', why='w')]
    assert s['not_requirements'] == [dict(lines='2', kind='context', text='范围之外的说明'),
                                     dict(lines='3-4', kind='meta', text='third line fourth')]


def _check_shapes(s):
    for k in LISTS:
        assert isinstance(s[k], list), k
    for c in s['components']:
        for k in ('id', 'name', 'decision', 'rationale'):
            assert isinstance(c[k], str)
        assert isinstance(c['prd'], list) and isinstance(c['deliverables'], list)
        for p in c['prd']:
            assert isinstance(p['lines'], str) and isinstance(p['quote'], str)
        assert c['research'] is None or isinstance(c['research']['reason'], str)
    cl = s['conclusions']
    assert isinstance(cl['source'], str) and isinstance(cl['not_done_note'], str)
    for k in CL_LISTS:
        assert isinstance(cl[k], list), k
    assert isinstance(cl['reference']['used'], list) and isinstance(cl['reference']['conclusion'], str)
    for k, keys in (('findings', ('id', 'component', 'repo', 'where', 'what', 'reusable', 'why')),
                    ('questions', ('id', 'component', 'question')), ('proposals', ('id', 'kind', 'label', 'why')),
                    ('not_requirements', ('lines', 'kind', 'text'))):
        for row in s[k]:
            assert all(isinstance(row[x], str) for x in keys), (k, row)


def test_scope_section_tolerant(tmp_path):
    comp = {'id': 'C1', 'name': 'Widget cache', 'decision': 'include', 'rationale': 'r', 'source': [],
            'ref_research': {}}
    rows = [
        (dict(components=[comp]), 'x\n'),
        (dict(components=[comp], non_requirement_lines=[], config_dimensions=[], registry_proposals=[],
              reference_engines=[], reference_findings=[], open_questions=[]), 'x\n'),
        (dict(components='nope', non_requirement_lines={'a': 1}, config_dimensions=7, registry_proposals='x',
              reference_engines=None, reference_findings=3.5, open_questions=True, produced_by='z', revision='q'),
         'x\n'),
        (dict(components=[1, 'a', None, {'id': 5, 'name': None, 'decision': [], 'rationale': {}, 'source': 'bad',
                                         'deliverables': 'bad', 'ref_research': 'bad'}],
              non_requirement_lines=[3, {'lines': '2-3', 'class': 'context'}, {'lines': 'x'}, {'lines': 9}],
              config_dimensions=[{'id': 1, 'applies': 'yes', 'reason': None}, 'z'],
              reference_findings=[{'id': None, 'borrowable': 3}],
              open_questions=[{'blocking': 'yes'}, []]), 'a\nb\nc\n'),
        (dict(components=[comp], non_requirement_lines=[{'lines': '1', 'class': 'meta'}]), None),
        (dict(components=[comp], conclusions='x'), 'x\n'),
        (dict(components=[comp], conclusions=dict(
            must_do='a', not_done=[1, None, {'prd': {'lines': 'x'}, 'no_dependency': 'bad'}], reference='z',
            assumptions=3, user_questions=[{}, {'options': 'ab'}])), 'x\n'),
        (dict(components=[comp], conclusions=dict(
            must_do=[{'deliverables': 'bad'}], not_done=[{'prd': {'lines': [1, 'a', True]}, 'no_dependency': {
                'checked': 'bad'}}], reference={'used': [{'finding': 7}, 'q'], 'conclusion': None},
            assumptions=[{'correct_if_wrong': 'yes'}], user_questions=[{'options': [1, None]}])), 'x\n'),
    ]
    for i, (extra, prd) in enumerate(rows):
        td = _task(tmp_path, f't{i}', scope=dict(_min(), **extra), prd=prd)
        s = _section(tmp_path, td)
        assert s['state'] == 'ok', i
        _check_shapes(s)


def test_scope_section_r17_fixture(tmp_path):
    f1 = json.loads((R17 / 'scope.json').read_text(encoding='utf-8'))['reference_findings'][0]
    td = _task(tmp_path, raw=(R17 / 'scope.json').read_text(encoding='utf-8'),
               prd=(R17 / 'prd.md').read_text(encoding='utf-8'))
    s = _section(tmp_path, td)
    assert s['state'] == 'ok'
    assert [c['decision'] for c in s['components']] == ['include', 'include']
    assert len(s['findings']) == 1
    assert s['findings'][0]['repo'] == f1['repo'] and s['findings'][0]['where'] == f1['path_line']
    _check_shapes(s)


def test_scope_snapshot_before_plan(tmp_path):
    root = tmp_path / 'laiath'
    td = root / '.laiath' / 'tasks' / 'new-task'
    td.mkdir(parents=True)
    (td / 'task.json').write_text(json.dumps({'createdTs': NEW}), encoding='utf-8')
    (td / 'prd.md').write_text('a requirement\n', encoding='utf-8')
    (td / 'scope').mkdir()
    (td / 'scope' / 'scope.json').write_text(json.dumps(_min()), encoding='utf-8')
    (root / '.laiath' / '.current-task').write_text('.laiath/tasks/new-task', encoding='utf-8')
    ctx = collect.load_ctx(fg._args(tmp_path))
    assert ctx.task_dir is not None and Path(ctx.task_dir).name == 'new-task'
    assert not (td / 'plan.md').exists()
    snap = collect.build_snapshot(ctx)
    assert snap['scope']['present'] is True and snap['scope']['state'] == 'ok'


def test_scope_snapshot_key_always_present(tmp_path, monkeypatch):
    def boom(ctx):
        raise RuntimeError('boom')
    monkeypatch.setattr(collect, 'SECTIONS', [(k, boom if k == 'scope' else fn) for k, fn in collect.SECTIONS])
    snap = collect.build_snapshot(_base(tmp_path))
    assert snap['scope']['state'] == 'error' and snap['scope']['present'] is False
    assert any(w.startswith('scope:') for w in snap['warnings'])
    d = collect.DEFAULTS['scope'](None)
    assert d['state'] == 'error' and all(d[k] == [] for k in LISTS)


def test_scope_section_no_validate(tmp_path, monkeypatch):
    sv = collect._scope_validate()

    def boom(*a, **k):
        raise AssertionError('validate must not be called')
    monkeypatch.setattr(sv, 'validate', boom)
    s = _section(tmp_path, _task(tmp_path, scope=_min()))
    assert s['state'] == 'ok'


def test_scope_conclusions_chapter(tmp_path):
    ch = {
        'must_do': [{'component': 'C1', 'name': 'Widget cache', 'deliverables': [{'id': 'D1', 'what': 'add cache'}]}],
        'not_done': [{'component': 'C2', 'name': 'Gadget', 'reason': 'not asked', 'prd': {'lines': [3], 'quote': 'q'},
                      'no_dependency': {'checked': ['C1'], 'how': 'C1 builds and passes without it'}}],
        'not_done_note': 'note',
        'reference': {'used': [{'finding': 'F1', 'must_do': 'C1', 'how': 'copy the pool shape'}],
                      'not_used': [{'finding': 'F2', 'why': 'w'}], 'conclusion': 'F1 used in C1'},
        'assumptions': [{'id': 'A1', 'component': 'C1', 'assumption': 'a', 'by': 'auto-decide',
                         'correct_if_wrong': True}],
        'user_questions': [{'id': 'Q1', 'component': 'C1', 'question': 'which?', 'missing': 'm',
                            'why_user_only': 'w', 'options': ['x', 'y'], 'default': 'x'}],
    }
    sc = {'schema': 'laiath.scope/v2', 'conclusions': ch, 'revision': 1,
          'components': [{'id': 'C1', 'name': 'Widget cache', 'decision': 'include', 'rationale': 'r', 'source': []}],
          'reference_findings': [{'id': 'F1', 'component': 'C1', 'repo': 'example-engine', 'path_line': 'a/b.py:1',
                                  'what': 'pool', 'borrowable': 'partial', 'why': 'shape'}]}
    s = _section(tmp_path, _task(tmp_path, scope=sc, prd='x\n'))
    assert 'dimensions' not in s and 'engines' not in s
    cl = s['conclusions']
    assert cl['source'] == 'chapter'
    assert cl['must_do'] == ch['must_do']
    assert cl['not_done'] == ch['not_done']
    assert cl['not_done_note'] == 'note'
    assert cl['reference'] == dict(
        used=[dict(finding='F1', must_do='C1', how='copy the pool shape', repo='example-engine', where='a/b.py:1',
                   what='pool', counterpart='', in_plan=None, in_diff=None)],
        not_used=[dict(finding='F2', why='w', repo='', where='', what='')], conclusion='F1 used in C1')
    assert cl['assumptions'] == ch['assumptions']
    assert [(q['id'], q['route'], q['options'], q['plan_decision']) for q in cl['deferred']] == [
        ('Q1', 'user', ['x', 'y'], None)]
    assert 'user_questions' not in cl
    _check_shapes(s)


def test_scope_reference_marks(tmp_path):
    """in_plan / in_diff per used finding: plan.md names the id or counterpart file; resolve.diff changes the
    counterpart's old-side lines (whole file when no range); None when the source is missing."""
    def fd(i, cp=None):
        f = {'id': i, 'component': 'C1', 'repo': 'eng', 'path_line': f'src/{i}.cpp:1', 'what': 'w'}
        if cp:
            f['laiath_counterpart'] = cp
        return f
    ch = {'reference': {'used': [{'finding': i, 'must_do': 'C1', 'how': 'h'} for i in ('F1', 'F2', 'F3', 'F4')],
                        'not_used': [{'finding': 'F5', 'why': 'other backend'}]}}
    sc = {'schema': 'laiath.scope/v2', 'revision': 1, 'conclusions': ch,
          'components': [{'id': 'C1', 'name': 'A', 'decision': 'include', 'rationale': 'r', 'source': [],
                          'ref_research': {'status': 'done', 'reason': 'r', 'searched': ['eng:src/F1.cpp', 3]}}],
          'reference_findings': [fd('F1', 'laiath/crates/x/src/w.rs:100-110'), fd('F2', 'laiath/crates/x/src/t.rs:50-60'),
                                 fd('F3', 'laiath/crates/x/src/s.rs'), fd('F4'), fd('F5')]}
    td = _task(tmp_path, scope=sc, prd='x\n')
    (td / 'plan.md').write_text('| F1 | use -> WP1 |\nsee `x/src/t.rs:50` and F10 / 2c F11\n', encoding='utf-8')
    art = tmp_path / 'art'
    art.mkdir()
    (art / 'resolve.diff').write_text(
        'diff --git a/laiath/crates/x/src/w.rs b/laiath/crates/x/src/w.rs\n@@ -10,3 +10,4 @@ fn a\n+x\n'
        'diff --git a/laiath/crates/x/src/t.rs b/laiath/crates/x/src/t.rs\n@@ -55,2 +55,3 @@\n+y\n'
        'diff --git a/laiath/crates/x/src/s.rs b/laiath/crates/x/src/s.rs\n@@ -1 +1 @@\n-a\n+b\n', encoding='utf-8')
    base = _base(tmp_path)

    def ref(layout_art):
        ctx = dataclasses.replace(base, task_dir=td, layout=dict(base.layout, artifacts=layout_art))
        return collect.scope_section(ctx)
    s = ref(art)
    marks = [(u['finding'], u['in_plan'], u['in_diff']) for u in s['conclusions']['reference']['used']]
    assert marks == [('F1', True, False), ('F2', True, True), ('F3', False, True), ('F4', False, None)]
    assert s['conclusions']['reference']['used'][0]['counterpart'] == 'laiath/crates/x/src/w.rs:100-110'
    assert s['conclusions']['reference']['not_used'] == [
        dict(finding='F5', why='other backend', repo='eng', where='src/F5.cpp:1', what='w')]
    assert s['components'][0]['research']['searched'] == ['eng:src/F1.cpp', '3']
    assert s['findings'][2]['counterpart'] == 'laiath/crates/x/src/s.rs'
    assert [u['in_diff'] for u in ref(tmp_path / 'nodiff')['conclusions']['reference']['used']] == [None] * 4
    (td / 'plan.md').unlink()
    assert [u['in_plan'] for u in ref(art)['conclusions']['reference']['used']] == [None] * 4
    _check_shapes(s)


def test_scope_conclusions_deferred(tmp_path):
    def dq(i, c, **kw):
        q = {'id': i, 'component': c, 'question': 'which?', 'route': 'design', 'missing': 'm' * 20,
             'why_scope_cannot': 'w' * 20, 'design_will_have': 'd' * 20, 'options': ['x', 'y'], 'default': 'x'}
        q.update(kw)
        return q
    pd = {'choice': 'x', 'outcome': 'exclude', 'basis': 'b' * 20, 'by': 'auto-decide', 'revision': 2}
    ch = {'deferred': [dq('Q1', 'C2', plan_decision=pd), dq('Q2', 'C3', route='user', why_user_only='u' * 20),
                       dq('Q3', 'C4', plan_decision=dict(pd, revision=1))],
          'user_questions': [{'id': 'Q9', 'component': 'C1', 'question': 'old?', 'options': ['a', 'b']}]}
    comps = [{'id': 'C1', 'name': 'A', 'decision': 'include', 'rationale': 'r', 'source': []}] + [
        {'id': 'C%d' % i, 'name': 'N%d' % i, 'decision': 'deferred', 'rationale': 'r', 'source': []} for i in (2, 3, 4)]
    sc = {'schema': 'laiath.scope/v2', 'conclusions': ch, 'revision': 2, 'components': comps}
    s = _section(tmp_path, _task(tmp_path, scope=sc, prd='x\n'))
    dl = s['conclusions']['deferred']
    assert [q['id'] for q in dl] == ['Q1', 'Q2', 'Q3', 'Q9']
    for k in ('route', 'missing', 'why_scope_cannot', 'options', 'default', 'plan_decision'):
        assert k in dl[0]
    assert dl[0]['plan_decision'] == dict(choice='x', outcome='exclude', basis='b' * 20, by='auto-decide',
                                          revision=2, current=True)
    assert dl[1]['plan_decision'] is None and dl[1]['route'] == 'user'
    assert dl[2]['plan_decision']['current'] is False
    assert dl[3]['route'] == 'user' and dl[3]['plan_decision'] is None and dl[3]['options'] == ['a', 'b']
    assert s['counts']['deferred'] == 4 and s['counts']['decided'] == 1
    assert s['counts']['other'] == 0 and s['counts']['needs_user'] == 0
    _check_shapes(s)


def test_scope_conclusions_derived(tmp_path):
    raw = json.loads((I1490 / 'scope.v1.json').read_text(encoding='utf-8'))
    assert 'conclusions' not in raw
    s = _section(tmp_path, _task(tmp_path, raw=json.dumps(raw)))
    cl = s['conclusions']
    inc = [c for c in raw['components'] if c['decision'] == 'include']
    assert cl['source'] == 'derived' and len(cl['must_do']) == 11
    assert [m['name'] for m in cl['must_do']] == [c['name'] for c in inc]
    assert [m['deliverables'] for m in cl['must_do']] == [
        [dict(id=d['id'], what=d['what']) for d in c['deliverables']] for c in inc]
    assert cl['not_done'] == []
    assumed = [q for q in raw['open_questions'] if q.get('assumed')]
    assert [a['id'] for a in cl['assumptions']] == [q['id'] for q in assumed]
    assert [a['assumption'] for a in cl['assumptions']] == [q['question'] for q in assumed]
    assert len(cl['deferred']) == len(raw['open_questions']) - len(assumed)
    assert cl['reference'] == dict(used=[], not_used=[], conclusion='')
    _check_shapes(s)


def test_scope_info_counts_assumptions(tmp_path):
    def info(td):
        return collect.scope_info(dataclasses.replace(_base(tmp_path), task_dir=td))
    ch = dict(assumptions=[{'id': 'A1'}, {'id': 'A2'}, 'x'])
    td = _task(tmp_path, 'c', scope={'schema': 'laiath.scope/v2', 'conclusions': ch, 'components': [],
                                     'open_questions': [{'assumed': True}]})
    assert info(td)['assumed'] == 2
    raw = (I1490 / 'scope.v1.json').read_text(encoding='utf-8')
    want = sum(1 for q in json.loads(raw)['open_questions'] if q.get('assumed'))
    assert want > 0 and info(_task(tmp_path, 'v1', raw=raw))['assumed'] == want


def test_scope_marks_free_text_and_quoted_diff_header(tmp_path):
    # a free-text counterpart (no path) never yields a plan mark from a word every plan contains
    assert collect._sc_marks('F9', 'laiath radix.rs KV prefix entry tiers', 'laiath plan', {}) == (False, None)
    # a quoted `diff --git` header (non-ASCII path) does not leak its hunks into the previous file
    d = tmp_path / 'resolve.diff'
    d.write_text('diff --git a/x.rs b/x.rs\n@@ -1,2 +1,2 @@\n'
                 'diff --git "a/ä.rs" "b/ä.rs"\n@@ -500,3 +500,3 @@\n', encoding='utf-8')
    assert collect._sc_diff_hunks(d) == {'x.rs': [(1, 2)]}
