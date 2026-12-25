# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Skills by stage (plan K4/K8/K9 data): row shape, stage attribution, totals == Skills used table, flow node `skills`.
Stub agents with `seq` + a tmp repo; no GPU, no git."""
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import skills_used  # noqa: E402

FILES = {
    '.claude/commands/laiath/check.md': '# check\n',
    'skills/a/b/SKILL.md': '# b\n',
    'skills/x/y/SKILL.md': '# y\n',
}
READ_B = ('Read', {'file_path': 'skills/a/b/SKILL.md'})
READ_Y = ('Read', {'file_path': 'skills/x/y/SKILL.md'})
READ_CHECK = ('Read', {'file_path': '.claude/commands/laiath/check.md'})
BASH_B = ('Bash', {'command': 'cat skills/a/b/SKILL.md'})
NODES = [('plan', 'Plan'), ('impl', 'Implement'), ('check', 'Check')]


@pytest.fixture
def repo(tmp_path):
    for rel, text in FILES.items():
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text, encoding='utf-8')
    return tmp_path


class A:
    """Stub of hra_lib.Agent: the fields skills_used reads, with `seq` aligned 1:1 with `tu`."""

    def __init__(self, aid, type, aligned=True):
        self.aid, self.type, self.aligned = aid, type, aligned
        self.tu, self.results, self.not_run, self.seq = {}, {}, set(), []

    def call(self, t, call, is_error=False):
        name, inp = call
        tid = 'tu%d' % len(self.tu)
        self.tu[tid] = (name, inp)
        self.results[tid] = (is_error, 'ok')
        if self.aligned:
            self.seq.append((t, name, inp, 'm%d' % len(self.tu)))
        return self


def _act(aid, t, t_end=None):
    return {'aid': aid, 't': t, 't_end': t if t_end is None else t_end}


def _by_stage(repo, agents, acts, nodes=NODES):
    return skills_used.by_stage({a.aid: a for a in agents}, repo, acts, nodes)


def _where(entries):
    """{node: {skill: consulted}} (every fixture call below is a Read / cat of a doc = consulted)"""
    return {e['node']: {r['skill']: r['consulted'] for r in e['skills']} for e in entries}


FIGURES = ('invoked', 'consulted', 'developed')


def _no_refs(rows):
    """by_stage entries carry no refs (they live in the Skills used rows); compare the rest of a row."""
    return [{k: v for k, v in r.items() if k != 'refs'} for r in rows]


def test_by_stage_rows_shape(repo):
    impl = A('a1', 'implement').call(150, READ_B).call(151, BASH_B).call(152, READ_Y)
    main = A('MAIN', 'main').call(5, READ_CHECK)
    acts = {'plan': [], 'impl': [_act('a1', 100, 200)]}
    entries = _by_stage(repo, [impl, main], acts)
    assert [e['node'] for e in entries] == ['impl', None]  # flow order, no-stage last, empty stages absent
    e = entries[0]
    assert {'node', 'label', 'invoked', 'consulted', 'developed', 'skills'} <= set(e) and 'refs' not in e
    assert (e['label'], e['invoked'], e['consulted'], e['developed']) == ('Implement', 0, 3, 0)
    assert [(r['skill'], r['consulted']) for r in e['skills']] == [('skills/a/b', 2), ('skills/x/y', 1)]
    r0 = e['skills'][0]
    assert {'skill', 'calls', 'invoked', 'consulted', 'developed', 'agents'} <= set(r0)
    assert r0['agents'] == [{'type': 'implement', 'invoked': 0, 'consulted': 2, 'developed': 0}]
    assert entries[1]['label'] == 'No stage' and entries[1]['consulted'] == 1
    # a single stage holding every call has exactly the Skills used rows
    one = _by_stage(repo, [impl], {'impl': [_act('a1', 100, 200)]})
    assert _no_refs(one[0]['skills']) == _no_refs(skills_used.section({'a1': impl}, repo))


def test_by_stage_entry_calls_equal_invoked(repo):
    """K8: a stage entry carries `calls` == `invoked` (the page prints it), sums still equal the Skills used table."""
    chk = ('Skill', {'skill': 'laiath:check'})
    a1 = A('a1', 'check').call(150, chk).call(151, chk).call(152, READ_B)
    entries = _by_stage(repo, [a1], {'check': [_act('a1', 100, 200)]})
    e = entries[0]
    assert (e['calls'], e['invoked'], e['consulted']) == (2, 2, 1)
    sect = {r['skill']: r for r in skills_used.section({'a1': a1}, repo)}
    for r in e['skills']:
        assert r['calls'] == r['invoked'] == sect[r['skill']]['invoked']
        assert r['consulted'] == sect[r['skill']]['consulted']


@pytest.mark.parametrize('name,agents,acts,expect', [
    ('subagent in window', lambda: [A('a1', 'implement').call(150, READ_B)],
     {'impl': [_act('a1', 100, 200)]}, {'impl': {'skills/a/b': 1}}),
    ('subagent at window edges', lambda: [A('a1', 'implement').call(100, READ_B).call(200, READ_Y)],
     {'impl': [_act('a1', 100, 200)]}, {'impl': {'skills/a/b': 1, 'skills/x/y': 1}}),
    ('subagent after its window', lambda: [A('a1', 'implement').call(201, READ_B)],
     {'impl': [_act('a1', 100, 200)]}, {None: {'skills/a/b': 1}}),
    ('subagent before its window', lambda: [A('a1', 'implement').call(99, READ_B)],
     {'impl': [_act('a1', 100, 200)]}, {None: {'skills/a/b': 1}}),
    ('act of another agent does not hold the call', lambda: [A('a1', 'implement').call(150, READ_B)],
     {'impl': [_act('a2', 100, 200)]}, {None: {'skills/a/b': 1}}),
    ('main call after a point act', lambda: [A('MAIN', 'main').call(60, READ_B)],
     {'plan': [_act('MAIN', 10)], 'impl': [_act('MAIN', 50)]}, {'impl': {'skills/a/b': 1}}),
    ('main call keeps the earlier of two acts', lambda: [A('MAIN', 'main').call(30, READ_B)],
     {'plan': [_act('MAIN', 10)], 'impl': [_act('MAIN', 50)]}, {'plan': {'skills/a/b': 1}}),
    ('main call at the act time', lambda: [A('MAIN', 'main').call(50, READ_B)],
     {'plan': [_act('MAIN', 10)], 'impl': [_act('MAIN', 50)]}, {'impl': {'skills/a/b': 1}}),
    ('main call before any act', lambda: [A('MAIN', 'main').call(5, READ_B)],
     {'plan': [_act('MAIN', 10)]}, {None: {'skills/a/b': 1}}),
    ('main ignores a subagent act', lambda: [A('MAIN', 'main').call(150, READ_B)],
     {'impl': [_act('a1', 100, 200)]}, {None: {'skills/a/b': 1}}),
    ('two acts of one agent: latest start wins', lambda: [A('a1', 'implement').call(250, READ_B)],
     {'plan': [_act('a1', 100, 300)], 'impl': [_act('a1', 200, 300)]}, {'impl': {'skills/a/b': 1}}),
    ('two acts of one agent: latest start wins, order of nodes irrelevant', lambda: [A('a1', 'implement').call(250, READ_B)],
     {'impl': [_act('a1', 200, 300)], 'plan': [_act('a1', 100, 300)]}, {'impl': {'skills/a/b': 1}}),
    ('call only in the earlier of two acts', lambda: [A('a1', 'implement').call(150, READ_B)],
     {'plan': [_act('a1', 100, 160)], 'impl': [_act('a1', 200, 300)]}, {'plan': {'skills/a/b': 1}}),
    ('no flow acts at all', lambda: [A('a1', 'implement').call(150, READ_B)], {}, {None: {'skills/a/b': 1}}),
    ('call without a time', lambda: [A('a1', 'implement', aligned=False).call(None, READ_B)],
     {'impl': [_act('a1', 100, 200)]}, {None: {'skills/a/b': 1}}),
    ('stage with no skill use has no entry', lambda: [A('a1', 'implement').call(150, ('Read', {'file_path': 'src/x.rs'}))],
     {'impl': [_act('a1', 100, 200)]}, {}),
    ('an errored call is not counted', lambda: [A('a1', 'implement').call(150, READ_B, is_error=True)],
     {'impl': [_act('a1', 100, 200)]}, {}),
])
def test_by_stage_attribution(repo, name, agents, acts, expect):
    assert _where(_by_stage(repo, agents(), acts)) == expect, name


def test_by_stage_totals_equal_skills_used(repo):
    """[invariant] per skill / agent type / figure, the stage entries sum to the Skills used table (K4/K8)."""
    a1 = A('a1', 'implement').call(150, READ_B).call(160, BASH_B).call(500, READ_Y).call(151, READ_CHECK)
    a2 = A('a2', 'check').call(310, READ_B).call(320, READ_B).call(330, ('Skill', {'skill': 'laiath:check'}))
    a3 = A('a3', 'plan', aligned=False).call(None, READ_Y)
    main = A('MAIN', 'main').call(5, READ_B).call(60, READ_CHECK).call(120, BASH_B).call(400, READ_Y)
    agents = {a.aid: a for a in (a1, a2, a3, main)}
    acts = {'plan': [_act('MAIN', 10), _act('a1', 100, 200)], 'impl': [_act('MAIN', 110), _act('a2', 300, 340)],
            'check': [_act('MAIN', 300)]}
    entries = skills_used.by_stage(agents, repo, acts, NODES)
    assert len({e['node'] for e in entries}) == len(entries)
    assert None in {e['node'] for e in entries} and len(entries) >= 3

    def flat(rows):
        out = {}
        for r in rows:
            for ag in r['agents']:
                for f in FIGURES:
                    if ag[f]:
                        out[(r['skill'], ag['type'], f)] = out.get((r['skill'], ag['type'], f), 0) + ag[f]
        return out
    got = {}
    for e in entries:
        for f in FIGURES:
            assert e[f] == sum(r[f] for r in e['skills'])
        for k, n in flat(e['skills']).items():
            got[k] = got.get(k, 0) + n
    want = flat(skills_used.section(agents, repo))
    assert got == want and sum(want.values()) == 12


def test_agent_calls_tolerates_missing_or_misaligned_seq(repo):
    """A call without a time (no `seq`, or `seq` not aligned 1:1 with `tu`) lands in the no-stage entry; an aligned one in its act."""
    acts = {'impl': [_act('a1', 100, 200), _act('a2', 100, 200), _act('a3', 100, 200)]}
    bare = A('a1', 'implement', aligned=False).call(None, READ_B)
    skew = A('a2', 'implement').call(150, READ_B).call(151, READ_Y)
    skew.seq.pop()
    ok = A('a3', 'implement').call(150, READ_B)
    got = _where(_by_stage(repo, [bare, skew, ok], acts))
    assert got == {None: {'skills/a/b': 2, 'skills/x/y': 1}, 'impl': {'skills/a/b': 1}}


def _snap_ctx(entries):
    return SimpleNamespace(now=1.0, mode='x', warnings=[], cache={}, task_dir=None, run=None, args=Namespace(laiath=None))


def test_flow_node_skills_count(monkeypatch):
    nodes = [dict(id='plan', label='Plan'), dict(id='impl', label='Implement'), dict(id='check', label='Check')]
    entries = [{'node': 'impl', 'label': 'Implement', 'invoked': 3, 'consulted': 2, 'developed': 1, 'skills': []},
               {'node': 'check', 'label': 'Check', 'invoked': 0, 'consulted': 5, 'developed': 0, 'skills': []},
               {'node': None, 'label': 'No stage', 'invoked': 4, 'consulted': 0, 'developed': 0, 'skills': []}]
    monkeypatch.setattr(collect, 'SECTIONS', [('flow', lambda c: dict(nodes=[dict(n) for n in nodes])),
                                              ('skills_by_stage', lambda c: entries)])
    snap = collect.build_snapshot(_snap_ctx(entries))
    by_id = {n['id']: n for n in snap['flow']['nodes']}
    assert by_id['impl']['skills'] == 3  # the badge is the invoked figure
    assert 'skills' not in by_id['plan'] and 'skills' not in by_id['check']  # no key at a no-use node (DA-7)
    assert not any(w.startswith('skills badges') for w in snap['warnings'])
    # section failing -> default [] and no skills key anywhere
    def boom(c):
        raise RuntimeError('boom')
    monkeypatch.setattr(collect, 'SECTIONS', [('flow', lambda c: dict(nodes=[dict(n) for n in nodes])),
                                              ('skills_by_stage', boom)])
    snap = collect.build_snapshot(_snap_ctx(entries))
    assert snap['skills_by_stage'] == [] and all('skills' not in n for n in snap['flow']['nodes'])


def test_skills_by_stage_registered_after_skills_used():
    names = [k for k, _ in collect.SECTIONS]
    assert names[names.index('skills_used') + 1] == 'skills_by_stage'
    assert collect.DEFAULTS['skills_by_stage'](None) == []


def test_skills_by_stage_section_without_repo():
    ctx = SimpleNamespace(task_dir=None, run=None, warnings=[], cache={}, args=Namespace(laiath=None))
    assert collect.skills_by_stage_section(ctx) == []
