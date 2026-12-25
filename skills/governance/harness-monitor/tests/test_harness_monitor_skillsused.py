# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""skills_used.py (plan K4/K5): Resolver names, per-tool extraction, counting rules, cache. Stub agents + a tmp repo."""
import glob
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import skills_used  # noqa: E402

FILES = {
    '.claude/commands/laiath/check.md': '# check\n',
    'skills/a/b/SKILL.md': '# b\n',
    'skills/a/b/ref/x.md': 'x\n',
    'skills/x/y/SKILL.md': '# y\n',
    'skills/lc/d/skill.md': '# d\n',
    'skills/test/flat.md': 'flat\n',
    'skills/test/README.md': 'readme\n',
    'skills/governance/scripts/tool.py': 'x = 1\n',
    '.harness/INDEX.md': '# index\n',
    '.harness/skills/definitions/test/s.yaml': 'id: S-1\nname: regname\nsource: "skills/a/b/SKILL.md"\n',
    '.claude/skills/x/SKILL.md': '# not a skill here\n',
}


@pytest.fixture
def repo(tmp_path):
    for rel, text in FILES.items():
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text, encoding='utf-8')
    return tmp_path


class A:
    """Stub of hra_lib.Agent: only the fields skills_used reads."""

    def __init__(self, type='main', aid='a1'):
        self.aid, self.type = aid, type
        self.tu, self.results, self.not_run = {}, {}, set()

    def call(self, name, inp, text='ok', is_error=False, answered=True, denied=False):
        tid = 'tu%d' % len(self.tu)
        self.tu[tid] = (name, inp)
        if answered:
            self.results[tid] = (is_error or denied, text)
        if denied:
            self.not_run.add(tid)
        return self


FIGURES = ('invoked', 'consulted', 'developed')


def _by_skill(rows, agent_type):
    return {r['skill']: {f: a[f] for a in r['agents'] if a['type'] == agent_type for f in FIGURES if a[f]}
            for r in rows}


@pytest.mark.parametrize('path,expect', [
    ('.claude/commands/laiath/check.md', 'laiath:check'),
    ('skills/a/b/SKILL.md', 'skills/a/b'),
    ('skills/a/b/ref/x.md', 'skills/a/b'),
    ('skills/a/b', 'skills/a/b'),
    ('skills/a/b/', 'skills/a/b'),
    ('skills/lc/d/skill.md', 'skills/lc/d'),
    ('skills/lc/d', 'skills/lc/d'),
    ('skills/test/flat.md', 'skills/test/flat.md'),
    ('skills/test/README.md', None),
    ('skills/governance/scripts/tool.py', None),
    ('.harness/INDEX.md', None),
    ('.harness/skills/definitions/test/s.yaml', 'skills/a/b'),
    ('.claude/skills/x/SKILL.md', None),
    ('~/.claude/skills/x/SKILL.md', None),
    ('skills/', None),
    ('skills', None),
    ('skills/a', None),
    ('skills\\a\\b\\SKILL.md', 'skills/a/b'),
    ('C:/tmp/x.md', None),
    ('../skills/a/b/SKILL.md', None),
    ('', None),
])
def test_resolve_names(repo, path, expect):
    r = skills_used.Resolver(repo)
    assert r.resolve_path(path) == expect


def test_resolve_absolute_repo_paths(repo):
    r = skills_used.Resolver(repo)
    p = str(repo / 'skills' / 'a' / 'b' / 'SKILL.md')
    assert r.resolve_path(p) == 'skills/a/b'
    assert r.resolve_path(p.replace('/', '\\')) == 'skills/a/b'
    assert r.resolve_path('G:/other/skills/a/b/SKILL.md') == 'skills/a/b'
    assert r.resolve_path('/work/laiath/.harness/skills/definitions/test/s.yaml') == 'skills/a/b'


def test_resolve_skill_names(repo):
    r = skills_used.Resolver(repo)
    assert r.resolve_skill('laiath:check') == 'laiath:check'
    assert r.resolve_skill('check') == 'laiath:check'
    assert r.resolve_skill('regname') == 'skills/a/b'
    assert r.resolve_skill('d') == 'skills/lc/d'
    assert r.resolve_skill('laiath:nope') is None
    assert r.resolve_skill('plugin:check') is None
    assert r.resolve_skill('nope') is None
    assert r.resolve_skill('../x') is None


A_B, X_Y = 'skills/a/b', 'skills/x/y'
CASES = {
    'skill-laiath': ([('Skill', {'skill': 'laiath:check'}, 'ok')], {'laiath:check': {'invoked': 1}}),
    'skill-bare': ([('Skill', {'skill': 'check'}, 'ok')], {'laiath:check': {'invoked': 1}}),
    'skill-registry-name': ([('Skill', {'skill': 'regname'}, 'ok')], {A_B: {'invoked': 1}}),
    'skill-unknown-not-counted': ([('Skill', {'skill': 'nonexistent'}, 'ok'), ('Skill', {'skill': 'plug:foo'}, 'ok')], {}),
    'read': ([('Read', {'file_path': 'skills/a/b/ref/x.md'}, 'ok')], {A_B: {'consulted': 1}}),
    'grep-input-not-counted': ([('Grep', {'pattern': 'q', 'path': 'skills/a/b', 'glob': '*.md'}, 'No files found'),
                    ('Grep', {'pattern': 'q', 'glob': 'skills/x/y/*.md'}, 'No files found')],
                   {}),
    'glob-pattern-not-counted': ([('Glob', {'pattern': 'skills/a/b/**/*.md'}, 'No files found'),
                      ('Glob', {'pattern': '**/SKILL.md', 'path': 'skills/x/y'}, 'No files found'),
                      ('Glob', {'pattern': '**/*.md', 'path': 'skills'}, 'No files found')],
                     {}),
    'grep-result-lines-not-counted': ([('Grep', {'pattern': 'q'}, 'skills/a/b/SKILL.md:3:foo\nskills/x/y/SKILL.md\n--\nskills/test/README.md:2')],
                          {}),
    'bash-path': ([('Bash', {'command': 'cat skills/a/b/SKILL.md | head -5'}, 'x'),
                   ('Bash', {'command': 'ls -la "skills/test/flat.md"; echo hi'}, 'x')],
                  {A_B: {'consulted': 1}}),  # cat of a doc is consulted; ls is not counted
    'bash-heredoc-ignored': ([('Bash', {'command': "cat > .laiath/tmp/z <<'EOF'\nskills/a/b/SKILL.md\nEOF\necho done"}, 'x'),
                              ('Bash', {'command': 'cat <<EOF\nskills/a/b/SKILL.md\nEOF\ncat skills/x/y/SKILL.md'}, 'x'),
                              ('Bash', {'command': 'cat <<-EOF\n\tskills/a/b/SKILL.md\n\tEOF\n'}, 'x')],
                             {X_Y: {'consulted': 1}}),
    'agent-prompt-ignored': ([('Agent', {'prompt': 'read skills/a/b/SKILL.md', 'subagent_type': 'plan'}, 'x')], {}),
    'write-edit-developed': ([('Write', {'file_path': 'skills/a/b/SKILL.md', 'content': 'x'}, 'x'),
                              ('Edit', {'file_path': 'skills/a/b/SKILL.md'}, 'x')], {A_B: {'developed': 2}}),
    'bash-script-invoked': ([('Bash', {'command': 'python skills/a/b/scripts/run.py --x'}, 'x')], {A_B: {'invoked': 1}}),
    'two-files-one-skill-one-count': ([('Bash', {'command': 'cat skills/a/b/SKILL.md skills/a/b/ref/x.md'}, 'x')],
                                      {A_B: {'consulted': 1}}),
    'two-skills-one-call': ([('Bash', {'command': 'cat skills/a/b/SKILL.md skills/x/y/SKILL.md'}, 'x')],
                            {A_B: {'consulted': 1}, X_Y: {'consulted': 1}}),
    'grep-result-windows-drive-not-counted': (
        [('Grep', {'pattern': 'q'}, 'C:\\work\\repo\\skills\\a\\b\\SKILL.md:12:foo'),
         ('Glob', {'pattern': 'q'}, 'Found 2 files\nC:/work/repo/skills/x/y/SKILL.md')],
        {}),
    'found-n-files-line-only': ([('Grep', {'pattern': 'q'}, 'Found 2 files\nNo files found')], {}),
    'container-path': ([('Read', {'file_path': '/work/laiath/skills/a/b/SKILL.md'}, 'ok'),
                        ('Read', {'file_path': '/work/laiath/.claude/commands/laiath/check.md'}, 'ok')],
                       {A_B: {'consulted': 1}, 'laiath:check': {'consulted': 1}}),
    'home-claude-skills-none': ([('Read', {'file_path': 'C:/Users/u/.claude/skills/x/SKILL.md'}, 'ok')], {}),
}


@pytest.mark.parametrize('cid', sorted(CASES))
def test_methods_and_extraction(repo, cid):
    calls, expect = CASES[cid]
    ag = A()
    for name, inp, text in calls:
        ag.call(name, inp, text)
    rows = skills_used.section({'a1': ag}, repo)
    assert _by_skill(rows, 'main') == expect


def test_result_list_of_blocks(repo):
    """A list-of-blocks tool_result arrives JSON-dumped; its text lines still count (K5)."""
    blocks = json.dumps([{'type': 'text', 'text': 'Found 2 files\nskills/a/b/SKILL.md:3:foo'},
                         {'type': 'text', 'text': 'skills/x/y/SKILL.md'}])
    ag = A().call('Grep', {'pattern': 'q'}, blocks).call('Glob', {'pattern': 'q'}, blocks)
    assert _by_skill(skills_used.section({'a1': ag}, repo), 'main') == {}  # Grep / Glob are not counted (D73)
    plain = A().call('Grep', {'pattern': 'q'}, '[not json\nskills/a/b/SKILL.md:1:x')
    assert _by_skill(skills_used.section({'a1': plain}, repo), 'main') == {}


def test_section_counts_attribution_and_errors(repo):
    d1 = A('debug', 'd1')
    d1.call('Read', {'file_path': 'skills/a/b/SKILL.md'})
    d1.call('Read', {'file_path': 'skills/a/b/SKILL.md'}, 'File does not exist', is_error=True)
    d1.call('Read', {'file_path': 'skills/a/b/SKILL.md'}, 'PreToolUse:Read hook error: [x]: denied', denied=True)
    d1.call('Read', {'file_path': 'skills/a/b/SKILL.md'}, answered=False)
    d1.call('Bash', {'command': 'cat skills/a/b/SKILL.md skills/a/b/ref/x.md'})
    d2 = A('debug', 'd2')
    d2.call('Read', {'file_path': 'skills/a/b/ref/x.md'})
    d2.call('Grep', {'pattern': 'q', 'path': 'skills/a/b'}, 'No files found')
    m = A('main', 'm')
    m.call('Skill', {'skill': 'laiath:check'})
    m.call('Read', {'file_path': 'skills/a/b/SKILL.md'})
    m.call('Read', {'file_path': 'skills/test/flat.md'})
    rows = skills_used.section({'d1': d1, 'd2': d2, 'm': m}, repo)
    # rows by (-invoked, -consulted, skill): the Skill call first, then 4 consulted, then 1; d2's Grep is not counted
    assert [r['skill'] for r in rows] == ['laiath:check', 'skills/a/b', 'skills/test/flat.md']
    top = rows[1]
    assert (top['calls'], top['invoked'], top['consulted'], top['developed']) == (0, 0, 4, 0)
    assert [(a['type'], a['consulted']) for a in top['agents']] == [('debug', 3), ('main', 1)]
    assert top['agents'][0] == {'type': 'debug', 'invoked': 0, 'consulted': 3, 'developed': 0}
    assert top['agents'][1] == {'type': 'main', 'invoked': 0, 'consulted': 1, 'developed': 0}
    for r in rows:
        assert r['calls'] == r['invoked']
        for f in FIGURES:
            assert r[f] == sum(a[f] for a in r['agents'])
        assert all(set(a) == {'type', 'invoked', 'consulted', 'developed'} for a in r['agents'])
    assert rows[0]['agents'] == [{'type': 'main', 'invoked': 1, 'consulted': 0, 'developed': 0}]


def test_resolver_cached_no_walk(repo, monkeypatch):
    ag = A('debug', 'd1')
    ag.call('Read', {'file_path': 'skills/a/b/SKILL.md'})
    ag.call('Bash', {'command': 'cat skills/lc/d/skill.md'})
    agents = {'d1': ag}
    first = skills_used.section(agents, repo)
    assert {r['skill'] for r in first} == {'skills/a/b', 'skills/lc/d'}

    def boom(*a, **k):
        raise AssertionError('walk over skills/')
    orig_glob = glob.glob

    def glob_guard(*a, **k):
        if k.get('recursive'):
            boom()
        return orig_glob(*a, **k)
    monkeypatch.setattr(os, 'walk', boom)
    monkeypatch.setattr(Path, 'rglob', boom)
    monkeypatch.setattr(glob, 'glob', glob_guard)
    calls = []
    orig_stat, orig_listdir = os.stat, os.listdir

    def stat(p, *a, **k):
        calls.append(os.fspath(p).replace('\\', '/'))
        return orig_stat(p, *a, **k)

    def listdir(p='.'):
        calls.append(os.fspath(p).replace('\\', '/'))
        return orig_listdir(p)
    monkeypatch.setattr(os, 'stat', stat)
    monkeypatch.setattr(os, 'listdir', listdir)

    r1 = skills_used.resolver(repo)
    assert skills_used.section(agents, repo) == first
    assert not [c for c in calls if '/skills/a/b' in c or '/skills/lc/d' in c]  # nothing resolved again
    assert skills_used.resolver(repo) is r1                                   # unchanged mtimes keep the Resolver

    # a new call (len(tu) grows) resolves only the new call; resolved dirs come from the memo
    ag.call('Read', {'file_path': 'skills/a/b/ref/x.md'})
    del calls[:]
    again = skills_used.section(agents, repo)
    assert [r['consulted'] for r in again if r['skill'] == 'skills/a/b'] == [2]
    assert not [c for c in calls if c.endswith('/skills/a/b/SKILL.md')]

    # touching a watched dir's mtime rebuilds the Resolver
    area = repo / 'skills' / 'a'
    st = orig_stat(area)
    os.utime(area, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    r2 = skills_used.resolver(repo)
    assert r2 is not r1
    assert skills_used.section(agents, repo) == again
