# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""OS-form rows (plan rev 6, K12 / D27 D28 D32 D33 D34 D36 D38): the Problems close rule, the skill-path resolver and the
graph-path helpers read Linux (`/work/laiath/...`, `/home/u/...`) and Windows (`G:\\...`) forms alike.

Every path / command here is a plain string (never `Path()` of a foreign form), there is no `os.sep` and no `sys.platform`
branch, so the module runs unchanged on both OSes. Light: stub agents, a tmp repo, regex calls; no Chrome, node or git.
Row ids: `defect-*` fails on the base patterns and passes on K12; `regress-*` passes on both."""
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import flow_state  # noqa: E402
import problems  # noqa: E402
import server  # noqa: E402
import skills_used  # noqa: E402
from test_harness_monitor_problemclose import (  # noqa: E402
    CLOSED, COMMIT, COMMIT_T, GREEN, NEXT_BU, World, _build)

# the patterns at problems.py:68-70 at 48002353b, verbatim (WP7 Facts section 1)
BASE_GIT_COMMIT = re.compile(r'(?m)(?:^|[;&|(]\s*)git(?:\s+-[cC]\s+\S+)*\s+commit(?![-\w])')
BASE_TASK_NAMED = re.compile(r'\.laiath/tasks/([^/\s`\'",;)]+)')
BASE_TASK_WPLINE = re.compile(r'WP-BRIEF:[^\n]*\.laiath/tasks/([^/\s]+)/')

TASK = '10-29-some-task'

# ---- git commit command forms -------------------------------------------------------------------------------------
COMMIT_MATCH = {
    'regress-cd': 'cd /work/laiath && git commit -m x',
    'regress-C-plain': 'git -C /work/laiath commit',
    'regress-crlf-multiline': 'git add a\r\ngit commit -m x\r\n',
    'regress-continuation-crlf': 'git -c k=v \\\r\n  commit -m x',
    'defect-C-double-quoted-space': 'git -C "dir with space" commit',
    'defect-c-double-quoted-value': 'git -c k="a b" commit',
    'defect-c-single-quoted': "git -c 'user.name=A B' commit",
    'defect-c-escaped-space': 'git -c k=a\\ b commit',
    'defect-C-windows-drive-quoted': 'git -C "G:\\a b" commit',
}
COMMIT_NO_MATCH = {
    'commit-tree': 'S=$(git commit-tree "$(git write-tree)" -p HEAD -m x)',
    'log-grep': 'git log --grep commit',
    'commit-tree-after-quoted-c': 'git -c k="a b" commit-tree',
    'quoted-echo': 'echo "git commit"',
}


def _commit_hit(pattern, cmd):
    return pattern.search(flow_state._cmd_text(cmd)) is not None


@pytest.mark.parametrize('name', list(COMMIT_MATCH))
def test_git_commit_forms_match(name):
    assert _commit_hit(problems._GIT_COMMIT, COMMIT_MATCH[name]), name


@pytest.mark.parametrize('name', list(COMMIT_NO_MATCH))
def test_git_commit_forms_no_match(name):
    assert not _commit_hit(problems._GIT_COMMIT, COMMIT_NO_MATCH[name]), name


@pytest.mark.parametrize('name', list(COMMIT_MATCH))
def test_git_commit_forms_close_row(monkeypatch, name):
    """end to end: the real commit command closes the row (the row stays open on a no-match form)."""
    w = World(monkeypatch)
    _build(w, commits=((COMMIT_T, COMMIT_MATCH[name], ''),))
    p = w.problem()
    assert p['state'] == 'fixed' and p['closed_by'] == CLOSED and p['close_t'] == COMMIT_T, (name, p['state'])


@pytest.mark.parametrize('name', list(COMMIT_NO_MATCH))
def test_git_commit_forms_no_match_row_open(monkeypatch, name):
    w = World(monkeypatch)
    _build(w, commits=((COMMIT_T, COMMIT_NO_MATCH[name], ''),))
    assert w.problem()['state'] == 'open', name


def test_git_commit_forms():
    """one name for the family (V01 evidence): every match row matches, every no-match row does not."""
    assert all(_commit_hit(problems._GIT_COMMIT, c) for c in COMMIT_MATCH.values())
    assert not any(_commit_hit(problems._GIT_COMMIT, c) for c in COMMIT_NO_MATCH.values())


# ---- task path forms ----------------------------------------------------------------------------------------------
TASK_PATHS = {
    'regress-slash': f'.laiath/tasks/{TASK}/wp/WP-BUILD-ULT.md',
    'regress-posix-abs': f'/work/laiath/.laiath/tasks/{TASK}/wp/WP-BUILD-ULT.md',
    'defect-backslash-relative': f'.laiath\\tasks\\{TASK}\\wp\\WP-BUILD-ULT.md',
    'defect-windows-abs': f'C:\\work\\repo\\.laiath\\tasks\\{TASK}\\wp\\WP-BUILD-ULT.md',
    'defect-lower-drive': f'c:\\work\\repo\\.laiath\\tasks\\{TASK}\\wp\\WP-BUILD-ULT.md',
    'defect-mixed-slash-then-backslash': f'.laiath/tasks\\{TASK}\\wp\\WP-BUILD-ULT.md',
    'defect-mixed-backslash-then-slash': f'.laiath\\tasks/{TASK}/wp/WP-BUILD-ULT.md',
    'defect-backslash-below-slash-tasks': f'.laiath/tasks/{TASK}\\wp\\WP-BUILD-ULT.md',
    'defect-doubled-backslash': f'C:\\\\work\\\\.laiath\\\\tasks\\\\{TASK}\\\\wp\\\\WP-BUILD-ULT.md',
}


def _brief_line(path):
    return 'SUBTASK: t9\nWP-BRIEF: ' + path


@pytest.mark.parametrize('name', list(TASK_PATHS))
def test_task_path_forms(name):
    path = TASK_PATHS[name]
    m = problems._TASK_NAMED.search(path)
    assert m is not None and m.group(1) == TASK, (name, m and m.group(1))
    assert problems._TASK_NAMED.findall(path) == [TASK]
    w = problems._TASK_WPLINE.search(_brief_line(path))
    assert w is not None and w.group(1) == TASK, (name, w and w.group(1))
    # the NEXT line form names the task the same way
    assert problems._TASK_NAMED.findall('NEXT: build-ult ' + path + ' rows U1') == [TASK]


STAGE_B = {'stage_prompt_text': _brief_line(TASK_PATHS['defect-windows-abs'].replace(TASK, 'task-b'))}
OWN_B = r'task .laiath\tasks\task-b\ ULT failure'
E2E_TASK_ROWS = {
    'backslash-brief-of-other-task': ('open', dict(STAGE_B, dbg_prompt='task .laiath/tasks/task-a/ ULT failure')),
    'backslash-brief-of-same-task': ('fixed', dict(STAGE_B, dbg_prompt='task .laiath/tasks/task-b/ ULT failure')),
    'doubled-backslash-brief-of-other-task': ('open', dict(
        stage_prompt_text=_brief_line(TASK_PATHS['defect-doubled-backslash'].replace(TASK, 'task-b')),
        dbg_prompt='task .laiath/tasks/task-a/ ULT failure')),
    'next-line-backslash-other-task': ('open', dict(
        hb_msg=r'NEXT: build-ult C:\work\.laiath\tasks\task-a\wp\WP-BUILD-ULT.md rows U1')),
    'next-line-backslash-same-task': ('fixed', dict(
        hb_msg=r'NEXT: build-ult C:\work\.laiath\tasks\task-b\wp\WP-BUILD-ULT.md rows U1')),
    'next-line-doubled-backslash-other-task': ('open', dict(
        hb_msg='NEXT: build-ult ' + TASK_PATHS['defect-doubled-backslash'].replace(TASK, 'task-a') + ' rows U1')),
    # K12 (d), RT-30: the guard reads every task the hand-off names
    'prompt-first-foreign-backslash-then-own-slash': ('fixed', dict(
        dbg_prompt=r'pytest tmp C:\x\.laiath\tasks\10-14-sim-task\wp\x.md then .laiath/tasks/task-b/ ULT failure')),
    'prompt-first-foreign-slash-then-own-slash': ('fixed', dict(
        dbg_prompt='pytest tmp C:/x/.laiath/tasks/10-14-sim-task/wp/x.md then .laiath/tasks/task-b/ ULT failure')),
    'own-backslash-only': ('fixed', dict(dbg_prompt=OWN_B)),
    'foreign-backslash-only': ('open', dict(dbg_prompt=r'task .laiath\tasks\task-a\ ULT failure')),
}


@pytest.mark.parametrize('name', list(E2E_TASK_ROWS))
def test_task_path_forms_close_row(monkeypatch, name):
    expect, kw = E2E_TASK_ROWS[name]
    w = World(monkeypatch)
    _build(w, **kw)
    p = w.problem()
    assert p['state'] == expect, (name, p['state'], p['closed_by'])
    if expect == 'fixed':
        assert p['closed_by'] == CLOSED and p['close_t'] == COMMIT_T
    else:
        assert p['closed_by'] == '' and 'close_t' not in p


# ---- CRLF reports -------------------------------------------------------------------------------------------------
CRLF_GREEN = 'Implementation Complete\r\n| U | command | result |\r\n| U1 | pytest | PASS |\r\n'
CRLF_ROWS = {
    'handback-next-build-ult': ('fixed', dict(hb_msg='## Debug Report: x\r\n### Reproduction\r\n- Observed: crash\r\n'
                                                     'NEXT: build-ult wp/WP-BUILD-ULT.md rows U1\r\n')),
    'handback-next-named-task-at-line-end': ('fixed', dict(hb_msg='NEXT: build-ult .laiath/tasks/task-b\r\n')),
    'handback-next-other-task': ('open', dict(hb_msg='NEXT: build-ult .laiath/tasks/task-a/wp/WP-BUILD-ULT.md rows U1\r\n')),
    'stage-report-green': ('fixed', dict(stage_hb=CRLF_GREEN)),
    'stage-report-not-mine': ('open', dict(stage_hb='Report\r\nNOT-MINE: FAIL -> debug C:/x/U1-r2.log\r\n')),
    'stage-report-blocked': ('open', dict(stage_hb='BLOCKED: no testset\r\nmore\r\n')),
    'stage-report-incomplete-after-blank': ('open', dict(stage_hb='\r\nINCOMPLETE: U1 not run\r\n')),
    'stage-prompt-crlf': ('fixed', dict(stage_prompt_text='SUBTASK: t9\r\nWP-BRIEF: .laiath/tasks/task-b/wp/WP-BUILD-ULT.md\r\n')),
    'stage-prompt-crlf-other-task': ('open', dict(
        stage_prompt_text='SUBTASK: t9\r\nWP-BRIEF: .laiath/tasks/task-b/wp/WP-BUILD-ULT.md\r\n',
        dbg_prompt='task .laiath/tasks/task-a/ ULT failure')),
    'commit-crlf-lines': ('fixed', dict(commits=((COMMIT_T, 'git add a\r\ngit commit -q -m x\r\n', ''),))),
    'commit-continuation-crlf': ('fixed', dict(commits=((COMMIT_T, 'git commit \\\r\n  -q -m x', ''),))),
}


@pytest.mark.parametrize('name', list(CRLF_ROWS))
def test_crlf_report_forms(monkeypatch, name):
    expect, kw = CRLF_ROWS[name]
    w = World(monkeypatch)
    _build(w, **kw)
    p = w.problem()
    assert p['state'] == expect, (name, p['state'], p['closed_by'])
    # the same row with LF line ends gives the same state
    lf = {k: (v.replace('\r\n', '\n') if isinstance(v, str) else v) for k, v in kw.items()}
    if 'commits' in kw:
        lf['commits'] = tuple((t, c.replace('\r\n', '\n'), f) for t, c, f in kw['commits'])
    w2 = World(monkeypatch)
    _build(w2, **lf)
    assert w2.problem()['state'] == expect, (name, 'lf')


# ---- skill path forms ---------------------------------------------------------------------------------------------
FILES = {
    '.claude/commands/laiath/check.md': '# check\n',
    'skills/a/b/SKILL.md': '# b\n',
    'skills/x/y/SKILL.md': '# y\n',
}
A_B, X_Y = 'skills/a/b', 'skills/x/y'
NODES = [('plan', 'Plan'), ('impl', 'Implement')]
PREFIXES = {
    'container': '/work/laiath/',
    'home': '/home/u/x/',
    'windows': 'C:\\work\\repo\\',
    'windows-slash': 'C:/work/repo/',
    'lower-drive': 'c:\\work\\repo\\',
}


def _abs(form, rel):
    p = PREFIXES[form] + rel
    return p.replace('/', '\\') if '\\' in PREFIXES[form] else p


class Ag:
    """Stub of hra_lib.Agent: the fields skills_used reads, `seq` aligned 1:1 with `tu`."""

    def __init__(self, aid='a1', typ='implement'):
        self.aid, self.type = aid, typ
        self.tu, self.results, self.not_run, self.seq = {}, {}, set(), []

    def call(self, t, name, inp, text='ok'):
        tid = 'tu%d' % len(self.tu)
        self.tu[tid] = (name, inp)
        self.results[tid] = (False, text)
        self.seq.append((t, name, inp, 'm%d' % len(self.tu)))
        return self


@pytest.fixture
def repo(tmp_path):
    for rel, text in FILES.items():
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text, encoding='utf-8')
    return tmp_path


SKILL_ROWS = {
    'read': (lambda f: [('Read', {'file_path': _abs(f, 'skills/a/b/SKILL.md')}, 'ok'),
                        ('Read', {'file_path': _abs(f, '.claude/commands/laiath/check.md')}, 'ok')],
             {A_B: {'consulted': 1}, 'laiath:check': {'consulted': 1}}),
    'read-other-skill': (lambda f: [('Read', {'file_path': _abs(f, 'skills/x/y/SKILL.md')}, 'ok')],
                         {X_Y: {'consulted': 1}}),
    'grep-not-counted': (lambda f: [('Grep', {'pattern': 'q', 'path': _abs(f, 'skills/a/b')}, 'No files found'),
                                    ('Grep', {'pattern': 'q'}, 'Found 2 files\n' + _abs(f, 'skills/a/b/SKILL.md') + '\n'
                                     + _abs(f, 'skills/x/y/SKILL.md') + ':12:x')], {}),
    'glob-not-counted': (lambda f: [('Glob', {'pattern': '**/SKILL.md'}, _abs(f, 'skills/a/b/SKILL.md') + '\n'
                                     + _abs(f, 'skills/x/y/SKILL.md'))], {}),
    'bash-token': (lambda f: [('Bash', {'command': 'cat ' + _abs(f, 'skills/a/b/SKILL.md') + ' | head -5'}, 'x')],
                   {A_B: {'consulted': 1}}),
}


def _calls_of(repo, form, row):
    mk, _expect = SKILL_ROWS[row]
    ag = Ag()
    for k, (name, inp, text) in enumerate(mk(form)):
        ag.call(150 + k, name, inp, text)
    return ag


def _by_skill(rows):
    return {r['skill']: {f: a[f] for a in r['agents'] for f in ('invoked', 'consulted', 'developed') if a[f]}
            for r in rows}


@pytest.mark.parametrize('row', list(SKILL_ROWS))
def test_skill_path_forms(repo, row):
    """D28 / D36 (RT-48, RT-49): each OS form of one tool call reaches the same skill keys and the same stage."""
    expect = SKILL_ROWS[row][1]
    acts = {'impl': [{'aid': 'a1', 't': 100, 't_end': 200}]}
    seen = {}
    for form in PREFIXES:
        ag = _calls_of(repo, form, row)
        got = _by_skill(skills_used.section({'a1': ag}, repo))
        assert got == expect, (row, form, got)
        stages = skills_used.by_stage({'a1': ag}, repo, acts, NODES)
        seen[form] = [(e['node'], [(r['skill'], r['consulted']) for r in e['skills']]) for e in stages]
    first = next(iter(seen.values()))
    assert (first and first[0][0] == 'impl') if expect else first == []  # a not-counted call has no stage entry
    assert all(v == first for v in seen.values()), seen


def test_skill_path_forms_lower_drive_key_equals_upper(repo):
    r = skills_used.Resolver(repo)
    keys = {r.resolve_path(_abs(f, 'skills/a/b/SKILL.md')) for f in ('windows', 'lower-drive', 'container')}
    assert keys == {A_B}


# ---- graph path forms ---------------------------------------------------------------------------------------------
GRAPH_FORMS = {
    'container': '/work/laiath/.laiath/tasks/T1/debug-graph.json',
    'windows': 'C:\\work\\.laiath\\tasks\\T1\\debug-graph.json',
    'windows-slash': 'C:/work/.laiath/tasks/T1/debug-graph.json',
    'case': '/mon/Laiath/.LAIATH/tasks/t1/Debug-Graph.JSON',
}


def test_graph_path_forms(tmp_path):
    keys = {name: server._gpath_key(p) for name, p in GRAPH_FORMS.items()}
    assert set(keys.values()) == {('t1', 'debug-graph.json')}, keys
    assert server._gpath_key('') is None and server._gpath_key(None) is None and server._gpath_key('///') is None
    # `_cites`: a native gpath (as `_graph_paths` builds it from the task dir) is cited by the three text forms
    gpath = str(tmp_path / '.laiath' / 'tasks' / 'T1' / 'debug-graph.json')
    for name in ('container', 'windows', 'windows-slash'):
        assert problems._cites(f'NEXT: resume-debug {GRAPH_FORMS[name]} -- after', gpath), name
    assert problems._cites('NEXT: resume-debug .laiath/tasks/T1/debug-graph.json', gpath)
    assert problems._cites('see debug-graph.json', gpath)
    assert not problems._cites('NEXT: resume-debug /work/laiath/.laiath/tasks/T2/debug-graph.json', gpath)
    assert not problems._cites('C:\\work\\.laiath\\tasks\\T2\\debug-graph.json', gpath)
    assert not problems._cites('/work/laiath/.laiath/tasks/T1/debug-graph-2.json', gpath)


# ---- the base patterns fail the defect rows (D34, RT-47) ------------------------------------------------------------
def test_defect_rows_fail_on_base():
    """Each `defect-*` row is NOT read right by the base pattern and IS by the module's; each `regress-*` row is read
    right by both. 'Read right' = the pattern matches (commit rows) / yields the expected task name (task rows)."""
    n = 0
    for name, cmd in COMMIT_MATCH.items():
        base, now = _commit_hit(BASE_GIT_COMMIT, cmd), _commit_hit(problems._GIT_COMMIT, cmd)
        assert now, name
        assert base == name.startswith('regress-'), (name, base)
        n += name.startswith('defect-')
    for name, path in TASK_PATHS.items():
        line = _brief_line(path)
        base_named, base_wp = BASE_TASK_NAMED.search(path), BASE_TASK_WPLINE.search(line)
        base_ok = (base_named is not None and base_named.group(1) == TASK
                   and base_wp is not None and base_wp.group(1) == TASK)
        now_named, now_wp = problems._TASK_NAMED.search(path), problems._TASK_WPLINE.search(line)
        assert now_named.group(1) == TASK and now_wp.group(1) == TASK, name
        assert base_ok == name.startswith('regress-'), (name, base_named and base_named.group(1), base_wp and base_wp.group(1))
        n += name.startswith('defect-')
    assert n >= 10
    # the embedded base text is the pattern the close rule used: both agree on every no-match row too
    for cmd in COMMIT_NO_MATCH.values():
        assert not _commit_hit(BASE_GIT_COMMIT, cmd) and not _commit_hit(problems._GIT_COMMIT, cmd)


# ---- reference.md is OS neutral (D33, RT-46) ------------------------------------------------------------------------
_DRIVE_PATH = re.compile(r'\b[A-Za-z]:[/\\]')
_GIT_BASH_C = re.compile(r'(?<![\w.-])/c/')


def test_reference_os_neutral():
    doc_files = [HERE.parent / 'reference.md', *sorted((HERE.parent / 'modules').glob('*.md'))]
    for path in doc_files:
        rel = path.relative_to(HERE.parent).as_posix()
        text = path.read_text(encoding='utf-8')
        for no, line in enumerate(text.splitlines(), 1):
            if _DRIVE_PATH.search(line):
                assert '/work/' in line or '/home/' in line, f'{rel}:{no} names a drive-letter path with no POSIX form'
            assert not _GIT_BASH_C.search(line), f'{rel}:{no} holds a Git-Bash /c/ path'
