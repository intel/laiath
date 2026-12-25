# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Part L K8 (V17): skills-used call classification (invoked / consulted / developed), task scope of the counting units,
refs per figure, by-stage totals. Fixtures are harness_sim transcripts and a tmp skills tree; no GPU, no git."""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import harness_sim as hs  # noqa: E402
import server  # noqa: E402
import skills_used  # noqa: E402

mf = hs.mf
B = 'skills/a/b'
FILES = {
    '.claude/commands/laiath/check.md': '# check\n',
    f'{B}/SKILL.md': '# b\n',
    f'{B}/reference.md': '# ref\n',
    f'{B}/scripts/x.py': 'print(1)\n',
    f'{B}/tests/test_x.py': 'def test_x(): pass\n',
    'skills/c/d/SKILL.md': '# d\n',
    'skills/c/d/scripts/y.sh': 'echo y\n',
}
SKILL_B = 'skills/a/b'
SKILL_D = 'skills/c/d'
X = f'{B}/scripts/x.py'
DOC = f'{B}/SKILL.md'
REF = f'{B}/reference.md'
TEST = f'{B}/tests/test_x.py'
Y = 'skills/c/d/scripts/y.sh'


def _sim(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    for rel, text in FILES.items():
        mf._write(sim.root / 'laiath' / rel, text)
    return sim


def _repo(sim):
    return sim.root / 'laiath'


def _ctx(sim, tmp_path, created=None):
    sim.flush()
    if created is not None:
        mf._wjson(sim.td / 'task.json', {'id': hs.TASK, 'title': 'Sim task', 'status': 'in_progress', 'type': 'FE',
                                          'createdTs': mf._iso(created)})
    return collect.load_ctx(server.parse_args(['--out', str(tmp_path / 'out'), '--once', *sim.args()]))


def _append(sim, aid, recs):
    f = sim.sub / f'agent-{aid}.jsonl'
    with open(f, 'a', encoding='utf-8', newline='') as fh:
        fh.write(mf._jl(recs))
    os.utime(f, (sim.now - 60, sim.now - 60))


def _turn(aid, tag, at, text, calls=()):
    """Records of one resumed turn: the user record `text` at `at`, the tool `calls` [(name, input)] at at+5."""
    recs = [mf._user(at, text, f'p-{aid}-{tag}')]
    if calls:
        recs.append(mf._asst(at + 5, f'm_{aid}_{tag}', [mf._tu(f'{aid}_{tag}{k}', n, **i) for k, (n, i) in enumerate(calls)]))
        recs += [mf._result(at + 6 + k, f'{aid}_{tag}{k}', 'ok') for k, _c in enumerate(calls)]
    return recs


def _main_call(sim, t, tid, name, **inp):
    sim.main.append(mf._asst(t, f'mm_{tid}', [mf._tu(tid, name, **inp)], cc=100))
    sim.main.append(mf._result(t + 3, tid, 'ok'))


def _row(rows, skill):
    return next(r for r in rows if r['skill'] == skill)


def _fig(rows, skill):
    r = _row(rows, skill)
    return (r['invoked'], r['consulted'], r['developed'])


def test_classify_table(tmp_path):
    sim = _sim(tmp_path)
    repo = _repo(sim)
    rows = [
        # the Skill tool is always invoked
        ('Skill', {'skill': 'b'}, None, 'invoked'),
        # Read: a doc is consulted, a script or a test file is no usage
        ('Read', {'file_path': DOC}, DOC, 'consulted'),
        ('Read', {'file_path': REF}, REF, 'consulted'),
        ('Read', {'file_path': '.claude/commands/laiath/check.md'}, '.claude/commands/laiath/check.md', 'consulted'),
        ('Read', {'file_path': X}, X, None),
        ('Read', {'file_path': TEST}, TEST, None),
        ('Read', {'file_path': 'src/main.rs'}, 'src/main.rs', None),
        # Edit / Write / MultiEdit / NotebookEdit of a skill file is developed (scripts and tests included)
        ('Edit', {'file_path': DOC}, DOC, 'developed'),
        ('Write', {'file_path': X}, X, 'developed'),
        ('MultiEdit', {'file_path': TEST}, TEST, 'developed'),
        ('NotebookEdit', {'notebook_path': REF}, REF, 'developed'),
        ('Edit', {'file_path': 'src/main.rs'}, 'src/main.rs', None),
        # Grep / Glob tool: never a figure
        ('Grep', {'pattern': 'x', 'path': B}, B, None),
        ('Glob', {'pattern': f'{B}/**/*.py'}, f'{B}/', None),
        # Bash: a skill script in program position (interpreter, flags, env prefix, direct path) is invoked
        ('Bash', {'command': f'python {X} --flag'}, X, 'invoked'),
        ('Bash', {'command': f'python3 -u {X}'}, X, 'invoked'),
        ('Bash', {'command': f'FOO=1 BAR=2 python {X}'}, X, 'invoked'),
        ('Bash', {'command': f'./{X} arg'}, f'./{X}', 'invoked'),
        ('Bash', {'command': f'cd /tmp && bash {Y} 2>&1 | tail -3'}, Y, 'invoked'),
        ('Bash', {'command': f'echo hi; python {X}'}, X, 'invoked'),
        # Bash: a script that is only an argument of something else is not invoked
        ('Bash', {'command': f'python other.py {X}'}, X, None),
        ('Bash', {'command': f'ruff check {X}'}, X, None),
        ('Bash', {'command': f'echo {X}'}, X, None),
        # Bash: a reader program on a doc is consulted, on a script it is no usage
        ('Bash', {'command': f'cat {DOC}'}, DOC, 'consulted'),
        ('Bash', {'command': f'sed -n 1,20p {REF} | head -5'}, REF, 'consulted'),
        ('Bash', {'command': f'Get-Content {DOC}'}, DOC, 'consulted'),
        ('Bash', {'command': f'cat {X}'}, X, None),
        # Bash: a path under the skill's tests/ dir (also a cd into it) is developed
        ('Bash', {'command': f'cd {B}/tests && python -m pytest -q -rA t.py'}, f'{B}/tests', 'developed'),
        ('Bash', {'command': f'python -m pytest {TEST}'}, TEST, 'developed'),
        ('Bash', {'command': f'python {TEST}'}, TEST, 'developed'),
        # Bash: greps, listings, git, diff, cp are no usage, even on tests
        ('Bash', {'command': f'grep -n foo {DOC}'}, DOC, None),
        ('Bash', {'command': f'rg foo {B}/tests'}, f'{B}/tests', None),
        ('Bash', {'command': f'find {B} -name "*.py" | wc -l'}, B, None),
        ('Bash', {'command': f'ls {X}'}, X, None),
        ('Bash', {'command': f'git add {DOC}'}, DOC, None),
        ('Bash', {'command': f'git diff -- {TEST}'}, TEST, None),
        ('Bash', {'command': f'cp {X} /tmp/x.py'}, X, None),
        # Bash: a path only inside a heredoc body is not a command
        ('Bash', {'command': f"python - <<'EOF'\nprint('{X}')\nEOF"}, X, None),
    ]
    for tool, inp, path, want in rows:
        assert skills_used.classify_call(tool, inp, path, repo) == want, (tool, inp, path)
    # one call naming one skill twice: the strongest figure wins, one entry
    res = skills_used.resolver(repo)
    assert res._call_skills('Bash', {'command': f'cat {DOC} && python {X}'}) == {SKILL_B: 'invoked'}
    assert res._call_skills('Bash', {'command': f'python {X} && cd {B}/tests'}) == {SKILL_B: 'developed'}
    assert res._call_skills('Bash', {'command': f'cat {DOC} {Y}'}) == {SKILL_B: 'consulted'}
    assert res._call_skills('Bash', {'command': f'python {X}; bash {Y}'}) == {SKILL_B: 'invoked', SKILL_D: 'invoked'}


def test_grep_glob_not_usage(tmp_path):
    sim = _sim(tmp_path)
    sim.agent('check', f'SUBTASK: t1\ncheck .laiath/tasks/{hs.TASK}', [
        ('Grep', {'pattern': 'x', 'path': B}),
        ('Glob', {'pattern': f'{B}/**/*.py'}),
        ('Bash', {'command': f'grep -rn x {DOC}'}),
        ('Bash', {'command': f'rg x {B}/tests'}),
        ('Bash', {'command': f'ls {B}/scripts'}),
        ('Read', {'file_path': X}),
        ('Read', {'file_path': TEST}),
    ], handback='done')
    ctx = _ctx(sim, tmp_path)
    assert collect.skills_used_section(ctx) == []
    assert skills_used.section(collect.skill_units(ctx), _repo(sim)) == []


def test_main_window_only(tmp_path):
    sim = _sim(tmp_path)
    (sim.td.parent / 'other-task').mkdir(parents=True, exist_ok=True)
    cut = int(sim.start) + 500  # whole seconds: createdTs is written with no fraction
    _main_call(sim, int(sim.start) + 100, 'tm_before', 'Read', file_path=DOC)  # before task_cut: not this task
    _main_call(sim, int(sim.start) + 900, 'tm_after', 'Read', file_path=REF)  # counted
    _main_call(sim, int(sim.start) + 910, 'tm_foreign', 'Bash',
               command=f'cat {DOC} # .laiath/tasks/other-task/prd.md')  # another task's command: dropped
    _main_call(sim, int(sim.start) + 920, 'tm_own', 'Bash', command=f'cat {DOC} # .laiath/tasks/{hs.TASK}/prd.md')  # counted
    ctx = _ctx(sim, tmp_path, created=cut)
    assert collect.task_cut(ctx) == cut
    rows = collect.skills_used_section(ctx)
    assert [(r['skill'], r['invoked'], r['consulted'], r['developed']) for r in rows] == [(SKILL_B, 0, 2, 0)]
    whats = sorted(x['what'] for x in rows[0]['refs']['consulted'])
    assert whats == sorted([REF, f'cat {DOC} # .laiath/tasks/{hs.TASK}/prd.md'])
    main_units = [u for u in collect.skill_units(ctx) if u[0] == 'MAIN']
    assert len(main_units) == 1 and main_units[0][1] == 'MAIN' and main_units[0][3] == cut
    # without a task dir every agent counts whole (no window, nothing dropped)
    whole = skills_used.section({'MAIN': ctx.run.agents['MAIN']}, _repo(sim))
    assert _row(whole, SKILL_B)['consulted'] == 4 and _row(whole, SKILL_B)['refs']['consulted'][0]['seg'] is None


def test_own_segments_only(tmp_path):
    sim = _sim(tmp_path)
    (sim.td.parent / 'other-task').mkdir(parents=True, exist_ok=True)
    base = int(sim.t)
    own = f'.laiath/tasks/{hs.TASK}'
    # agent 1: segment 0 and 2 belong to this task, segment 1 cites only another task (its call is not counted)
    a1 = sim.agent('check', f'SUBTASK: t1\ncheck {own}', [('Read', {'file_path': DOC})], handback='r1')
    _append(sim, a1, _turn(a1, 'b', base + 120, 'SUBTASK: t2\nwork on .laiath/tasks/other-task',
                           calls=[('Read', {'file_path': REF}), ('Bash', {'command': f'python {X}'})]))
    _append(sim, a1, _turn(a1, 'c', base + 240, f'SUBTASK: t3\nnext {own}', calls=[('Read', {'file_path': 'skills/c/d/SKILL.md'})]))
    # agent 2 cites only the other task in its only segment: no unit at all
    a2 = sim.agent('runner', 'SUBTASK: t9\nrun .laiath/tasks/other-task', [('Bash', {'command': f'python {X}'})], handback='r2')
    ctx = _ctx(sim, tmp_path)
    units = collect.skill_units(ctx)
    keys = [u[1] for u in units if u[0] != 'MAIN']
    assert keys == [f'{a1}#0', f'{a1}#2'] and a2 not in {u[0] for u in units}
    rows = collect.skills_used_section(ctx)
    assert _fig(rows, SKILL_B) == (0, 1, 0)  # DOC read of segment 0 only: the foreign segment's REF read and script run are out
    assert _fig(rows, SKILL_D) == (0, 1, 0)
    segs = {r['skill']: r['refs']['consulted'][0]['seg'] for r in rows}
    assert segs == {SKILL_B: 0, SKILL_D: 2}
    ref = _row(rows, SKILL_B)['refs']['consulted'][0]
    assert ref['aid'] == a1 and ref['type'] == 'check' and ref['tool'] == 'Read' and ref['what'] == DOC and ref['t'] is not None


def test_default_figure_invoked(tmp_path):
    sim = _sim(tmp_path)
    own = f'.laiath/tasks/{hs.TASK}'
    # skill b: invoked 1, consulted 3, developed 1; skill d: invoked 2 -> d sorts first
    sim.agent('implement', f'SUBTASK: t1\n{own}', [
        ('Bash', {'command': f'python {X}'}), ('Read', {'file_path': DOC}),
        ('Edit', {'file_path': REF}), ('Bash', {'command': f'bash {Y}'})], handback='r1')
    sim.agent('check', f'SUBTASK: t2\n{own}', [
        ('Read', {'file_path': DOC}), ('Read', {'file_path': REF}), ('Bash', {'command': f'bash {Y}'})], handback='r2')
    sim.agent('plan', f'SUBTASK: t3\n{own}', [('Skill', {'skill': 'check'})], handback='r3')
    ctx = _ctx(sim, tmp_path)
    rows = collect.skills_used_section(ctx)
    for r in rows:
        assert r['calls'] == r['invoked']
        assert r['invoked'] == sum(a['invoked'] for a in r['agents'])
        assert r['consulted'] == sum(a['consulted'] for a in r['agents'])
        assert r['developed'] == sum(a['developed'] for a in r['agents'])
    assert [(r['skill'], r['calls'], r['consulted'], r['developed']) for r in rows] == [
        (SKILL_D, 2, 0, 0), (SKILL_B, 1, 3, 1), ('laiath:check', 1, 0, 0)]
    # ordering: -invoked, -consulted, skill
    keyf = [(-r['invoked'], -r['consulted'], r['skill']) for r in rows]
    assert keyf == sorted(keyf)
    b = _row(rows, SKILL_B)
    assert (b['invoked'], b['consulted'], b['developed']) == (1, 3, 1)
    # agents of a row ordered by (-invoked, -consulted, -developed, type)
    assert [a['type'] for a in b['agents']] == ['implement', 'check']
    assert b['agents'] == [{'type': 'implement', 'invoked': 1, 'consulted': 1, 'developed': 1},
                           {'type': 'check', 'invoked': 0, 'consulted': 2, 'developed': 0}]
    assert _fig(rows, 'laiath:check') == (1, 0, 0)


def test_refs_per_figure(tmp_path):
    sim = _sim(tmp_path)
    own = f'.laiath/tasks/{hs.TASK}'
    long_cmd = f'python {X} --note ' + 'z' * 300
    sim.agent('implement', f'SUBTASK: t1\n{own}', [
        ('Bash', {'command': long_cmd}), ('Bash', {'command': f'python {X}'}), ('Read', {'file_path': DOC}),
        ('Edit', {'file_path': REF}), ('Write', {'file_path': X}), ('Bash', {'command': f'cat {DOC}'})], handback='r1', gap=3)
    ctx = _ctx(sim, tmp_path)
    rows = collect.skills_used_section(ctx)
    r = _row(rows, SKILL_B)
    assert (r['invoked'], r['consulted'], r['developed']) == (2, 2, 2)
    for f in skills_used.FIGURES:
        assert len(r['refs'][f]) == r[f]
        for ref in r['refs'][f]:
            assert set(ref) == {'aid', 'seg', 'type', 'tool', 'what', 't'}
            assert len(ref['what']) <= 160 and ref['t'] is not None
    assert max(len(x['what']) for x in r['refs']['invoked']) == 160
    assert sorted(x['tool'] for x in r['refs']['developed']) == ['Edit', 'Write']
    assert sorted(x['tool'] for x in r['refs']['consulted']) == ['Bash', 'Read']


def test_by_stage_same_counts(tmp_path):
    sim = _sim(tmp_path)
    own = f'.laiath/tasks/{hs.TASK}'
    t_impl = sim.t
    a1 = sim.agent('implement', f'SUBTASK: t1\n{own}', [
        ('Bash', {'command': f'python {X}'}), ('Read', {'file_path': DOC}), ('Edit', {'file_path': REF})], handback='r1', gap=3)
    t_chk = sim.t
    a2 = sim.agent('check', f'SUBTASK: t2\n{own}', [
        ('Read', {'file_path': DOC}), ('Bash', {'command': f'bash {Y}'}), ('Skill', {'skill': 'check'})], handback='r2', gap=3)
    sim.agent('plan', f'SUBTASK: t3\n{own}', [('Read', {'file_path': REF})], handback='r3')  # no act: no-stage entry
    ctx = _ctx(sim, tmp_path)
    units = collect.skill_units(ctx)
    acts = {'impl': [{'aid': a1, 't': t_impl, 't_end': t_impl + 60}], 'check': [{'aid': a2, 't': t_chk, 't_end': t_chk + 60}]}
    nodes = [('impl', 'Implement'), ('check', 'Check')]
    repo = _repo(sim)
    rows = skills_used.section(units, repo)
    stages = skills_used.by_stage(units, repo, acts, nodes)
    assert [e['node'] for e in stages] == ['impl', 'check', None]
    for f in skills_used.FIGURES:
        assert sum(e[f] for e in stages) == sum(r[f] for r in rows)
        for skill in {r['skill'] for r in rows}:
            tot = sum(x[f] for e in stages for x in e['skills'] if x['skill'] == skill)
            assert tot == _row(rows, skill)[f], (f, skill)
    assert all('refs' not in x for e in stages for x in e['skills'])
    assert (stages[0]['invoked'], stages[0]['consulted'], stages[0]['developed']) == (1, 1, 1)
    assert stages[2]['label'] == 'No stage' and stages[2]['consulted'] == 1
    # the live-evidence section is wired: always {uses, cards} (no use here: no capture record, no proc_snapshot call)
    live = collect.live_evidence_section(ctx)
    assert live['uses'] == [] and all(c['used'] == 0 for c in live['cards'])
