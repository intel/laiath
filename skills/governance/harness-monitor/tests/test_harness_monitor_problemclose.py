# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""K1 (plan rev 5): a finished debug row without a testset case id reads `fixed` once its Build+ULT hand-off is proven by a
green Build+ULT stage of the same task and a later successful MAIN `git commit`; K2: the header counts follow."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402

HM = HERE.parent / 'scripts'
sys.path.insert(0, str(HM))
import collect  # noqa: E402
import problems  # noqa: E402
import server  # noqa: E402

heavy = pytest.mark.heavy  # build_snapshot on a Sim may spawn git (flow_verify); the smoke guard only lets marked tests do that

CLOSED = 'Build+ULT green, committed'
NEXT_BU = 'NEXT: build-ult wp/WP-BUILD-ULT.md rows U1 — then resume-debug'
GREEN = 'Implementation Complete\n| U | command | result |\n| U1 | pytest | PASS |'
COMMIT = 'git commit -q -m "m"'
H1, STAGE_T0, STAGE_TS, COMMIT_T = 100.0, 200.0, 300.0, 500.0


def stage_prompt(task):
    return f'SUBTASK: t9\nWP-BRIEF: .laiath/tasks/{task}/wp/WP-BUILD-ULT.md'


def _agent(aid, typ, t0):
    a = collect.hra_lib.Agent(aid=aid, type=typ)
    a.t0 = t0
    return a


def _handback(a, t, msg):
    a.seq.append((t, 'SubagentHandback', {'message': msg}, f'hb{t}'))


def _bash(main, k, t, cmd, err=False, pending=False):
    tid = f'b{k}'
    main.tu[tid] = ('Bash', {'command': cmd})
    main.seq.append((t, 'Bash', {'command': cmd}, f'mb{k}'))
    if not pending:
        main.results[tid] = (err, 'Exit code 1\nboom' if err else 'ok')


class World:
    """A hand-built run: one debug agent `dbg`, optional Build+ULT stages, MAIN Bash calls; times are explicit."""

    def __init__(self, monkeypatch, task_dir=None):
        self.agents, self.prompts, self.running = {}, {}, set()
        self.ctx = SimpleNamespace(run=SimpleNamespace(agents=self.agents), warnings=[], now=1e9, cache={},
                                   task_dir=task_dir)
        monkeypatch.setattr(collect, 'agent_path', lambda c, aid: aid)
        monkeypatch.setattr(collect, 'first_prompt', lambda p: self.prompts.get(p, ''))
        monkeypatch.setattr(collect, 'resolve_ended', lambda c: False)
        monkeypatch.setattr(collect, 'agent_running', lambda a, path, now, ended=False: a.aid in self.running)
        monkeypatch.setattr(collect, 'validation_rows', lambda c: {'committed': {'rows': []}})
        self.main = self.agents['MAIN'] = _agent('MAIN', 'main', 0.0)
        self.k = 0

    def debug(self, prompt, hb_msg, later_hbs=(), later_entries=(), aid='dbg'):
        a = self.agents[aid] = _agent(aid, 'debug', 10.0)
        self.prompts[aid] = prompt
        _handback(a, H1, hb_msg)
        for t, msg in later_hbs:
            _handback(a, t, msg)
        for t in later_entries:
            a.seq.append((t, 'Bash', {'command': 'echo resumed'}, f'e{t}'))
        return a

    def stage(self, aid, prompt, t0, t_s, hb, running=False):
        a = self.agents[aid] = _agent(aid, 'implement', t0)
        self.prompts[aid] = prompt
        if hb is not None:
            _handback(a, t_s, hb)
        if running:
            self.running.add(aid)
        return a

    def bash(self, t, cmd, **kw):
        self.k += 1
        _bash(self.main, self.k, t, cmd, **kw)

    def problem(self, known=frozenset(), aid='dbg'):
        return problems._problem(self.ctx, aid, self.agents[aid], set(known))


def _build(w, hb_msg=NEXT_BU, dbg_prompt='fix the ULT failure', stage_task='task-b', stage_prompt_text=None,
           stage_hb=GREEN, stage_t0=STAGE_T0, stage_ts=STAGE_TS, stage_running=False, commits=((COMMIT_T, COMMIT, ''),),
           later_hbs=(), later_entries=()):
    w.debug(dbg_prompt, hb_msg, later_hbs, later_entries)
    w.stage('stg', stage_prompt_text or stage_prompt(stage_task), stage_t0, stage_ts, stage_hb, running=stage_running)
    for t, cmd, flag in commits:
        w.bash(t, cmd, err=flag == 'err', pending=flag == 'pending')


RED_CELL = '| Row | result |\n| U8 | command | 3 failed. NOT-MINE: FAIL -> debug C:/x/U8-r4.log |'
HB_CASE = '## Debug Report: x\n### Reproduction\n- Observed: crash on C04\nNEXT: build-ult wp/WP-BUILD-ULT.md rows U1'

# name -> (expected state, _build kwargs, World.problem known ids)
ROWS = {
    'green-commit': ('fixed', {}, ()),
    'green-text-names-tokens': ('fixed', dict(stage_hb='All rows green.\nNo NOT-MINE and no LINT-TESTSET items.'), ()),
    'resumed-after-build-ult': ('fixed', dict(later_hbs=[(400.0, 'NEXT: check')]), ()),
    'task-match': ('fixed', dict(hb_msg='NEXT: build-ult .laiath/tasks/task-b/wp/WP-BUILD-ULT.md rows U1'), ()),
    'task-unnamed': ('fixed', dict(stage_task='task-b'), ()),
    'task-from-prompt': ('fixed', dict(dbg_prompt='task .laiath/tasks/task-b/ ULT failure'), ()),
    'testset-present-no-id': ('fixed', {}, ('C99',)),
    'commit-git-c': ('fixed', dict(commits=((COMMIT_T, 'git -c k=v commit -q -m x', ''),)), ()),
    'commit-newline': ('fixed', dict(commits=((COMMIT_T, 'git add a b\ngit commit -q -m x', ''),)), ()),
    'commit-cd': ('fixed', dict(commits=((COMMIT_T, 'cd laiath && git commit -q -m x', ''),)), ()),
    'commit-heredoc': ('fixed', dict(commits=((COMMIT_T, 'git commit -q -m "$(cat <<\'EOF\'\nmsg\nEOF\n)"', ''),)), ()),
    'commit-after-pin': ('fixed', dict(commits=(
        (COMMIT_T - 50, 'git add x && S=$(git commit-tree "$(git write-tree)" -p HEAD -m "m") && echo "S=$S"', ''),
        (COMMIT_T, COMMIT, ''))), ()),
    'next-plan': ('open', dict(hb_msg='NEXT: plan .laiath/tasks/task-b — approve edits, then build-ult wp/WP-BUILD-ULT.md rows U1'), ()),
    'red-not-mine-cell': ('open', dict(stage_hb=RED_CELL), ()),
    'red-not-mine-line': ('open', dict(stage_hb='Report\nNOT-MINE: FAIL -> debug C:/x/U1-r2.log'), ()),
    'red-kernel': ('open', dict(stage_hb='NOT-MINE: KERNEL -> kernel-design-impl C:/x/k.log'), ()),
    'red-lint': ('open', dict(stage_hb='LINT-TESTSET V03 bin-without-build'), ()),
    'red-blocked': ('open', dict(stage_hb='BLOCKED: no testset to lint'), ()),
    'red-incomplete': ('open', dict(stage_hb='\nINCOMPLETE: U1 not run'), ()),
    'stage-before-handoff': ('open', dict(stage_t0=50.0, stage_ts=60.0), ()),
    'stage-no-handback': ('open', dict(stage_hb=None), ()),
    'stage-running': ('open', dict(stage_hb=None, stage_running=True), ()),
    'no-commit': ('open', dict(commits=()), ()),
    'commit-before-stage': ('open', dict(commits=((250.0, COMMIT, ''),)), ()),
    'commit-tree-only': ('open', dict(commits=((COMMIT_T, 'S=$(git commit-tree "$(git write-tree)" -p HEAD -m x)', ''),)), ()),
    'commit-error': ('open', dict(commits=((COMMIT_T, COMMIT, 'err'),)), ()),
    'commit-pending': ('open', dict(commits=((COMMIT_T, COMMIT, 'pending'),)), ()),
    'git-log-decoy': ('open', dict(commits=((COMMIT_T, 'git log --grep commit', ''),)), ()),
    'commit-in-heredoc-body': ('open', dict(commits=((COMMIT_T, "cat <<'EOF' > f\ngit commit -m x\nEOF", ''),)), ()),
    'has-case-ids': ('open', dict(hb_msg=HB_CASE), ('C04',)),
    'resumed-running': ('open', dict(later_entries=[150.0]), ()),
    'task-mismatch': ('open', dict(dbg_prompt='task .laiath/tasks/task-a/ ULT failure'), ()),
    'task-mismatch-next': ('open', dict(hb_msg='NEXT: build-ult .laiath/tasks/task-a/wp/WP-BUILD-ULT.md rows U1'), ()),
}


@pytest.mark.parametrize('name', list(ROWS))
def test_build_ult_close_matrix(monkeypatch, name):
    expect, kw, known = ROWS[name]
    w = World(monkeypatch)
    _build(w, **kw)
    p = w.problem(known)
    assert p['state'] == expect, (name, p['state'], p['closed_by'])
    if expect == 'fixed':
        assert p['closed_by'] == CLOSED
        assert p['close_t'] == COMMIT_T
    else:
        assert p['closed_by'] == '' and 'close_t' not in p


def test_stage_helper_runs_once_per_ctx(monkeypatch):
    w = World(monkeypatch)
    _build(w)
    w.problem()
    first = w.ctx.cache['prob_stage_close']
    w.problem()
    assert w.ctx.cache['prob_stage_close'] is first


def test_testsetless_build_ult_fix_reads_fixed(monkeypatch, tmp_path):
    """[invariant] no validation-testset.yaml in the task dir: a debug whose fix is proven by Build+ULT + commit is fixed,
    whether or not its prompt / report name plan ids that look like case ids."""
    td = tmp_path / 'task'
    td.mkdir()
    assert not (td / 'validation-testset.yaml').exists()
    # arm 1: no id token anywhere
    w = World(monkeypatch, task_dir=td)
    _build(w)
    [row] = problems._problems(w.ctx)
    assert row['cases'] == [] and row['state'] == 'fixed' and row['closed_by'] == CLOSED
    # arm 2: plan ids in the prompt and the report (unfiltered without a testset, so `cases` is not empty)
    w = World(monkeypatch, task_dir=td)
    _build(w, dbg_prompt='fix K10 pending last_dur',
           hb_msg='## Debug Report: x\n### Reproduction\n- Observed: D14 shows a wrong value\n' + NEXT_BU)
    [row] = problems._problems(w.ctx)
    assert {'K10', 'D14'} & set(row['cases']), row['cases']
    assert row['state'] == 'fixed' and row['closed_by'] == CLOSED and row['close_t'] == COMMIT_T


def test_close_time_feeds_last_seen(monkeypatch):
    w = World(monkeypatch)
    _build(w)
    p = w.problem()
    a = w.agents['dbg']
    assert problems._debug_last_seen(p, a, lambda: {}) == COMMIT_T
    assert problems._debug_last_seen({k: v for k, v in p.items() if k != 'close_t'}, a, lambda: {}) == 10.0


def test_stage_prompt_re_matches_flow_json():
    flow = json.loads((HM / 'flow.json').read_text(encoding='utf-8'))
    nodes = {n['id']: n for n in flow['nodes']}
    res = [d['prompt_re'] for nid in ('build_ult', 'dbg_build_ult') for d in nodes[nid]['detect']]
    assert len(res) == 3 and set(res) == {problems._STAGE_PROMPT_RE.pattern}


# ----------------------------------------------------------------------------- Sim: live rows and header counts

PIN = 'git add skills/governance/harness-monitor && S=$(git commit-tree "$(git write-tree)" -p HEAD -m "m") && echo "S=$S"'
LIVE_COMMIT = 'git commit -q -m "harness-monitor: m" && git log --oneline -1'
LIVE_SHARED = ('git diff --cached --quiet && echo "nothing staged" ; git write-tree | xargs -I{} echo tree={} ; '
               'git commit -q -m "m"')
DETACH = '10-29-harness-monitor-fixverify-detach'
PSK = '10-29-harness-monitor-problems-skills'
LIVE_NEXT = [
    'NEXT: build-ult loop Build+ULT for t24/t25 fix (files: skills/governance/harness-monitor/scripts/flow_state.py) '
    '— then resume-debug — proof none (ULT-only; stage re-run is the proof)',
    f'NEXT: build-ult .laiath/tasks/{DETACH}/build-ult.md rows FIX1-U1, FIX2-U1, U8 — changed file: '
    'skills/governance/harness-monitor/scripts/flow_state.py (line 66, r[0] -> r[2]); then code gate on the re-pinned fix',
    f'NEXT: build-ult .laiath/tasks/{DETACH}/wp/WP-BUILD-ULT.md rows harness-monitor runtable+rows+tiercounts+server+sim+'
    'vpies+page+fixgaps+docs, whole harness-monitor suite, flow_verify — then CHECK-MODE: review on the pinned fix '
    '(no case ids; testset-exempt)',
    'NEXT: build-ult harness-monitor stage brief rows planreview,replan,debugloop,flow,fixgaps,tierstart,edges,regress,'
    'position,docs,flow_verify — then code gate (CHECK-MODE: review <S>) on the uncommitted fix; no testset proof '
    '(task is validation-testset-exempt)',
    f'NEXT: plan .laiath/tasks/{PSK} — approve the 4 S11 guard-test assert edits above, add them to the guard-edit '
    'list, then build-ult wp/WP-BUILD-ULT.md rows U1',
]
LIVE_GREEN = ['Implementation Complete\nU1 PASS\nNo NOT-MINE and no LINT-TESTSET items.', 'Implementation Complete\nU1 PASS']


def _ctx(sim, out):
    sim.flush()
    args = server.parse_args(['--once', '--out', str(out), *sim.args()])
    return collect.load_ctx(args)


def _debug(sim, k, nxt, task):
    prompt = f'SUBTASK: t{20 + k}\nfix the Build+ULT failure of row {k}' + (f' (.laiath/tasks/{task}/)' if task else '')
    return sim.agent('debug', prompt, [('Bash', dict(command='ls'))], handback=f'Fixed the monitor code.\n{nxt}')


def _stage(sim, hb):
    sim.agent('implement', f'SUBTASK: t9\nWP-BRIEF: .laiath/tasks/{DETACH}/wp/WP-BUILD-ULT.md',
              [('Edit', dict(file_path='f.py'))], handback=hb)


@heavy
def test_live_rows_replay(tmp_path):
    """RT-03: five debug rows in the live order (verbatim NEXT lines, the live stage prompt / pin / commit forms)."""
    sim = hs.Sim(tmp_path / 'w', elapsed=6000)
    tasks = [None, DETACH, DETACH, DETACH, PSK]
    ids, commit_t = [], {}
    for k in (0, 1):
        ids.append(_debug(sim, k + 1, LIVE_NEXT[k], tasks[k]))
        _stage(sim, LIVE_GREEN[k])
        sim.main_bash(PIN)
    commit_t[0] = commit_t[1] = sim.t
    sim.main_bash(LIVE_SHARED)
    for k in (2, 3):
        ids.append(_debug(sim, k + 1, LIVE_NEXT[k], tasks[k]))
        _stage(sim, LIVE_GREEN[1])
        sim.main_bash(PIN)
        commit_t[k] = sim.t
        sim.main_bash(LIVE_COMMIT)
    ids.append(_debug(sim, 5, LIVE_NEXT[4], tasks[4]))
    snap = collect.build_snapshot(_ctx(sim, tmp_path / 'out'))
    rows = {p['id']: p for p in snap['problems'] if p.get('agent_id')}
    for k in range(4):
        r = rows[ids[k]]
        assert r['state'] == 'fixed' and r['closed_by'] == CLOSED, (k, r['state'], r['closed_by'])
        assert r['close_t'] == pytest.approx(commit_t[k], abs=2.0)
    assert rows[ids[4]]['state'] == 'open' and rows[ids[4]]['closed_by'] == ''
    h = snap['header']
    assert h['problems_fixed'] == 4 and h['problems_open'] == 1


def _one_row_sim(root, commit):
    sim = hs.Sim(root, elapsed=3000)
    _debug(sim, 1, NEXT_BU, None)
    _stage(sim, GREEN)
    if commit:
        sim.main_bash(LIVE_COMMIT)
    return sim


@heavy
def test_header_counts_follow_build_ult_close(tmp_path):
    """K2: the same run without and with the MAIN commit: the header's open / fixed counts move by one."""
    before = collect.build_snapshot(_ctx(_one_row_sim(tmp_path / 'a', False), tmp_path / 'oa'))
    after = collect.build_snapshot(_ctx(_one_row_sim(tmp_path / 'b', True), tmp_path / 'ob'))
    hb, ha = before['header'], after['header']
    assert (hb['problems_fixed'], hb['problems_open']) == (0, 1)
    assert (ha['problems_fixed'], ha['problems_open']) == (1, 0)
