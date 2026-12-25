# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""artifacts.py: pure collector logic (catalogue owner, provenance order, rollup counts, no-git section, extra_links hook)."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
sys.path.insert(0, str(HM))
import artifacts  # noqa: E402

LABELS = {'plan': 'Plan (design)', 'fix_plan': 'Re-plan', 'implement': 'Implement', 'build_ult': 'Build+ULT',
          'code_review': 'Code review', 'smoke': 'Tier 0', 'dbg_promote_commit': 'Promote + commit',
          'scope': 'Scope'}


def _w(node, aid, act_t, trigger=None, kind='agent', agent_type='plan'):
    return artifacts._writer(kind, node, aid, agent_type, 't1', 1, None, act_t, trigger)


def _file(path, owner, writers, versioned=True):
    return {'path': path, 'owner': owner, 'versioned': versioned,
            'versions': [{'rev': i + 1, 'writer': w} for i, w in enumerate(writers)]}


def _by(stages):
    return {s['node']: s for s in stages}


def test_catalogue_owner(tmp_path):
    expect = {
        'prd.md': 'scope', 'scope/scope.json': 'scope', 'scope/notes.md': 'scope', 'scope/machine-facts.json': 'scope',
        'gguf-analysis.md': 'gguf', 'plan.md': 'plan', 'design-alignment.md': 'plan', 'wp/WP1a.md': 'plan',
        'validation-testset.yaml': 'plan', 'scenarios/x.py': 'plan', 'scenarios/sub/y.json': 'plan',
        'testset-redteam.md': 'plan_review', 'check-findings.md': 'code_review', 'wp/FIX1.md': 'code_review',
        'debug-graph-1.json': 'dbg_debug', 'debug-graph.json': 'dbg_debug', 'validation-status.json': 'smoke',
        'runs/V01.log': 'smoke'}
    unlisted = ['notes.txt', 'wp/readme.txt', 'sub/plan.md', 'runs/V01.txt', 'scope/sub/deep.md', 'resolve_state.json']
    for rel in list(expect) + unlisted:
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('x')
    cat = artifacts.catalogue(tmp_path)
    assert [r['rel'] for r in cat] == sorted(expect)
    for r in cat:
        assert r['owner'] == expect[r['rel']], r
        assert r['versioned'] is (r['rel'] not in ('validation-status.json', 'runs/V01.log')), r
        assert Path(r['abs']).is_file()
    assert artifacts.catalogue(tmp_path / 'missing') == []
    assert artifacts.catalogue(None) == []


def test_catalogue_skips_pycache(tmp_path):
    for rel in ('scenarios/d.py', 'scenarios/__pycache__/d.cpython-314.pyc', 'scenarios/sub/__pycache__/e.pyc',
                'scenarios/stray.pyc', 'scenarios/data/x.json'):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b'\0x')
    assert [r['rel'] for r in artifacts.catalogue(tmp_path)] == ['scenarios/d.py', 'scenarios/data/x.json']


def test_perf_flow_files(tmp_path):
    """perf flow files are catalogued under the perf lane nodes, listed in the section, counted in the node badge;
    a missing perf file is simply absent."""
    have = {'perf-targets.yaml': 'perf_basis', 'platform-derived.json': 'perf_basis',
            'perf-hotspots-prefill.md': 'perf_profile', 'perf-hotspots-decode-4k.md': 'perf_profile'}
    for rel in list(have) + ['perf-hotspots.txt']:  # no perf-rounds file, and a non-matching name
        (tmp_path / rel).write_text('x')
    cat = artifacts.catalogue(tmp_path)
    assert {r['rel']: r['owner'] for r in cat} == have
    index = {'history': 'on', 'files': {r['rel']: {'versions': [{'rev': 1, 'sha256': 's', 'size': 1, 'binary': False,
                                                                 'captured_at': 10, 'stored': 't/' + r['rel']}]}
                                        for r in cat}}
    out = artifacts.section({'task': tmp_path.name, 'files': cat}, index, [], [], [], {}, {}, {}, {})
    assert sorted(f['path'] for f in out['files']) == sorted(have)
    stages = _by(out['stages'])
    assert sorted(stages['perf_basis']['files']) == ['perf-targets.yaml', 'platform-derived.json']
    assert stages['perf_profile']['label'] == 'Profile' and 'perf_verify' not in stages
    bd = artifacts.badges(out['stages'], out['files'], [])
    assert bd['perf_basis'][0] == 2 and bd['perf_profile'][0] == 2 and 'perf_verify' not in bd
    assert artifacts.catalogue(tmp_path / 'absent') == []


def test_provenance_order():
    task = 'T'
    plan_path = 'G:\\repo\\.laiath\\tasks\\T\\plan.md'
    writes = [(5, plan_path.replace('\\', '/'), 'a1', 'plan', 't5'), (8, plan_path, 'a1', 'plan', 't5'),
              (9, '/x/.laiath/tasks/other/plan.md', 'a2', 'plan', 't6'), (15, plan_path, 'a3', 'research', 't7')]
    acts = [('fix_plan', 'a1', 1, 9, 'L2-RT'), ('research', 'a3', 12, 16, None)]
    vers = [{'rev': 1, 'captured_at': 10}, {'rev': 2, 'captured_at': 20}, {'rev': 3, 'captured_at': 30}]
    out = artifacts.provenance('plan.md', None, task, 'plan', vers, writes, [], acts)
    # (a) writes in the window: kind agent, node of the act (fix_plan), edits = matching calls (other task's write excluded)
    assert (out[0]['kind'], out[0]['node'], out[0]['edits'], out[0]['agent_id'], out[0]['subtask']) == \
        ('agent', 'fix_plan', 2, 'a1', 't5')
    assert (out[0]['act_t'], out[0]['trigger']) == (1, 'L2-RT')
    assert (out[1]['kind'], out[1]['agent_type'], out[1]['node'], out[1]['edits']) == ('agent', 'research', 'research', 1)
    # (c) nothing in the window: unknown + owner
    assert (out[2]['kind'], out[2]['node']) == ('unknown', 'plan')
    # a write whose call time is in no act of its agent falls back to the owner node
    solo = artifacts.provenance('plan.md', None, task, 'plan', vers[:1], writes[:1], [], [])
    assert (solo[0]['kind'], solo[0]['node'], solo[0]['act_t']) == ('agent', 'plan', None)
    # the abs path alone matches too
    byabs = artifacts.provenance('plan.md', 'C:/elsewhere/plan.md', task, 'plan', vers[:1],
                                 [(3, 'C:\\elsewhere\\plan.md', 'a9', 'plan', None)], [], [])
    assert byabs[0]['kind'] == 'agent' and byabs[0]['agent_id'] == 'a9'
    # (b) no write, a validation_status.py Bash call -> tool
    bashes = [(5, 'python .laiath/scripts/validation_status.py run T --tier tier0', 'b1', 'runner'),
              (6, 'ls', 'b1', 'runner')]
    tool = artifacts.provenance('validation-status.json', None, task, 'smoke', [{'rev': 1, 'captured_at': 10}],
                                [], bashes, [('smoke', 'b1', 1, 9, None)])
    assert (tool[0]['kind'], tool[0]['tool'], tool[0]['agent_type'], tool[0]['node']) == \
        ('tool', 'validation_status.py', 'runner', 'smoke')
    # a bash running a writer of another file does not match this file
    other = artifacts.provenance('scope/scope.json', None, task, 'scope', [{'rev': 1, 'captured_at': 10}],
                                 [], bashes, [])
    assert (other[0]['kind'], other[0]['node']) == ('unknown', 'scope')


def test_rollup_counts():
    # plan.md x4 by 4 plan acts, check-findings.md x5, 3 commits
    plan = _file('plan.md', 'plan', [_w('plan', 'p1', 1), _w('plan', 'p2', 2, 'L2-RT'),
                                     _w('plan', 'p3', 3, 'TESTSET-WRONG V01'), _w('plan', 'p4', 4, 'L2-RT')])
    chk = _file('check-findings.md', 'code_review',
                [_w('code_review', 'c%d' % i, i, 'review', agent_type='check') for i in range(1, 6)])
    st = _by(artifacts.rollup([plan, chk], [{'sha': 'a'}, {'sha': 'b'}, {'sha': 'c'}], {}, LABELS, {}, {'plan': 12.5}))
    assert (st['plan']['rework'], st['plan']['rounds'], st['plan']['kind']) == (3, 4, 'files')
    assert {c['label']: c['count'] for c in st['plan']['causes']} == {'L2-RT': 2, 'TESTSET-WRONG V01': 1}
    assert st['plan']['duration_s'] == 12.5 and st['plan']['files'] == ['plan.md']
    assert (st['code_review']['rework'], st['code_review']['rounds']) == (4, 5)
    assert st['code_review']['causes'] == [{'label': 'review', 'count': 4}]
    assert (st['implement']['rework'], st['implement']['rounds']) == (0, 1)
    assert (st['dbg_promote_commit']['rework'], st['dbg_promote_commit']['rounds']) == (2, 2)
    assert 'fix_plan' not in st
    assert artifacts.badges(list(st.values()), [plan, chk], [{'sha': 'a'}, {'sha': 'b'}, {'sha': 'c'}]) == {
        'plan': (1, 3), 'code_review': (1, 4), 'implement': (1, 0), 'dbg_promote_commit': (2, 2)}

    # a version written in a re-plan act is credited to fix_plan (an owner-stage node), not plan
    rp = _file('plan.md', 'plan', [_w('plan', 'p1', 1), _w('fix_plan', 'p2', 2, 'TESTSET-WRONG V01')])
    s0 = _by(artifacts.rollup([rp], [], {}, LABELS, {}, {}))
    assert (s0['plan']['rounds'], s0['plan']['rework']) == (1, 0)
    assert (s0['fix_plan']['rounds'], s0['fix_plan']['rework']) == (1, 1)
    assert s0['fix_plan']['causes'] == [{'label': 'TESTSET-WRONG V01', 'count': 1}]

    # two versions inside ONE plan act -> 1 round, 0 rework
    da = _file('design-alignment.md', 'plan', [_w('plan', 'p1', 1), _w('plan', 'p1', 1)])
    s1 = _by(artifacts.rollup([da], [], {}, LABELS, {}, {}))
    assert (s1['plan']['rounds'], s1['plan']['rework']) == (1, 0)

    # wp/WP1.md r1 by a plan act, r2 by a research act -> +1 rework credited to plan, research none
    wp = _file('wp/WP1.md', 'plan', [_w('plan', 'p1', 1), _w('research', 'r1', 5, agent_type='research')])
    s2 = _by(artifacts.rollup([wp], [], {}, LABELS, {}, {}))
    assert (s2['plan']['rework'], s2['plan']['rounds']) == (1, 2)
    assert 'research' not in s2

    # validation-testset.yaml r2 by an implement act -> +1 plan, implement rework 0
    ts = _file('validation-testset.yaml', 'plan', [_w('plan', 'p1', 1), _w('implement', 'i1', 9, agent_type='implement')])
    s3 = _by(artifacts.rollup([ts], [], {}, LABELS, {}, {}))
    assert s3['plan']['rework'] == 1 and 'implement' not in s3

    # a tool-written version is its own round (two tool versions -> 1 rework, scope)
    tl = _file('scope/scope.json', 'scope', [_w('scope', 'x', 1, kind='tool'), _w('scope', 'x', 1, kind='tool')])
    s4 = _by(artifacts.rollup([tl], [], {}, LABELS, {}, {}))
    assert (s4['scope']['rounds'], s4['scope']['rework']) == (2, 1)

    # build_ult with 3 acts -> kind runs, rework 2, causes from the act triggers
    s5 = _by(artifacts.rollup([], [], {'build_ult': 3, 'smoke': 1}, LABELS,
                              {'build_ult': [None, 'FIX1 brief', 'FIX2 brief']}, {'build_ult': 30.0}))
    assert (s5['build_ult']['kind'], s5['build_ult']['rounds'], s5['build_ult']['rework']) == ('runs', 3, 2)
    assert {c['label'] for c in s5['build_ult']['causes']} == {'FIX1 brief', 'FIX2 brief'}
    assert (s5['smoke']['rounds'], s5['smoke']['rework']) == (1, 0)
    assert s5['build_ult']['duration_s'] == 30.0

    # a non-versioned file adds no rework and is listed under its credit node
    vs = _file('validation-status.json', 'smoke', [_w('full', 'f1', 1, kind='tool'), _w('smoke', 'f2', 2, kind='tool')],
               versioned=False)
    s6 = _by(artifacts.rollup([vs], [], {}, LABELS, {}, {}))
    assert s6['smoke']['rework'] == 0 and s6['smoke']['files'] == ['validation-status.json']


def test_section_without_git(tmp_path):
    (tmp_path / 'plan.md').write_text('x')
    cat = artifacts.catalogue(tmp_path)
    index = {'history': 'on', 'bytes': 3, 'cap_mb': 200,
             'files': {'plan.md': {'versions': [{'rev': 1, 'sha256': 's', 'size': 1, 'binary': False, 'captured_at': 10,
                                                 'stored': 'task/plan.md/r1'}]}},
             'git': {'available': False, 'commits': [{'sha': 'a' * 40}], 'worktree': {'added': 1, 'deleted': 0},
                     'pin': {'sha': 'b' * 7}, 'build': {'added': 1, 'deleted': 1}}}
    src = {'task': tmp_path.name, 'files': cat, 'head': 'a' * 40, 'base_sha': 'c' * 40}
    out = artifacts.section(src, index, [], [], [], {}, LABELS, {}, {})
    assert out['present'] is True and out['git_available'] is False
    assert out['commits'] == [] and out['worktree'] is None and out['pin'] is None
    assert 'build_diff' not in out and 'warnings' not in out
    assert out['final_url'] is None and out['history'] == 'on'
    f = out['files'][0]
    assert (f['path'], f['href_latest'], f['href_ext']) == ('plan.md', 'files/task/plan.md/r1', None)
    assert f['versions'][0]['href'] == 'files/task/plan.md/r1' and f['versions'][0]['writer']['kind'] == 'unknown'
    # no index at all: the files are still listed, with the live-only latest link
    bare = artifacts.section(src, None, [], [], [], {}, LABELS, {}, {})
    assert bare['files'][0]['versions'] == [] and bare['files'][0]['href_latest'] == 'files/current/plan.md'
    # with git: commit, worktree, pin and build_diff rows
    index['git'] = {'available': True, 'base_sha': 'c' * 40,
                    'commits': [{'sha': 'a' * 40, 'subject': 's', 'time': 100, 'added': 2, 'deleted': 1,
                                 'stored': 'commits/' + 'a' * 40 + '.patch'}],
                    'worktree': {'added': 1, 'deleted': 0, 'stored': 'worktree.diff'},
                    'pin': {'sha': 'b' * 7, 'stored': 'pin/bbbbbbb.patch'}, 'build': {'added': 3, 'deleted': 1, 'stored': 'build.diff'}}
    full = artifacts.section(src, index, [], [(99, 'git commit -m x', 'm', 'main')], [], {}, LABELS, {}, {},
                             lambda kind, task, rel: {'file': 'http://x/' + str(rel), 'final': 'http://x/final/',
                                                      'diff': 'http://x/diff'}[kind])
    assert full['commits'][0]['node'] == 'implement' and full['commits'][0]['agent_type'] == 'main'
    assert full['commits'][0]['href_patch'] == 'files/commits/' + 'a' * 40 + '.patch'
    assert full['worktree']['href'] == 'files/worktree.diff' and full['pin'] == {'sha': 'b' * 7, 'href': 'files/pin/bbbbbbb.patch'}
    assert full['build_diff']['href_ext'] == 'http://x/diff'
    assert full['final_url'] == 'http://x/final/'
    assert full['files'][0]['href_ext'] == 'http://x/plan.md'

    patch = (
        'From ' + 'a' * 40 + ' Mon Sep 17 00:00:00 2001\n'
        'Subject: [PATCH] fix: - bullet\n\n'
        '- a commit message line that starts with a dash\n'
        '---\n a.py | 3 ++-\n b.txt | 2 +-\n 2 files changed, 3 insertions(+), 2 deletions(-)\n\n'
        'diff --git a/a.py b/a.py\nindex 1..2 100644\n--- a/a.py\n+++ b/a.py\n@@ -1,2 +1,3 @@\n'
        ' keep\n-old\n+new1\n+new2\n'
        'diff --git a/b.txt b/b.txt\nindex 3..4 100644\n--- a/b.txt\n+++ b/b.txt\n@@ -1 +1 @@\n-gone\n+here\n'
        '-- \n2.43.0.windows.1\n\n')
    assert artifacts.parse_counts(patch) == (3, 2)
    assert artifacts.parse_counts('') == (0, 0) and artifacts.parse_counts(None) == (0, 0)


def test_pin_sha():
    s1, s2 = 'a1b2c3d', 'e4f5a6b'
    prompts = ['CHECK-MODE: review %s' % s1, 'x CHECK-MODE:  review %s then CHECK-MODE: review %s' % (s1, s2)]
    commits = ['9' * 40]
    head = '8' * 40
    assert artifacts.pin_sha(prompts, commits, head) == s2  # the newest match
    assert artifacts.pin_sha(prompts, commits + [s2 + 'f' * 33], head) == s1  # s2 is a prefix of a commit
    assert artifacts.pin_sha(prompts, commits, s2 + 'f' * 33) == s1  # s2 is HEAD
    assert artifacts.pin_sha(prompts, [s1 + '0' * 33, s2 + '0' * 33], head) is None
    assert artifacts.pin_sha([], [], None) is None and artifacts.pin_sha(['no pin here'], [], None) is None


def test_perf_session_files(tmp_path):
    """perf-session evidence files are catalogued to the right owner; bookkeeping stays unlisted."""
    have = {'kernel-debug-handoff.json': 'dbg_debug', 'ra-results.json': 'plan_review', 'probe.json': 'precheck',
            'infra.json': 'precheck', 'model-info.json': 'precheck', 'build-ult.md': 'build_ult',
            'build-ult/U1-r1.log': 'build_ult', 'testset-redteam-v24.md': 'plan_review',
            'validation-runs.jsonl': 'smoke', 'repo-ult-runs.jsonl': 'result_review', 'perf-targets.yaml': 'perf_basis',
            'wp/WP-MON-ART.md': 'plan', 'check-verdicts.jsonl': 'code_review', 'testset-integrity.jsonl': 'plan_review'}
    skip = ['subtasks.json', 'liveness.json', 'task.json', 'harness-gaps.md.bak', 'validation-keys.json',
            'runs/V01-x-liveness.jsonl.bak']
    for rel in list(have) + skip:
        f = tmp_path / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text('x')
    assert {r['rel']: r['owner'] for r in artifacts.catalogue(tmp_path)} == have


def test_perf_round_rows(tmp_path):
    cat = []
    out = artifacts.section({'task': 't', 'files': cat}, None, [], [], [], {}, {}, {}, {}, None,
                            [{'n': 1, 'metric': 'decode_4k', 'state': 'integrated', 'commit': 'abcdef0123456'},
                             {'n': 2, 'metric': 'prefill_4k', 'state': None, 'commit': None}, {'metric': 'x'}])
    rows = {f['path']: f for f in out['files']}
    assert sorted(rows) == ['perf-round-1', 'perf-round-2']
    assert rows['perf-round-1']['round'] == 'decode_4k · integrated · abcdef01' and rows['perf-round-1']['stage'] == 'perf_verify'
    assert rows['perf-round-2']['round'] == 'prefill_4k · no run result'
    pv = _by(out['stages'])['perf_verify']
    assert pv['files'] == ['perf-round-1', 'perf-round-2'] and pv['label'] == 'Verify'
    # no rounds: no perf_verify stage, no extra rows
    none = artifacts.section({'task': 't', 'files': cat}, None, [], [], [], {}, {}, {}, {})
    assert none['files'] == [] and 'perf_verify' not in _by(none['stages'])
