# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Code gate by pin: a `CHECK-MODE: review <S>` sent after main pinned the fix (`git commit-tree`) and before the commit
is the fix loop's code gate whoever ran the fix proof (debug itself, or a fix-verify after the commit); the main
post-implement review, sent after the WP `git commit`, stays on Code review (flow.json dbg_code_gate `pinned`)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'scripts'))
import harness_sim as hs  # noqa: E402
from test_harness_monitor_debugloop import PIN, TASKRUN, _review, _smoke_fail, _snap_parts, _stage  # noqa: E402

COMMIT = 'git commit -q -m fix1'


def _debug(sim):
    # the fix proof is no Fix-verify act (debug ran it itself, or it ran after the commit)
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))


def _base(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=8000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.main_bash('git add -A && git commit -q -m wp')  # the WP commit the main review is sent for
    _review(sim, 'abc100')
    _smoke_fail(sim)
    _debug(sim)
    return sim


@pytest.mark.parametrize('name', ['debug_proof', 'post_commit_fix_verify', 'pin_call_failed'])
def test_pinned_review_is_code_gate(tmp_path, name):
    sim = _base(tmp_path)
    if name == 'post_commit_fix_verify':
        _stage(sim)
    if name == 'pin_call_failed':  # the pin ran; a later part of the same call failed (`ls` of a missing file)
        sim.main_bash(f'S=$({PIN}); echo S=$S; ls missing.md', err=True)
    else:
        sim.main_bash(f'git add c.rs && S=$({PIN}) && echo S=$S')
    _review(sim, 'eea920561352e865e3949c5a6809a8ebc1b024eb')
    sim.main_bash(COMMIT)
    if name == 'post_commit_fix_verify':
        sim.runner(f'{TASKRUN} C04', handback='C04 PASS')
    _snap, nodes, _ed = _snap_parts(sim, tmp_path)
    assert nodes['dbg_code_gate']['runs'] == 1, name
    assert nodes['code_review']['runs'] == 1, name  # only the main review of the WP commit


def test_review_after_pin_commit_is_code_review(tmp_path):
    """A pin that main already committed opens no code gate: the next review (a new WP commit) is the Code review."""
    sim = _base(tmp_path)
    sim.main_bash(f'S=$({PIN})')
    sim.main_bash(COMMIT)
    sim.agent('implement', f'WP-BRIEF: .laiath/tasks/{hs.TASK}/wp/WP2.md', [('Edit', dict(file_path='b.rs'))],
              handback='WP2 done')
    sim.main_bash('git add -A && git commit -q -m wp2')
    _review(sim, 'abc300')
    _snap, nodes, _ed = _snap_parts(sim, tmp_path)
    assert nodes['dbg_code_gate']['runs'] == 0
    assert nodes['code_review']['runs'] == 2


def test_pin_then_commit_in_one_call_is_no_pin(tmp_path):
    """Order inside one call decides: `commit-tree` then `git commit` in the same call leaves nothing pinned."""
    sim = _base(tmp_path)
    sim.main_bash(f'S=$({PIN}) && git commit -q -m fix1')
    _review(sim, 'abc400')
    _snap, nodes, _ed = _snap_parts(sim, tmp_path)
    assert nodes['dbg_code_gate']['runs'] == 0


# ---- folded LOWs from review e135d872a (check-findings.md): subtasks binding by task_agents, hyphenated `no-` ids


def test_subtask_row_skips_resumed_other_task_agent(tmp_path):
    """collect.py subtask_rows binds through task_agents: an other-task agent resumed with `SUBTASK: t4` and no task
    cite inherits its other-task cite, so it does not bind this ledger's t4."""
    import collect
    import test_harness_monitor_taskagents as tta
    sim, ids, _cut = tta._two_task_sim(tmp_path)
    sim.subtask(4, owner='runner', status='pending', started=False)
    ctx = tta._local_ctx(sim)
    assert ids['resumed'] not in collect.task_agents(ctx)
    row = {r['id']: r for r in collect.subtask_rows(ctx)['rows']}['t4']
    assert row['started_at'] is None and not row['running'], row


def test_runner_flag_not_negated_by_hyphenated_no():
    import runner_work
    rx = runner_work._FLAGS['--stale']
    assert runner_work._flag_in(rx, 'rerun after infra:no-gpu-exec with --stale')
    assert runner_work._flag_in(rx, 'case no-mtp-1 then --stale')
    assert not runner_work._flag_in(rx, 'no --stale here')
    assert not runner_work._flag_in(rx, "don't run --stale")


# ---- folded LOW from review 6035c971d: env-prefixed pin form (check.md `GIT_INDEX_FILE=$I git commit-tree ...`)


def _pinned_rx():
    import json
    import re
    flow = json.loads((Path(__file__).resolve().parent.parent / 'scripts' / 'flow.json').read_text(encoding='utf-8'))
    node = next(r for r in _walk(flow) if isinstance(r, dict) and r.get('pinned'))
    return re.compile(node['pinned']['bash_re']), re.compile(node['pinned']['reset_re'])


def _walk(o):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from _walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from _walk(v)


def test_env_prefixed_pin_form_detected():
    pin, reset = _pinned_rx()
    assert pin.search('S=$(GIT_INDEX_FILE=$I git commit-tree "$(GIT_INDEX_FILE=$I git write-tree)" -p HEAD -m m)')
    assert pin.search('A=1 B=x git commit-tree T -p HEAD -m m')
    assert reset.search('GIT_INDEX_FILE=$I git commit -m m')
    # unchanged rows: plain pin form, plain commit, commit-tree is not a reset
    assert pin.search(f'S=$({PIN})')
    assert reset.search('git commit -q -m fix1')
    assert not reset.search('S=$(GIT_INDEX_FILE=$I git commit-tree T -p HEAD -m m)')
    assert not pin.search('echo git commit-tree')
