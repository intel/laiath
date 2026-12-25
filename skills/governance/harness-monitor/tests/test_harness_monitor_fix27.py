# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""FIX27a: subtask binding exact on SUBTASK; `_case_ids` prompt fallback after `## Your Task`."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import problems  # noqa: E402
import test_harness_monitor_fix24 as f24  # noqa: E402


def test_subtask_line_binds_exact_not_by_brief(tmp_path, monkeypatch):
    ctx = f24._ctx(tmp_path)
    ledger = tmp_path / 'home/.claude/harness_resolve/subtasks_123.json'
    d = json.loads(ledger.read_text(encoding='utf-8'))
    for it in d['items'].values():
        it['status'] = 'pending'
        it['agent_calls'] = {}
    ledger.write_text(json.dumps(d), encoding='utf-8')
    ctx = collect.load_ctx(f24._args(tmp_path))
    monkeypatch.setattr(collect, 'agent_running', lambda *a, **k: False)
    prompts = {'aimpl1': 'SUBTASK: t1\nWP-BRIEF: x/wp/WP1.md\n',
               'ares1': 'SUBTASK: t16\nWP-BRIEF: x/wp/WP1.md\n',
               'ares2': 'WP-BRIEF: x/wp/WP1.md\n'}
    monkeypatch.setattr(collect, 'first_prompt', lambda p: prompts.get(Path(str(p)).stem.replace('agent-', ''), '') if p else '')
    monkeypatch.setattr(collect, 'agent_path', lambda c, aid: aid)
    row = {r['id']: r for r in collect.subtask_rows(ctx)['rows']}['t1']
    ag = ctx.run.agents
    # owner 'implement' filters the research agent ares2 out (C-OWNER, RT-27)
    assert row['agent_type'] == 'implement'
    assert row['started_at'] == ag['aimpl1'].t0
    assert row['started_at'] != ag['ares1'].t0 and ag['ares1'].t0 < row['started_at']
    # owner 'main' = no filter: the original SUBTASK-exact / brief-bound intent
    d['items']['t1']['owner'] = 'main'
    ledger.write_text(json.dumps(d), encoding='utf-8')
    ctx = collect.load_ctx(f24._args(tmp_path))
    ag = ctx.run.agents
    row = {r['id']: r for r in collect.subtask_rows(ctx)['rows']}['t1']
    assert row['agent_type'] == 'implement,research'  # aimpl1 (SUBTASK t1) + ares2 (no SUBTASK, brief match)
    assert row['started_at'] == min(ag['aimpl1'].t0, ag['ares2'].t0)
    assert row['started_at'] != ag['ares1'].t0 and ag['ares1'].t0 < row['started_at']
    prompts.pop('ares2')
    ctx = collect.load_ctx(f24._args(tmp_path))
    ag = ctx.run.agents
    row = {r['id']: r for r in collect.subtask_rows(ctx)['rows']}['t1']
    assert row['agent_type'] == 'implement'
    assert (row['started_at'], row['ended_at']) == (ag['aimpl1'].t0, ag['aimpl1'].t1)


def test_case_ids_prompt_fallback_after_your_task():
    prompt = ('# Injected Task Context (debug)\nsee V99 and V98 here\n\n## Your Task\n'
              'SUBTASK: t5\nDebug V03 and C04 failure\nmore V77\n')
    assert problems._case_ids('', prompt) == ['V03', 'C04']
    assert problems._case_ids('', 'Debug V12 first\nV13') == ['V12']
    # ids the line reports as passing are context, not the target (#59 cargo-fetch probe debug)
    p59 = ('# Injected Task Context (debug)\n\n## Your Task\n\nSUBTASK: t24\nValidation probe FAIL. `cargo fetch` fails; '
           '`cargo test` ran fine at base and at HEAD (V01/V02/V03 PASS).\n')
    assert problems._case_ids('', p59) == []
    assert problems._case_ids('', '## Your Task\nV08 FAIL; V05 and V06 PASSED earlier\n') == ['V08']
    # an id the line reports as not passing is the target (#74: the running V12 debug took V13's graph)
    p74 = ('## Your Task\nTask .laiath/tasks/10-28-issue-1662 (validation-testset.yaml V12). Uncommitted FIX3; '
           'V10 V11 V13 V03 PASS (pending). V12 INCONCLUSIVE exit=75\n')
    assert problems._case_ids('', p74) == ['V12']
    for ln, want in (('V12 FAIL exit=1. V10 V11 V13a V03 PASS', ['V12']),
                     ('V12 FAIL-FINAL; V10 V11 PASS', ['V12']),
                     ('V06 REFUSED(6) stale-probe-key; V25 PASS', ['V06']),
                     # no not-pass word: unchanged fallback, a target before a passing id stays
                     ('Re-run V12 V03 PASS (V12 still pending)', ['V12']),
                     ('FIX-VERIFY: V12 V13 PASS needed', ['V12'])):
        assert problems._case_ids('', f'## Your Task\n{ln}\n') == want, ln
