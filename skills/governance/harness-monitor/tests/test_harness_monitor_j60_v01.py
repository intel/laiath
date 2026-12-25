# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""external run #60 V01 row: a passes: 2 case whose only committed run was made on the base commit before implement.

Fixture records are the real #60 lines for V01/V05/V15 (case_def/evidence stripped) from the task dir copy:
runs_1209 / pending_1209 = what existed when the user looked (~12:09:35Z, V01 stale, running again);
runs_1220 + status_1220 = the later state (V01 2/2 on adf0abb).  V15's records are --at-base baselines.
"""
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
FX = HERE / 'fixtures' / 'j60_v01'
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
from test_harness_monitor_newest import _args, mf, NOW  # noqa: E402

BASE = 'fb5cfa3'  # commit of V15's at_base records = HEAD before implement
TESTSET = """cases:
  - id: V01
    title: laiath-cache full suite (all pre-existing radix/offload tests + the new test files), two runs
    tier: smoke
    new: false
  - id: V05
    title: laiath-api featureless lib
    tier: full
    new: true
  - id: V15
    title: perf-sweep 1K vs base
    tier: full
    new: false
"""


def _status_1209():
    """status_1220 with V01 as the live 12:09 snapshot showed it: stale, last run = the 10:50 base-commit PASS."""
    st = json.loads((FX / 'status_1220.json').read_text(encoding='utf-8'))
    for e in st['taxonomy']['ult/kernel']['ci/t1-unit']:
        if e['id'] == 'V01':
            e.update(state='stale', fresh_pass_count=0, last_commit='fb5cfa3c4691fccf7decf882749cbeedac6b1b9d',
                     last_run_at='2026-10-16T10:50:45.360536+00:00')
    return st


def _task(tmp_path, runs, pending, status):
    mf.build(tmp_path, 'debugging', NOW)
    td = collect.load_ctx(_args(tmp_path)).task_dir
    for p in td.glob('validation-*'):
        p.unlink()
    (td / 'validation-testset.yaml').write_text(TESTSET, encoding='utf-8')
    shutil.copy(FX / runs, td / 'validation-runs.jsonl')
    if pending:
        shutil.copy(FX / pending, td / 'validation-pending.jsonl')
    (td / 'validation-status.json').write_text(json.dumps(status), encoding='utf-8')
    ctx = collect.load_ctx(_args(tmp_path))
    return ctx, collect.validation_rows(ctx)


def _by_id(rows):
    return {r['id']: r for r in rows}


def test_v01_committed_row_says_base_code_and_zero_of_two(tmp_path):
    ctx, v = _task(tmp_path, 'runs_1209.jsonl', 'pending_1209.jsonl', _status_1209())
    r = _by_id(v['committed']['rows'])['V01']
    assert r['status'] == 'stale'
    assert (r['passes'], r['passes_needed']) == (0, 2)  # not "1": a stale passes: 2 case has 0 of 2 on this code
    assert r['last_commit'] == BASE and r['last_on_base'] is True  # the 10:50 run was on the pre-implement code
    assert r['run_count'] == 1 and r['base_runs'] == 0
    v15 = _by_id(v['committed']['rows'])['V15']
    assert v15['run_count'] == 0 and v15['passes'] == 0 and v15['base_runs'] == 3  # at-base baselines: no runs/passes
    assert v15['last_run_at'] is None and v15['status'] == 'not run'
    p = _by_id(v['pending']['rows'])
    assert 'V15' not in p  # at_base records never make an uncommitted HEAD row
    # 11:24 fix-verify runs: parent commit is the base, but the tree carried the uncommitted edits -> not base code
    assert p['V01']['last_commit'] == BASE and p['V01']['last_on_base'] is False and p['V01']['dirty'] is True
    assert p['V01']['status'] == 'pass' and p['V01']['passes'] is None  # no verify.json: count unknown ('?/2')
    assert collect.header(ctx)['cases_pass'] == 1  # V05 2/2 only, the "cases pass 1 / n" card


def test_pending_rows_follow_newer_verify(tmp_path):
    """verify.json (11:40:55) is newer than V01's last pending record (11:24:16) and says stale 0/2: no 'pass 0/2'."""
    ctx, _ = _task(tmp_path, 'runs_1209.jsonl', 'pending_1209.jsonl', _status_1209())
    shutil.copy(FX / 'verify_1140.json', ctx.task_dir / 'validation-status.verify.json')
    p = _by_id(collect.validation_rows(collect.load_ctx(_args(tmp_path)))['pending']['rows'])
    assert (p['V01']['status'], p['V01']['passes'], p['V01']['passes_needed']) == ('stale', 0, 2)
    assert (p['V05']['status'], p['V05']['passes'], p['V05']['passes_needed']) == ('pass', 2, 2)
    assert p['V01']['dirty'] is True and p['V15']['dirty'] is False  # verify.json-only row: no uncommitted record


def test_v01_after_promote_reads_two_of_two_on_task_code(tmp_path):
    ctx, v = _task(tmp_path, 'runs_1220.jsonl', None,
                   json.loads((FX / 'status_1220.json').read_text(encoding='utf-8')))
    r = _by_id(v['committed']['rows'])['V01']
    assert r['status'] == 'pass' and (r['passes'], r['passes_needed']) == (2, 2)
    assert r['last_commit'] == 'adf0abb' and r['last_on_base'] is False
    assert r['run_count'] == 3  # 10:50 base-commit run + the two 12:09 runs


def test_cases_pass_needs_all_passes(tmp_path):
    st = json.loads((FX / 'status_1220.json').read_text(encoding='utf-8'))
    one = copy.deepcopy(st)
    for e in one['taxonomy']['ult/kernel']['ci/t1-unit']:
        if e['id'] == 'V01':
            e['fresh_pass_count'] = 1
    for status, want in ((st, 2), (one, 1)):  # V01 1/2 is not a passing case yet
        mf.build(tmp_path / str(want), 'debugging', NOW)
        ctx = collect.load_ctx(_args(tmp_path / str(want)))
        (ctx.task_dir / 'validation-status.json').write_text(json.dumps(status), encoding='utf-8')
        h = collect.header(collect.load_ctx(_args(tmp_path / str(want))))
        assert h['cases_pass'] == want


NODE = shutil.which('node')


@pytest.mark.skipif(not NODE, reason='node not installed')
def test_page_cells():
    """passes column reads n/needed; last run names the commit and marks base-code runs."""
    html = (HERE.parent / 'scripts' / 'static' / 'index.html').read_text(encoding='utf-8')
    js = html[html.index('function passCell'):html.index('function valRow')]
    prog = ('function fmtTime(t){return "T";}\n' + js + '\nconsole.log(JSON.stringify(['
            'passCell({passes:0,passes_needed:2}),passCell({passes:2,passes_needed:2}),passCell({}),'
            'passCell({passes:null,passes_needed:2,status:"pass"}),'
            'lastRunCell({last_run_at:1,last_commit:"fb5cfa3",last_on_base:true}),'
            'lastRunCell({last_run_at:1,last_commit:"adf0abb",last_on_base:false}),'
            'lastRunCell({last_run_at:1,last_commit:"fb5cfa3",last_on_base:false,dirty:true}),'
            'lastRunCell({last_run_at:null,base_runs:3}),lastRunCell({last_run_at:null,base_runs:0})]));')
    out = subprocess.run([NODE, '-e', prog], capture_output=True, text=True, encoding='utf-8', check=True).stdout
    assert json.loads(out) == ['0/2', '2/2', '-', '?/2', 'T @fb5cfa3 (base code, before edits)', 'T @adf0abb',
                               'T @fb5cfa3+edits', '- (base baseline only)', '-']
