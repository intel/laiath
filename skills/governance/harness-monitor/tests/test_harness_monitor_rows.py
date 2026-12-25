# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""L03/L04: harness-monitor collector rows (subtasks cost/order, validation counts/types/running case)."""
import importlib.util
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NOW = 1_800_000_000.0
HM = ROOT / 'scripts'

sys.path.insert(0, str(HM))
import collect  # noqa: E402

spec = importlib.util.spec_from_file_location('make_fixture', HERE / 'fixtures' / 'make_fixture.py')
mf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mf)


def _args(root):
    return Namespace(home=root / 'home', laiath=root / 'laiath', artifacts=root / 'artifacts', dump=None, work=None,
                     path_map=f'/work/laiath={root / "laiath"},/work/home={root / "home"}', now=NOW, issue=123,
                     build=9, run_url='http://j/9', env='e', model='m', timeout_h='2', cost_limit='50')


def _ctx(tmp_path, scenario='debugging'):
    mf.build(tmp_path, scenario, NOW)
    return collect.load_ctx(_args(tmp_path))


def _rows(snap_rows):
    return {r['id']: r for r in snap_rows}


def test_subtask_cost_join_variants(tmp_path):
    ctx = _ctx(tmp_path)
    assert [collect._norm_agent_key(k) for k in ('a1', 'agent-a1', 'agent-a1.jsonl')] == ['a1'] * 3
    rows = _rows(collect.subtask_rows(ctx)['rows'])
    cost = {a: v for a, v in __import__('hra_lib')._agent_cost(ctx.run).items()}
    assert cost['aimpl1'] > 0
    # t3: plain key + SUBTASK prompt (deduped, counted once)
    assert rows['t3']['cost_usd'] == round(cost['aimpl1'], 4)
    # t1: aimpl1 carries `SUBTASK: t3`, so its WP-BRIEF (WP1.md) no longer binds it to t1 (FIX27a)
    assert rows['t1']['cost_usd'] is None
    # t4: `agent-<id>` key; t2: WP-BRIEF join of aimpl2
    assert rows['t4']['cost_usd'] == round(cost['aimpl2'], 4)
    assert rows['t2']['cost_usd'] == round(cost['aimpl2'], 4)
    # t5: `agent-<id>.jsonl` key
    assert rows['t5']['cost_usd'] == round(cost['aimpl3'], 4)
    # nothing matched -> null
    assert rows['t13']['cost_usd'] is None


def test_subtask_order_and_mid_run(tmp_path):
    ctx = _ctx(tmp_path)
    sec = collect.subtask_rows(ctx)
    assert sec['present'] is True and len(sec['rows']) == 13
    rows = sec['rows']
    assert [r['seq'] for r in rows] == list(range(13, 0, -1))  # newest first, seq stays chronological
    ids = [r['id'] for r in rows]
    assert ids[-2:] == ['t13', 't12']  # never started, created earliest: sorted by (started or created) alone
    assert ids.index('t9') < ids.index('t3')  # started later than the earlier ones
    assert [r['id'] for r in rows if r['added_mid_run']] == ['t9']
    assert all(r['depth'] == 0 for r in rows)
    # parent depth + split_from
    ledger = tmp_path / 'home/.claude/harness_resolve/subtasks_123.json'
    d = json.loads(ledger.read_text(encoding='utf-8'))
    d['items']['t2']['parent'] = 't1'
    d['items']['t3']['parent'] = 't2'
    d['items']['t4']['split_from'] = 't1'
    ledger.write_text(json.dumps(d), encoding='utf-8')
    r2 = _rows(collect.subtask_rows(collect.load_ctx(_args(tmp_path)))['rows'])
    assert (r2['t2']['depth'], r2['t3']['depth']) == (1, 2) and r2['t3']['parent'] == 't2'
    assert r2['t4']['added_mid_run'] is True


def test_fix_and_run_counts(tmp_path):
    ctx = _ctx(tmp_path)
    val = collect.validation_rows(ctx)
    rows = _rows(val['committed']['rows'])
    assert (rows['C02']['fix_count'], rows['C02']['run_count']) == (2, 5)  # at_base record excluded
    assert (rows['C01']['fix_count'], rows['C01']['run_count']) == (0, 1)
    assert rows['C03']['run_count'] == 0
    assert rows['C02']['status'] == 'fail' and rows['C04']['status'] == 'inconclusive'
    assert rows['C03']['new'] is True and rows['C01']['new'] is False
    assert rows['C01']['tier'] == 'tier0' and rows['C05']['tier'] == 'tier1'  # legacy fixture input, normalised
    # pending: latest record per case over verify.json
    pend = _rows(val['pending']['rows'])
    assert pend['C03']['status'] == 'pass' and pend['C04']['status'] == 'fail'
    assert val['pending']['present'] is True


def test_validation_type_buckets(tmp_path):
    ctx = _ctx(tmp_path)
    cases = {'ci/t1-unit/x': 'ult', 'suite/linux-perf/y': 'bench', 'ci/gpu-smoke': 'e2e', 'new/me/2a': 'e2e',
             'bfcl/simple/z': 'e2e', 'harness/unit': 'harness', 'catalog/none': '?', 'zzz/unknown': '?'}
    entries = []
    for i, (pid, _t) in enumerate(cases.items()):
        entries.append(dict(id=f'X{i}', state='fresh', last_outcome='PASS', pid=pid))
    entries.append(dict(id='S1', state='stale', last_outcome='PASS'))
    entries.append(dict(id='N1', state='not_run', last_outcome=None))
    st = ctx.task_dir / 'validation-status.json'
    st.write_text(json.dumps(dict(taxonomy={'b': {'s': entries}}, summary=dict(total_cases=len(entries)))),
                  encoding='utf-8')
    rows = _rows(collect.validation_rows(collect.load_ctx(_args(tmp_path)))['committed']['rows'])
    assert [rows[f'X{i}']['type'] for i in range(len(cases))] == list(cases.values())
    assert rows['S1']['status'] == 'stale' and rows['N1']['status'] == 'not run'
    assert rows['X0']['status'] == 'pass'


def test_validation_type_real_schema_harness(tmp_path):
    # shape copied from .laiath/tasks/10-15-harness-structured-verdict/validation-status.json:
    # taxonomy -> bucket "harness" -> pid "harness/unit" -> entries carrying pid (testset provenance.pid)
    ctx = _ctx(tmp_path)
    entries = [dict(id=f'V0{i}', title=f'v{i}', tier='smoke', smoke=True, pid='harness/unit', state='fresh',
                    last_outcome='PASS', new=True) for i in (1, 2)]
    st = ctx.task_dir / 'validation-status.json'
    st.write_text(json.dumps(dict(schema='validation-status/v1', taxonomy={'harness': {'harness/unit': entries}},
                                  unclassified_case_ids=[], summary=dict(total_cases=2))), encoding='utf-8')
    rows = _rows(collect.validation_rows(collect.load_ctx(_args(tmp_path)))['committed']['rows'])
    assert rows['V01']['type'] == 'harness' and rows['V02']['type'] == 'harness'


def _append(path, recs):
    with open(path, 'a', encoding='utf-8') as f:
        for r in recs:
            f.write(json.dumps(r) + '\n')
    os.utime(path, (NOW, NOW))  # keep the fixture clock (live layout filters transcripts by mtime >= resolve_start)


def test_running_case_fallback(tmp_path):
    # marker present
    ctx = _ctx(tmp_path)
    val = collect.validation_rows(ctx)
    assert val['running_case'] == 'C04'
    # C04 has a pending record (fixture), so its run records uncommitted: `running` in that table only
    assert _rows(val['pending']['rows'])['C04']['running'] is True
    assert not any(r['running'] for r in val['committed']['rows'])
    # marker absent, no unanswered Bash -> null
    (ctx.task_dir / '.validation-running.json').unlink()
    assert collect.validation_rows(collect.load_ctx(_args(tmp_path)))['running_case'] is None
    # unanswered MAIN Bash call
    cmd = 'python .laiath/scripts/validation_status.py run .laiath/tasks/09-99-demo C05'
    _append(ctx.layout['main_jsonl'], [mf._asst(NOW - 30, 'mm_run', [mf._tu('tu_run5', 'Bash', command=cmd)])])
    assert collect.validation_rows(collect.load_ctx(_args(tmp_path)))['running_case'] == 'C05'
    # answered -> null again
    _append(ctx.layout['main_jsonl'], [mf._result(NOW - 20, 'tu_run5', 'ok')])
    assert collect.validation_rows(collect.load_ctx(_args(tmp_path)))['running_case'] is None
    # unanswered runner Bash call
    run_path = collect.agent_path(ctx, 'arun1')
    _append(run_path, [mf._asst(NOW - 10, 'm_run_x',
                                [mf._tu('tu_run6', 'Bash', command=cmd.replace('C05', 'C06') + ' --force')])])
    assert collect.validation_rows(collect.load_ctx(_args(tmp_path)))['running_case'] == 'C06'
    # no task dir -> null, never raises
    assert collect.validation_rows(collect.load_ctx(Namespace(**{**vars(_args(tmp_path)), 'laiath': None})))[
        'running_case'] is None


def _tier_row(entry, ts_tier=None):
    ts = {'X': {'tier': ts_tier}} if ts_tier else {}
    return collect._row('X', dict(entry, state='fresh', last_outcome='PASS'), ts, {}, {}, None)['tier']


def test_row_tier_normalised():
    for t in ('tier0', 'tier1', 'tier2'):  # new values pass through, even on a heavy-looking entry
        assert _tier_row(dict(tier=t, est_min=99, pid='suite/perf/x')) == t
        assert _tier_row({}, ts_tier=t) == t
    assert _tier_row(dict(tier='smoke', smoke=True)) == 'tier0'  # legacy smoke
    assert _tier_row(dict(smoke=True)) == 'tier0'
    assert _tier_row(dict(tier='full', est_min=3)) == 'tier1'  # legacy full, not heavy
    assert _tier_row(dict(tier='full', smoke=False)) == 'tier1'
    # legacy full + heavy rule (validation_status.py `_heavy_case`): perf pid, cost heavy, est_min >= 20
    assert _tier_row(dict(tier='full', est_min=20)) == 'tier2'
    assert _tier_row(dict(tier='full', est_min=19)) == 'tier1'
    assert _tier_row(dict(tier='full', est_min=15)) == 'tier1'
    assert _tier_row(dict(tier='full', est_min=14)) == 'tier1'
    # the collect.py copy equals the one source in validation_status.py
    import re
    vs_src = (Path(__file__).resolve().parents[4] / '.laiath' / 'scripts' / 'validation_status.py').read_text(encoding='utf-8')
    assert collect.HEAVY_EST_MIN == int(re.search(r'^HEAVY_EST_MIN = (\d+)', vs_src, re.M).group(1))
    assert _tier_row(dict(tier='full', pid='suite/perf/x')) == 'tier2'
    assert _tier_row(dict(tier='full', pid='new/suite/perf')) == 'tier2'
    assert _tier_row(dict(tier='full', cost='heavy')) == 'tier2'
    assert _tier_row(dict(tier='full', pid='suite/linux-perf')) == 'tier1'
    assert _tier_row({}, ts_tier='full') == 'tier1'  # testset legacy tier, no entry tier
    assert _tier_row(dict(est_min=30), ts_tier='full') == 'tier2'


def test_row_tier_testset_only_heavy():
    # a pending row with no committed / verify entry: the heavy rule reads est_min / cost / pid from the testset row
    def tier(**ts):
        return collect._row('X', dict(state='fresh', last_outcome='PASS'), {'X': dict(tier='full', **ts)},
                            {}, {}, None)['tier']
    assert tier(est_min=20) == 'tier2'
    assert tier(cost='heavy') == 'tier2'
    assert tier(pid='suite/perf/x') == 'tier2'
    assert tier(est_min=3) == 'tier1'


def test_committed_tiers_legacy_and_new(tmp_path):
    entries = [dict(id='A', tier='smoke', smoke=True, state='fresh', last_outcome='PASS'),
               dict(id='B', tier='full', est_min=3, state='fresh', last_outcome='PASS'),
               dict(id='C', tier='full', est_min=20, state='fresh', last_outcome='FAIL')]
    (tmp_path / 'validation-status.json').write_text(json.dumps(dict(taxonomy={'b': {'s': entries}})), encoding='utf-8')
    for old, new in ((['smoke'], ['tier0']), (['full'], ['tier1', 'tier2']), (['smoke', 'full'], ['tier0', 'tier1', 'tier2'])):
        assert collect.committed_backed(tmp_path, old) == collect.committed_backed(tmp_path, new)
        assert collect.committed_failed(tmp_path, old) == collect.committed_failed(tmp_path, new)
    assert collect.committed_backed(tmp_path, ['tier0']) is True
    assert collect.committed_failed(tmp_path, ['tier0']) is False
    assert collect.committed_backed(tmp_path, ['full']) is False and collect.committed_failed(tmp_path, ['full']) is True
    assert collect.committed_backed(tmp_path, ['tier1']) is True and collect.committed_failed(tmp_path, ['tier1']) is False
    assert collect.committed_failed(tmp_path, ['tier2']) is True
