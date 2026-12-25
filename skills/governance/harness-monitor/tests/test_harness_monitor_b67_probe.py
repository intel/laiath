# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""external run #67 flow mapping: a single-case HEAD runner whose prompt only carries the stale-probe-key fallback
sentence ("If exit 6 stale-probe-key: run `validation_status.py probe <task>` once and re-issue") is not Plan review.

Prompts are trimmed from the real #67 runner transcripts (.laiath/tmp/b67/now/main.jsonl): t121 V07, t73 multi-step,
t124 V12a/V12 loop, t49 06:13 V10 (the fallback sentence kept verbatim, only the task path replaced). The designed
runners (t22 base-tests, t30 probe + --at-base) must still land on plan_review / fix_plan_review.
Plain loops over named rows, no parametrize: pytest -v must print the bare test name before PASSED.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_harness_monitor_j60_shc as j60  # noqa: E402

VS = 'python .laiath/scripts/validation_status.py'
T = j60.TASK
CRE = (r'(?m)base-tests\.log|--at-base|^(?:(?!stale[- ]probe|no-probe-record)[^\n])*'
       r'validation_status\.py\s+probe')
FIX_FIRST = {'fix_plan_review': 1.0}
T73_FALLBACK = (f'... No --force. On exit 6 stale-probe-key: run `{VS} probe {T}` once and re-run; '
                'any other exit-6 refusal: report verbatim and stop.')


def _run(case):
    return f'{VS} run {T} {case}'


def _both(prompt, cmd):
    return (j60._hits('plan_review', 'runner', prompt, cmd, first={'plan': 1.0}),
            j60._hits('fix_plan_review', 'runner', prompt, cmd, first=FIX_FIRST))


def test_b67_fallback_runner_is_not_plan_review():
    rows = {
        't121': (f'From /work/laiath run as ONE background Bash ...:\n'
                 f'`{_run("V07")} --timeout 6900 > .laiath/tmp/v07head.out 2>&1; echo EXIT=$? >> .laiath/tmp/v07head.out`\n'
                 f'If exit 6 stale-probe-key: run `validation_status.py probe {T}` once and re-issue once. No --force.',
                 _run('V07')),
        't73': (f'1. {VS} impact {T} --target V01,V08,V09\n2. {_run("V09")}\n{T73_FALLBACK}', _run('V09')),
        't124': (f'for c in V12a V12; do {VS} run {T} $c --timeout 6900 ...; done\n'
                 f'If a case exits 6 stale-probe-key: run `validation_status.py probe {T}` once and re-issue '
                 'that case once.', _run('V12a')),
        't49-0613': (f'Run from /work/laiath: `{_run("V10")}` (...). If `stale-probe-key` is refused, run '
                     f'`validation_status.py probe {T}` once and relaunch.', _run('V10')),
        'space': (f'Run `{_run("V07")}`.\nIf exit 6 is a stale probe key, run `{VS} probe {T}` once (foreground) '
                  'and re-run.', _run('V07')),
        'no-probe-record': (f'Run `{_run("V07")}`.\nIf exit 6 no-probe-record: run `{VS} probe {T}` once and '
                            're-issue.', _run('V07')),
        'tool-message': (f'Run `{_run("V07")}`.\nIf refused like `validation_status: probe: stale-probe-key '
                         f'— refusing new GPU case V07; run `validation_status.py probe {T}` first (--force '
                         'overrides, recorded)`, do that once.', _run('V07')),
    }
    for rid, (prompt, cmd) in rows.items():
        p, f = _both(prompt, cmd)
        assert p == [], f'{rid}: plan_review runner hit {p}'
        assert f == [], f'{rid}: fix_plan_review runner hit {f}'


def test_b67_designed_runners_still_plan_review():
    rows = {
        'base-tests': ('Run once at the current HEAD ... write raw output + exit codes to '
                       '.laiath/tasks/x/runs/base-tests.log', 'pytest -q'),
        'probe-only': (f'Run `{VS} probe {T}` and report the exit code.', f'{VS} probe {T}'),
        'probe+at-base': (f'Run, in order: `{VS} probe {T}`, then `{VS} run {T} V14 --at-base`, then V15 --at-base.',
                          f'{VS} probe {T}'),
        'at-base-with-fallback': (f'Run `{VS} run {T} V14 --at-base`. On exit 6 stale-probe-key: run '
                                  f'`{VS} probe {T}` once and re-run.', f'{VS} run {T} V14 --at-base'),
        'probe-then-fallback-on-later-line': (f'1. `{VS} probe {T}`\n2. `{_run("V06")}`\n{T73_FALLBACK}',
                                              f'{VS} probe {T}'),
        'probe-with-own-retry': (f'Run `{VS} probe {T}` and report; if it fails with stale-probe-key retry once',
                                 f'{VS} probe {T}'),
        'probe-line-names-stale': (f'Run `{VS} probe {T}` to refresh the stale probe key.', f'{VS} probe {T}'),
    }
    for rid, (prompt, cmd) in rows.items():
        p, f = _both(prompt, cmd)
        assert p, f'{rid}: plan_review runner did not hit'
        assert f, f'{rid}: fix_plan_review runner did not hit'


def test_b67_known_limits_still_plan_review():
    """Today's behaviour of two shapes the line-scoped regex cannot tell from a designed probe line (plan.md)."""
    rows = {
        'probe-before-stale': (f'Run `{_run("V07")}`.\nRun `{VS} probe {T}` once on a stale-probe-key refusal, '
                               'then re-run.', _run('V07')),
        'hard-wrapped': (f'Run `{_run("V07")}`.\nIf exit 6 stale-probe-key:\n  `{VS} probe {T}`\n'
                         'then re-issue once', _run('V07')),
    }
    for rid, (prompt, cmd) in rows.items():
        p, f = _both(prompt, cmd)
        assert p, f'{rid}: plan_review runner did not hit'
        assert f, f'{rid}: fix_plan_review runner did not hit'


def test_b67_fallback_runner_after_debug_is_fix_verify():
    prompt = (f'From /work/laiath run: `{_run("V07")} --timeout 6900`\n'
              f'If exit 6 stale-probe-key: run `validation_status.py probe {T}` once and re-issue once. No --force.')
    first = {'dbg_debug': 1.0}
    assert j60._hits('dbg_fix_verify', 'runner', prompt, _run('V07'), first=first)
    assert j60._hits('plan_review', 'runner', prompt, _run('V07'), first=first) == []


def _runner_det(nid):
    d = [x for x in j60._dets(nid) if x.get('agent') == 'runner' and 'validation_status' in x.get('prompt_re', '')]
    assert len(d) == 1, nid
    return d[0]


def test_b67_runner_detectors_identical():
    a, b = _runner_det('plan_review'), _runner_det('fix_plan_review')
    assert a['prompt_re'] == b['prompt_re']
    assert a.get('exclude_re') == b.get('exclude_re')
    assert a['prompt_re'] == CRE


def test_b67_skill_pitfall_names_rule():
    text = (HERE.parents[1] / 'harness-monitor-flow' / 'SKILL.md').read_text(encoding='utf-8')
    assert 'stale probe key' in text and 'external run #67' in text
