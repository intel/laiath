# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""skills_used snapshot wiring (task 10-29-harness-monitor-problems-skills WP2b, plan.md K4): section order, default on
error, and a fixture agent whose Read of a laiath command shows up as a `laiath:<n>` row."""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_harness_monitor_fixgaps as fg  # noqa: E402

collect = fg.collect
mf = fg.mf

heavy = pytest.mark.heavy  # build_snapshot on the fixture workspace reads git state


def _names():
    return [k for k, _ in collect.SECTIONS]


def _read_laiath_check(root):
    """Fixture workspace whose implement agent reads .claude/commands/laiath/check.md (a real file under the repo)."""
    mf.build(root, 'debugging', fg.NOW)
    cmd = root / 'laiath' / '.claude' / 'commands' / 'laiath' / 'check.md'
    cmd.parent.mkdir(parents=True, exist_ok=True)
    cmd.write_text('# check\n', encoding='utf-8')
    p = root / 'home' / '.claude' / 'projects' / mf.PROJ / mf.SID / 'subagents' / 'agent-aimpl1.jsonl'
    t = fg.NOW - 2000
    fg._append(p, [mf._asst(t, 'm_skill_1', [mf._tu('tu_skill_1', 'Read', file_path=str(cmd))]),
                   mf._result(t + 1, 'tu_skill_1', '# check')])


def test_skills_used_registered_after_problems():
    names = _names()
    assert names[names.index('problems') + 1] == 'skills_used'
    assert collect.DEFAULTS['skills_used'](None) == []


@heavy
def test_skills_used_section_wired(tmp_path, monkeypatch):
    _read_laiath_check(tmp_path)
    ctx = fg._ctx(tmp_path)
    snap = collect.build_snapshot(ctx)
    assert isinstance(snap['skills_used'], list)
    rows = {r['skill']: r for r in snap['skills_used']}
    assert 'laiath:check' in rows, snap['warnings']
    row = rows['laiath:check']
    assert row['agents'] == [{'type': 'implement', 'invoked': 0, 'consulted': 1, 'developed': 0}]
    assert (row['calls'], row['invoked'], row['consulted']) == (0, 0, 1)
    # a failing section leaves the default and a warning, never a missing key
    def boom(c):
        raise RuntimeError('boom')
    monkeypatch.setattr(collect, 'SECTIONS', [(k, boom if k == 'skills_used' else fn) for k, fn in collect.SECTIONS])
    snap = collect.build_snapshot(fg._ctx(tmp_path))
    assert snap['skills_used'] == []
    assert any(w.startswith('skills_used:') for w in snap['warnings'])
