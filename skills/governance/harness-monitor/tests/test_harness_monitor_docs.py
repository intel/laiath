# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Test tiers (WP10): the smoke guard, and the recorded render-layout failure cause."""
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / 'reference.md'


def _inner(tmp_path, body, select, name):
    d = tmp_path / name
    d.mkdir()
    shutil.copy(HERE / 'conftest.py', d / 'conftest.py')
    (d / ('test_%s.py' % name)).write_text(body, encoding='utf8')
    args = [str(d / ('test_%s.py' % name)), '-q', '-p', 'no:cacheprovider', '--rootdir', str(d)]
    if select:
        args += ['-m', 'not heavy']
    try:
        return pytest.main(args)
    finally:
        sys.modules.pop('conftest', None)


SPAWN = "import subprocess, sys\ndef test_x():\n    subprocess.run([sys.executable, '-c', 'pass'])\n"
SWALLOW = ("import subprocess, sys\n"
           "def code_under_test():\n"
           "    try:\n        subprocess.run([sys.executable, '-c', 'pass'])\n"
           "    except Exception:\n        return None\n"
           "def test_x():\n    code_under_test()\n")


# control: same shape, no spawn (the outer smoke guard is active while this test runs)
CONTROL = SWALLOW.replace("subprocess.run([sys.executable, '-c', 'pass'])", "raise OSError('no spawn')")


def test_guard_rejects_unmarked_subprocess(tmp_path, capsys):
    assert _inner(tmp_path, SPAWN, True, 'spawn') != 0
    assert 'smoke test must be marked heavy' in capsys.readouterr().out


def test_guard_catches_swallowed_spawn(tmp_path):
    assert _inner(tmp_path, SWALLOW, True, 'swallow_smoke') != 0
    assert _inner(tmp_path, CONTROL, False, 'swallow_control') == 0


def _reference():
    mods = sorted((HERE.parent / 'modules').glob('*.md'))
    return '\n\n'.join(p.read_text(encoding='utf8') for p in [REFERENCE, *mods])


def test_reference_records_render_layout_cause():
    text = _reference()
    assert 'test_render_fixture_layout_and_running_rows' in text
    line = next(l for l in text.splitlines() if l.lstrip('- ').startswith('Recorded failure `test_render_fixture_layout'))
    assert 'cause' in line


def test_reference_states_problem_order():
    t = _reference()
    for term in ('last_seen', 'ordinal', 'newest first', 'segment start', 'last segment',
                 'first PASS', 'seen_t', 'scope-over-budget', 'gguf-scope-held', 'gguf-uncited',
                 'gguf-analysis-stale', 'scope-legacy'):
        assert term in t, term


def test_reference_states_skills_used():
    t = _reference()
    for term in ('skills_used', 'Skill tool', 'Read', 'Bash', 'agent type', 'laiath:', 'SKILL.md',
                 '.harness/skills/definitions', 'source:', 'INDEX', '.claude/skills', 'container', 'drive',
                 'errors and denials do not count', '560px', '20000',
                 'invoked', 'consulted', 'developed', 'refs', 'Task scope', 'Grep and Glob calls'):
        assert term in t, term


def test_reference_states_live_panel_and_miss_row():
    t = _reference()
    for term in ('Live debug usage', 'live-fold', 's-live', '/capture/', 'closed on load', 'live_evidence',
                 'live-capture-miss', 'live-capture-miss:<unit key>', '## Live capture route (S-595)',
                 'proc_snapshot.py', '{uses, cards}', 'live-means', 'live-uses',
                 '`Time`', '`Means`', '`By`', '`Case`', '`Outcome`', '`Evidence`',
                 'cap-timeout capture', 'moment dump', 'agent capture', 'agent probe', 'experiment capture', 'Missed',
                 'tr.miss', 'details.stk', '6 entries x 8 frames x 160', 'real tool invocation'):
        assert term in t, term
    assert '现场取证' not in t   # the page and its reference are English


def test_reference_states_ctx_card():
    t = _reference()
    for term in ('ctx_main_pct', 'ctx_sub', 'compactions_main', 'compactions_sub', 'isCompactSummary',
                 '1,000,000', '200,000', '[1m]', 'cache_read', '<synthetic>'):
        assert term in t, term


def test_reference_states_hybrid_llm():
    t = _reference()
    for term in ('hybrid', 'cloud_model', 'cloud_alias', 'local_agent_types', 'by_backend', 'equals the local id'):
        assert term in t, term
    run_cfg = next(ln for ln in t.splitlines() if 'run_config.json` fields' in ln)
    assert 'local_agent_types' in run_cfg and '`hybrid`' in run_cfg


def test_reference_states_hybrid_header():
    t = _reference()
    for term in ('by_backend', 'cloud only', 'cloud in', 'local out', 'hybrid_local_id', 'cost-limit'):
        assert term in t, term
    cards = next(ln for ln in t.splitlines() if 'Header cards' in ln)
    assert 'cloud only' in cards and 'local out' in cards
    turns = next(ln for ln in t.splitlines() if ln.lstrip().startswith('- `turns`'))
    assert 'by_backend' in turns and 'cloud + local' in turns


def test_reference_states_graph_owner_and_scopechg():
    t = _reference()
    for term in ('evidence', 'problem_ids', 'task_line', 'graph-history', 'stale', 'UTC', 'pending', '60%',
                 'strong'):
        assert term in t, term


def test_reference_states_problem_close_rule():
    t = _reference()
    for term in ('NEXT: build-ult', 'Build+ULT green, committed', 'testset', 'NEXT: plan', 'git commit',
                 'Verdict: fixed', '_committed_pass', 'close_t', 'problems_fixed', 'problems_open',
                 'No NOT-MINE and no LINT-TESTSET items.'):
        assert term in t, term
    assert 'could never close' in t


def test_reference_states_new_page_items():
    t = _reference()
    for term in ('`compactions` card', 'Compactions by agent type', 'Skills by stage', 'no stage',
                 'skills_by_stage', 'skst-fold', 'skst-stage-', '§<n>', 'last duration', 'last PASS duration',
                 '(committed)', 'last_dur_s', 'last_pass_committed', 'last_dur_committed',
                 'validation-pending.jsonl', 'closed on load'):
        assert term in t, term
    # the old "committed table only" wording for last PASS duration is gone (updated, not duplicated)
    assert 'on the committed table only' not in t
    assert t.count('page column `last PASS duration`') == 1
