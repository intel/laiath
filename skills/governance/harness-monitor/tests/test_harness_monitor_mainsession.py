# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Live layout: once the resolve finished, the main transcript is resolve_meta's session, not a later claude run
(J63: the report-step claude wrote a newer jsonl in the same home, so the monitor showed 0 agents / idle nodes)."""
import json
import os
import sys
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402

START = 1_800_000_000.0
MAIN = '51c7ffd4-7c6f-413e-b923-591e099e9afd'
REPORT = 'ef479e85-b55c-4ce4-ad32-28a71bd60ef2'
BEFORE = '623d53af-4009-4f53-96b4-ebc3df979ab6'


def _layout(tmp_path, meta):
    proj = tmp_path / 'home' / '.claude' / 'projects' / '-work-laiath'
    proj.mkdir(parents=True)
    art = tmp_path / 'artifacts'
    art.mkdir()
    for sid, t in ((BEFORE, START - 60), (MAIN, START + 100), (REPORT, START + 200)):
        f = proj / f'{sid}.jsonl'
        f.write_text('{}\n', encoding='utf-8')
        os.utime(f, (t, t))
        (proj / sid / 'subagents').mkdir(parents=True)
    (art / 'resolve_state.json').write_text(json.dumps(dict(
        resolve_start=START, before_sessions=[f'/work/home/.claude/projects/-work-laiath/{BEFORE}.jsonl'])),
        encoding='utf-8')
    if meta is not None:
        (art / 'resolve_meta.json').write_text(json.dumps(meta), encoding='utf-8')
    args = Namespace(home=tmp_path / 'home', laiath=None, artifacts=art, projects_dir=None, task_dir=None)
    warnings = []
    lay, _ = collect._live_layout(args, collect.parse_path_map(f'/work/home={tmp_path / "home"}'), warnings)
    lay['warnings'] = warnings
    return lay


def test_finished_resolve_keeps_its_session_over_a_newer_report_session(tmp_path):
    lay = _layout(tmp_path, dict(session_id=MAIN, returncode=0))
    assert lay['main_jsonl'].stem == MAIN
    assert lay['subagent_dir'] == lay['main_jsonl'].with_suffix('') / 'subagents'


def test_running_resolve_without_meta_takes_the_newest_session(tmp_path):
    assert _layout(tmp_path, None)['main_jsonl'].stem == REPORT


def test_meta_without_session_id_falls_back_to_newest(tmp_path):
    assert _layout(tmp_path, dict(returncode=0))['main_jsonl'].stem == REPORT


def test_meta_session_without_transcript_warns_and_falls_back(tmp_path):
    lay = _layout(tmp_path, dict(session_id='no-such-session'))
    assert lay['main_jsonl'].stem == REPORT
    assert any('no-such-session' in w for w in lay['warnings'])
