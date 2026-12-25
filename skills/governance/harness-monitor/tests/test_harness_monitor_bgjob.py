# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""A subtask whose agent ended its turn while a `run_in_background` command it launched is still running shows as
running (background job) until the command's completion notification lands in that agent's transcript."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import test_harness_monitor_subtask_owner as so  # noqa: E402

LAUNCH = 'Command running in background with ID: bk1. Output is being written to: x.out'
DONE = '<task-notification>\n<task-id>bk1</task-id>\n<status>completed</status>\n</task-notification>'


def _append(ctx, aid, text, as_result):
    p = Path(collect.agent_path(ctx, aid))
    blk = {'type': 'tool_result', 'tool_use_id': 'tb', 'content': text} if as_result else {'type': 'text', 'text': text}
    rec = {'type': 'user', 'message': {'role': 'user', 'content': [blk]},
           'timestamp': collect.time.strftime('%Y-%m-%dT%H:%M:%S.000Z', collect.time.gmtime(ctx.now - 60))}
    with open(p, 'a', encoding='utf-8') as f:
        f.write(json.dumps(rec) + '\n')


def _done_t1(items):
    so._t1(items, status='completed', evidence='auto: implement aimpl1 returned')


def test_background_job_keeps_row_running(tmp_path, monkeypatch):
    ctx, rows = so._setup(tmp_path, monkeypatch, _done_t1, {'aimpl1': so.BRIEF})
    assert rows()['t1']['status'] == 'completed'  # baseline: agent ended, item autoclosed
    _append(ctx, 'aimpl1', LAUNCH, True)
    r = rows()['t1']
    assert r['running'] is True and r['status'] == 'running (background job)' and r['ended_at'] is None
    _append(ctx, 'aimpl1', DONE, False)
    r = rows()['t1']
    assert r['running'] is False and r['status'] == 'completed'


def test_quoted_launch_text_ignored(tmp_path, monkeypatch):
    ctx, rows = so._setup(tmp_path, monkeypatch, _done_t1, {'aimpl1': so.BRIEF})
    _append(ctx, 'aimpl1', 'agent-x.jsonl:12: "' + LAUNCH + '"', True)  # a grep of an old transcript
    assert rows()['t1']['running'] is False


def test_background_job_age_cap_and_cancelled(tmp_path, monkeypatch):
    ctx, rows = so._setup(tmp_path, monkeypatch, _done_t1, {'aimpl1': so.BRIEF})
    _append(ctx, 'aimpl1', LAUNCH, True)
    monkeypatch.setattr(ctx, 'now', ctx.now + collect.BG_PENDING_MAX_S)
    assert rows()['t1']['running'] is False
    ctx, rows = so._setup(tmp_path, monkeypatch, lambda i: so._t1(i, status='cancelled'), {'aimpl1': so.BRIEF})
    _append(ctx, 'aimpl1', LAUNCH, True)
    assert rows()['t1']['running'] is False
