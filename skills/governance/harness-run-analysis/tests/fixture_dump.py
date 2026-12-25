# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Synthetic harness-run dump with known answers (expected values are constants, not recomputed)."""
import datetime
import io
import json
import tarfile
from pathlib import Path

BASE = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc).timestamp()
SID = '11111111-2222-3333-4444-555555555555'
CONSOLE_NAME = '#99 issue#1 pr.txt'
TASK = '05-05-issue-1'
AIDS = dict(plan='aplan0000000000001', impl='aimpl0000000000002',
            debug='adebug000000000003', runner='arunner00000000004')

# ---- expected answers
TOTAL_USD = 13.0
COST_META = 11.4
UNATTRIBUTED = 1
COST_BY_TYPE = {'main': 5.5, 'plan': 2.0, 'implement': 1.5, 'debug': 3.0, 'runner': 0.25, 'compaction/other': 0.75}
IDLE = dict(events=1, usd=4.0, cc_tokens=30000, at_min=1000 / 60)
PHASES_AUTO = {'design': 3.5, 'level-2': 0.0, 'implement': 1.5, 'validate': 8.0}
PHASES_SPEC = {'a': 5.0, 'b': 8.0}
PHASES_SPEC_STR = 'a:0-5,b:5-20'


def iso(off):
    return datetime.datetime.fromtimestamp(BASE + off, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.000Z')


def _asst(off, mid, content, inp=100, cr=0, cc=0, model='claude-opus'):
    return {'type': 'assistant', 'timestamp': iso(off),
            'message': {'id': mid, 'model': model, 'content': content,
                        'usage': {'input_tokens': inp, 'cache_read_input_tokens': cr,
                                  'cache_creation_input_tokens': cc}}}


def _user(off, text):
    return {'type': 'user', 'timestamp': iso(off), 'message': {'content': [{'type': 'text', 'text': text}]}}


def _result(off, tid, text, err=False):
    return {'type': 'user', 'timestamp': iso(off),
            'message': {'content': [{'type': 'tool_result', 'tool_use_id': tid, 'content': text, 'is_error': err}]}}


def _tu(tid, name, **inp):
    return {'type': 'tool_use', 'id': tid, 'name': name, 'input': inp}


def main_records():
    return [
        _user(0, 'start'),
        _asst(0, 'mm1', [_tu('tu_main_agent', 'Agent', subagent_type='plan')], cc=5000),
        _asst(60, 'mm2', [_tu('tu_main_b', 'Bash', command='ls')], cc=1000),
        {'type': 'user', 'timestamp': iso(70), 'isCompactSummary': True, 'message': {'content': 'summary'}},
        _asst(1000, 'mm3', [], cr=5000, cc=30000),
        _user(1010, 'end'),
    ]


def plan_records():
    return [
        _user(90, 'SUBTASK: t1\nDesign it'),
        _asst(100, 'pm1', [_tu('p1', 'Read', file_path='a.md'), _tu('p2', 'Read', file_path='b.md'),
                           _tu('p3', 'Write', file_path='plan.md')]),
        _user(150, 'done'),
    ]


def impl_records():
    return [
        _user(160, 'SUBTASK: t4\nImplement'),
        _asst(200, 'im1', [_tu('i1', 'Read', file_path='f.rs'), _tu('i2', 'Read', file_path='f.rs'),
                           _tu('i3', 'Edit', file_path='f.rs')]),
        _user(240, 'done'),
    ]


def debug_records():
    return [
        _user(250, 'SUBTASK: t2\nDebug'),
        _asst(300, 'dm1', [_tu('d1', 'Bash', command='grep foo x'), _tu('d2', 'Bash', command='cargo build')],
              inp=1000, cr=2000, cc=500),
        _result(310, 'd2', 'Exit code 101\nerror[E0308]: mismatched types', err=True),
        _asst(320, 'dm2', [_tu('d3', 'Bash', command='git status'), _tu('d4', 'Bash', command='cargo test')]),
        _result(330, 'd4', 'test result: ok. 1 passed'),
        _user(350, 'done'),
    ]


def runner_records():
    return [
        _user(380, 'SUBTASK: t3\nRun'),
        _asst(400, 'rm1', [_tu('r1', 'Bash', command='python validation_status.py run x')]),
        _result(410, 'r1', '[TESTS GATE] cited case missing', err=True),
        _user(450, 'done'),
    ]


def events():
    # (offset, msg_id or None, cost, cc, dur_ms, model)
    rows = [(0, 'mm1', 1.0, 5000, 2000, 'claude-opus'), (60, 'mm2', 0.5, 1000, 2000, 'claude-opus'),
            (1000, 'mm3', 4.0, 30000, 3000, 'claude-opus'), (100, 'pm1', 2.0, 100, 1000, 'claude-opus'),
            (200, 'im1', 1.5, 100, 1000, 'claude-sonnet'), (300, 'dm1', 3.0, 500, 1000, 'claude-opus'),
            (400, 'rm1', 0.25, 100, 1000, 'claude-sonnet'), (500, None, 0.75, 100, 1000, 'claude-sonnet')]
    out = []
    for n, (off, mid, cost, cc, dur, model) in enumerate(rows):
        out.append({'event': 'api_request', 'attributes': {
            'event.timestamp': iso(off), 'prompt.id': f'p{n}', 'cost_usd': cost, 'input_tokens': 100,
            'output_tokens': 10, 'cache_read_tokens': 0, 'cache_creation_tokens': cc, 'model': model,
            'duration_ms': dur, 'session.id': SID, 'query_source': 'x'}})
        if mid:
            out.append({'event': 'api_response_body', 'attributes': {
                'event.timestamp': iso(off), 'prompt.id': f'p{n}', 'message.id': mid}})
    out.append({'event': 'tool_decision', 'attributes': {
        'event.timestamp': iso(65), 'decision': 'reject', 'source': 'hook', 'tool_name': 'Agent',
        'tool_use_id': 'tu_main_agent', 'tool_parameters': '{"subagent_type":"implement"}'}})
    out.append({'event': 'tool_decision', 'attributes': {
        'event.timestamp': iso(66), 'decision': 'accept', 'source': 'config', 'tool_name': 'Bash',
        'tool_use_id': 'tu_main_b'}})
    return out


def _jl(recs):
    return ''.join(json.dumps(r) + '\n' for r in recs)


def _write(p, text):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding='utf-8', newline='')


def _subagent_files(aid, recs, meta):
    return {f'{SID}/subagents/agent-{aid}.jsonl': _jl(recs),
            f'{SID}/subagents/agent-{aid}.meta.json': json.dumps(meta)}


def _tar(path, files):
    with tarfile.open(path, 'w:gz') as tf:
        for name, text in files.items():
            b = text.encode('utf-8')
            ti = tarfile.TarInfo(name)
            ti.size = len(b)
            tf.addfile(ti, io.BytesIO(b))


def build(root, layout='artifacts', tarred=False):
    """Build dump under root/newtest9. layout: 'artifacts' (artifacts/artifacts) or 'archive' (archive/archive/artifacts).
    tarred: subagents + telemetry only inside .tar.gz. Returns dump dir."""
    dump = Path(root) / 'newtest9'
    art = dump / ('artifacts/artifacts' if layout == 'artifacts' else 'archive/archive/artifacts')
    _write(dump / CONSOLE_NAME, 'console line\n' * 20)
    _write(dump / 'small.txt', 'x\n')
    _write(art / 'resolve_session.jsonl', _jl(main_records()))
    _write(art / 'resolve_meta.json', json.dumps(dict(
        issue=1, model='opus', base_sha='0c8dbbd0aaaabbbb', returncode=0, resolve_seconds=1200,
        cost_limit_exceeded=False, cost_limit_usd=50, resolve_cost_usd=COST_META, source='github',
        source_ref='1', session_id=SID, disable_git_history=True)))
    _write(art / 'pr_result.json', json.dumps(dict(
        opened=False, url=None, number=None,
        skip_reason='captured patch did not apply cleanly onto base 48adb083cafe')))
    _write(Path(root) / 'repo' / 'f.txt', 'line1\r\nline2\r\n')
    _write(art / 'resolve.diff', 'diff --git a/f.txt b/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n+line\n')
    items = {
        't1': dict(id='t1', title='design', owner='plan', status='completed'),
        't2': dict(id='t2', title='debug', owner='debug', status='completed', est_calls=None, actual_calls=None),
        't3': dict(id='t3', title='run', owner='runner', status='completed', est_calls=5, actual_calls=1),
        't4': dict(id='t4', title='impl', owner='implement', status='completed', kind='wp', est_calls=20,
                   actual_calls=25),
    }
    _write(art / 'subtasks.json', json.dumps(dict(schema='laiath.subtasks/v1', items=items)))
    td = art / 'validation' / TASK
    cm, g = 'aaaaaaaa11', 'usr'
    recs = [
        dict(case='V01', outcome='PASS', commit=cm, tier='smoke', machine='local', duration_s=10, tree='t',
             timestamp=iso(120)),
        dict(case='V02', outcome='FAIL', commit=cm, tier='full', machine=g, duration_s=100, tree='t',
             timestamp=iso(360)),
        dict(case='V03', outcome='INCONCLUSIVE', commit=cm, tier='full', machine=g, duration_s=50,
             inconclusive_reason='machine unreachable', timestamp=iso(400)),
        dict(case='V04', outcome='PASS', commit='bbbbbbbb22', tier='full', machine='local', duration_s=5,
             tree='t', forced=True, probe_key='k', probe_failed=True, timestamp=iso(420)),
        dict(case='V05', outcome='PASS', commit='cccccccc33', tier='smoke', machine='local', duration_s=20,
             tree='t', at_base=True, timestamp=iso(60)),
    ]
    _write(td / 'validation-runs.jsonl', _jl(recs))
    case = lambda i, st, oc, sm, mr: dict(id=i, state=st, last_outcome=oc, smoke=sm, machine_required=mr)
    _write(td / 'validation-status.json', json.dumps(dict(
        schema='validation-status/v1', head_commit='bbbbbbbb22',
        taxonomy={'g': {'s': [case('V01', 'fresh', 'PASS', True, 'local'), case('V02', 'fresh', 'FAIL', True, g),
                              case('V03', 'stale', 'INCONCLUSIVE', False, g),
                              case('V04', 'fresh', 'PASS', False, g), case('V05', 'fresh', 'PASS', False, 'local')]}},
        summary=dict(total_cases=5, gate_ready=False))))
    _write(td / 'debug-graph.json', json.dumps(dict(experiments=[
        dict(id='e1', command='run x', status='done', raw_data_path='raw/e1.txt')])))
    metas = {'plan': dict(agentType='plan', description='Design host'),
             'impl': dict(agentType='implement', description='Implement WP1a drivers'),
             'debug': dict(agentType='debug', description='GPU debug round 1'),
             'runner': dict(agentType='runner', description='Run smoke')}
    recs_by = dict(plan=plan_records(), impl=impl_records(), debug=debug_records(), runner=runner_records())
    sess = {}
    for k in metas:
        sess.update(_subagent_files(AIDS[k], recs_by[k], metas[k]))
    sess[f'{SID}.jsonl'] = _jl(main_records())
    ev = ''.join(json.dumps(e) + '\n' for e in events())
    if tarred:
        _tar(art / 'resolve_session_full.tar.gz', sess)
        _tar(art / 'telemetry_local.tar.gz', {'telemetry_local/events.ndjson': ev})
    else:
        for name, text in sess.items():
            _write(dump / 'x' / name, text)
        _write(dump / 'x' / 'telemetry_local' / 'events.ndjson', ev)
    return dump
