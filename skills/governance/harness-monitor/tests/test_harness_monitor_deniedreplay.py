# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""WP1b (V01, RT-01): the real incident runner transcript (task 10-27 Regression sweep V18,V10: a permission-denied
`--stale --target` launch, a different background relaunch, a PASS in a later poll) replayed through the real hra_lib
fold inside a harness_sim run. With the never-ran rule the dbg_rerun_stale node is not red; under the old rule it is."""
import datetime
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import flow_state  # noqa: E402
import harness_sim as hs  # noqa: E402
import server  # noqa: E402

FIXTURE = HERE / 'fixtures' / 'denied_relaunch'
ISO = re.compile(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+Z')
PIN = 'git commit-tree "$(git write-tree)" -p HEAD -m pin'
STALE = re.compile(r'validation_status\.py run \S+ --stale --target V18,V10')


def _parse(s):
    return datetime.datetime.strptime(s, '%Y-%m-%dT%H:%M:%S.%fZ').replace(tzinfo=datetime.timezone.utc).timestamp()


def _shifted(raw, t0):
    """The transcript text with every ISO timestamp moved so the first one is t0 (order and gaps kept)."""
    first = min(_parse(m) for m in ISO.findall(raw))
    d = t0 - first

    def move(m):
        return datetime.datetime.fromtimestamp(_parse(m.group(0)) + d, datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%f')[:-3] + 'Z'
    return ISO.sub(move, raw)


def _replay(tmp_path):
    """harness_sim run: plan, one WP, a failing smoke, a debug fix, its fix-verify act, the pin and the code gate, then
    the incident runner (loaded from the fixture in place of a placeholder runner agent). Returns (ctx, aid, flow)."""
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.runner(f'{hs.TASKRUN} --tier smoke', handback='smoke FAIL', results='err')
    sim.agent('debug', 'debug C04 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('C04'))
    sim.main_bash(f'{hs.TASKRUN} C04')
    sim.main_bash(PIN)
    sim.agent('check', 'CHECK-MODE: review abc100', [('Read', dict(file_path='a.rs')), hs.mf.record_call('review', 'clear')],
              handback=hs.CHECK_CLEAR)
    t0 = sim.t
    aid = sim.runner(f'{hs.TASKRUN} --stale --target V18,V10', prompt='SUBTASK: t77\nRun the one regression sweep for the open fix',
                     handback='placeholder')
    raw = (FIXTURE / 'agent-runner.jsonl').read_text(encoding='utf-8')
    shifted = _shifted(raw, t0)
    path = sim.sub / f'agent-{aid}.jsonl'
    path.write_text(shifted, encoding='utf-8', newline='')
    (sim.sub / f'agent-{aid}.meta.json').write_text((FIXTURE / 'agent-runner.meta.json').read_text(encoding='utf-8'),
                                                    encoding='utf-8', newline='')
    mtime = sim.now - 60  # finished, as the sim marks a finished agent
    assert max(_parse(m) for m in ISO.findall(shifted)) < mtime
    for p in (path, sim.sub / f'agent-{aid}.meta.json'):
        os.utime(p, (mtime, mtime))
    sim.flush()
    ctx = collect.load_ctx(server.parse_args(['--out', str(tmp_path / 'out'), '--once', *sim.args()]))
    flow = json.loads((HERE.parent / 'scripts' / 'flow.json').read_text(encoding='utf-8'))
    return ctx, aid, flow


def _node(res, nid):
    return next(n for n in res['flow']['nodes'] if n['id'] == nid)


def test_real_runner_denied_relaunch(tmp_path):
    ctx, aid, flow = _replay(tmp_path)
    agent = ctx.run.agents[aid]
    assert agent.type == 'runner'
    ids = [tid for tid, (n, _i) in agent.tu.items() if n == 'Bash']
    calls = flow_state._bash_calls(agent)
    assert len(ids) == len(calls) and calls  # the fold keeps ids and calls aligned (duplicate transcript lines)
    denied = [c for c in calls if STALE.search(c[1]) and c[2] and not c[5]]
    assert len(denied) == 1  # the denied `--stale --target V18,V10` launch: err True, ran False
    assert denied[0][2] is True and denied[0][5] is False
    relaunch = [c for c in calls if STALE.search(c[1]) and c[5]]
    assert relaunch and relaunch[0][0] > denied[0][0]  # the background relaunch ran
    node = _node(flow_state.compute(ctx, flow), 'dbg_rerun_stale')
    assert node['runs'] >= 1
    assert node['state'] != 'failed' and node['fails'] == 0


def test_real_runner_old_rule_red(tmp_path, monkeypatch):
    ctx, _aid, flow = _replay(tmp_path)
    monkeypatch.setattr(flow_state, '_never_ran', lambda *a, **k: False)  # the old rule: every is_error call ran
    node = _node(flow_state.compute(ctx, flow), 'dbg_rerun_stale')
    assert node['state'] == 'failed'
