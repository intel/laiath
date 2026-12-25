# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""external epic run layout: the active session's resolve_state / resolve_meta / run_config.json live in
<artifacts>/epic/sessions/s<k>/ (the epic runner points each session's artifacts there), not in <artifacts>.
The live layout reads them from the `running` session of epic/epic_status.json; non-epic layouts are unchanged."""
import shutil
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
HM = HERE.parent / 'scripts'
sys.path.insert(0, str(HM))
sys.path.insert(0, str(HERE))
import collect  # noqa: E402
import harness_sim  # noqa: E402
import test_harness_monitor_ctxcard as cc  # noqa: E402

KEY = 'CLAUDE_CODE_AUTO_COMPACT_WINDOW'
mf = cc.mf


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv(KEY, raising=False)


def _sim(root):
    """#79-shaped sim (main ctx 175000 tokens) with run_config window 230000 at <artifacts>/run_config.json."""
    sim = harness_sim.Sim(root)
    sim.set_run_config(230_000, model='sonnet')
    sim.main_bash('echo ctx')
    sim.t += 10
    sim.main.append(mf._asst(sim.t, 'mmctx', [mf._tu('tu_ctx', 'Bash', command='echo big')], inp=100, cr=100_000,
                             cc=74_900))
    sim.main.append(mf._result(sim.t + 3, 'tu_ctx', 'ok'))
    sim.t += 10
    sim.flush()
    return sim


def _epicify(sim, states=('done', 'running', 'pending')):
    """Move the per-session files into epic/sessions/s<k> of the running session (live external layout of build 22)."""
    art = sim.art
    ep = art / 'epic'
    sess = [dict(k=k, state=s) for k, s in enumerate(states)]
    cur = max(k for k, s in enumerate(states) if s != 'pending')  # the session holding this run's files
    mf._wjson(ep / 'epic_status.json', dict(schema='laiath.harness-epic-status/v1', state='running', sessions=sess))
    for k, s in enumerate(states):
        if s == 'pending':
            continue
        d = ep / 'sessions' / f's{k}'
        d.mkdir(parents=True, exist_ok=True)
        if k != cur:  # an earlier session: finished, with a smaller window and its own resolve_meta
            mf._wjson(d / 'run_config.json', {'schema': 'harness-run-config/v1', 'auto_compact_window': 111_000})
            mf._wjson(d / 'resolve_meta.json', {'session_id': 'old-session', 'auto_compact_window': 111_000})
            mf._wjson(d / 'resolve_state.json', dict(resolve_start=sim.start - 5000, before_sessions=[]))
        else:
            shutil.move(str(art / 'run_config.json'), str(d / 'run_config.json'))
            shutil.move(str(art / 'resolve_state.json'), str(d / 'resolve_state.json'))
    return ep


def _ctx(sim):
    import server
    return collect.load_ctx(server.parse_args(['--once', '--out', str(sim.root / 'out'), *sim.args()]))


def test_epic_running_session_run_config(tmp_path):
    sim = _sim(tmp_path / 'e')
    ep = _epicify(sim)
    assert not (sim.art / 'run_config.json').exists() and not (sim.art / 'resolve_state.json').exists()
    ctx = _ctx(sim)
    assert ctx.mode == 'live'
    assert ctx.layout['run_config'] == ep / 'sessions' / 's1' / 'run_config.json'
    assert ctx.layout['resolve_meta'] is None  # s0's resolve_meta is not this run's: the run is still going
    h = collect.header(ctx)
    assert h['resolve_state'] == 'running'
    assert h['ctx_main_tokens'] == 175_000
    assert h['ctx_main_compact_window'] == 230_000 and h['ctx_main_compact_source'] == 'run_config'
    assert h['ctx_main_compact_pct'] == round(100 * 175_000 / 230_000)


def test_epic_no_running_session_uses_latest_started(tmp_path):
    sim = _sim(tmp_path / 'd')
    ep = _epicify(sim, states=('done', 'done'))
    mf._wjson(ep / 'sessions' / 's1' / 'resolve_meta.json', {'session_id': harness_sim.SID})
    ctx = _ctx(sim)
    assert ctx.layout['run_config'] == ep / 'sessions' / 's1' / 'run_config.json'
    assert ctx.layout['resolve_meta'] == ep / 'sessions' / 's1' / 'resolve_meta.json'
    assert collect.header(ctx)['ctx_main_compact_window'] == 230_000


def test_non_epic_layout_unchanged(tmp_path):
    sim = _sim(tmp_path / 'n')
    ctx = _ctx(sim)
    assert ctx.layout['run_dir'] == sim.art
    assert ctx.layout['run_config'] == sim.art / 'run_config.json'
    assert collect.header(ctx)['ctx_main_compact_window'] == 230_000
    # a top-level resolve_state.json wins over a stray epic dir
    _epicify(sim)
    mf._wjson(sim.art / 'resolve_state.json', dict(resolve_start=sim.start, before_sessions=[]))
    assert collect._epic_run_dir(sim.art) is None
    assert collect._epic_run_dir(None) is None
    (sim.art / 'resolve_state.json').unlink()
    (sim.art / 'epic' / 'epic_status.json').write_text('{not json', encoding='utf-8')
    assert collect._epic_run_dir(sim.art) is None


def _liveness(path, cpu):
    import time
    now = time.time()
    ent = dict(reachable=True, target='local', uptime_s=1000.0, load1=0.1, gpus=[], gpu_reason='', os='linux',
               last_sample=mf._iso(now - 1), cpu_busy_pct=cpu, cpu_state='busy')
    mf._wjson(path, {'schema': 'laiath.machine-liveness/v1', 'updated': mf._iso(now), 'writer_pid': 1,
                     'interval_s': 30.0, 'machines': {'gpu': dict(ent), 'local': dict(ent)}})


def test_epic_machines_from_running_session(tmp_path):
    """Live external epic run: machine-watch writes machine-liveness.json into the active session dir only; the header's
    Machines rows come from it (before the fix `machines` was None while `liveness` was filled)."""
    sim = _sim(tmp_path / 'm')
    ep = _epicify(sim)
    _liveness(ep / 'sessions' / 's0' / 'machine-liveness.json', 11.0)  # a finished session's file: not this run's
    _liveness(ep / 'sessions' / 's1' / 'machine-liveness.json', 42.0)
    assert not (sim.art / 'machine-liveness.json').exists()
    ctx = _ctx(sim)
    ms = collect.machine_state(ctx)
    assert ms is not None and ms['machines']['gpu']['cpu_busy_pct'] == 42.0
    rows = collect.header(ctx)['machines']
    assert rows and {r['machine'] for r in rows} == {'gpu', 'local'}
    # a session subtasks.json (written by the epic session) is found in run_dir before <artifacts>
    mf._wjson(ep / 'sessions' / 's1' / 'subtasks.json', {'items': []})
    assert collect._ledger_cands(ctx, 'subtasks', 'nokey')[0] == ep / 'sessions' / 's1' / 'subtasks.json'


def test_non_epic_machines_from_artifacts(tmp_path):
    sim = _sim(tmp_path / 'nm')
    _liveness(sim.art / 'machine-liveness.json', 7.0)
    ctx = _ctx(sim)
    assert ctx.layout['run_dir'] == sim.art
    assert collect.machine_state(ctx)['machines']['gpu']['cpu_busy_pct'] == 7.0
