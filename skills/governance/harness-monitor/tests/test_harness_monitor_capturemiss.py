# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""R19 (V17): `live-capture-miss` problem rows (plan K11; D70 debug, D71 runner). Fixtures are harness_sim agents plus
run records written with capture / stuck / inconclusive_reason keys. Display only: rows are read from problems.compute."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import collect  # noqa: E402
import harness_sim as hs  # noqa: E402
import problems  # noqa: E402
import server  # noqa: E402

mf = hs.mf
STEM = 'V01-20261030T000000Z'
CAP_LINE = '[validation_status] CAPTURE kind=hang status=ok dir=/runs/V01-20261030T000000Z-capture summary=s.json reason=hang'
STUCK_LINE = '[validation_status] STUCK kind=hang reason=spinning cpu=99 gpuc=0 gpud=0 series=3 capture=-'


def _sim(tmp_path):
    return hs.Sim(tmp_path, elapsed=4000)


def _cap_dir(sim):
    return (sim.td / 'runs' / f'{STEM}-capture').as_posix()


def _rec(sim, **extra):
    """A run record of V01 stamped before every agent of the sim (agents start at sim.start + 30)."""
    rec = dict(case='V01', outcome='FAIL', commit='abc123', tier='tier0', machine='gpu', duration_s=10, tree='t',
               timestamp=mf._iso(sim.start + 5))
    rec.update(extra)
    sim.runs.append(rec)


def _ok_capture(sim):
    _rec(sim, capture=[dict(kind='hang', status='ok', dir=_cap_dir(sim) + '/evidence-1', summary='summary.json', reason='hang')],
         stuck=dict(kind='hang', reason='spinning', captures=[_cap_dir(sim) + '/evidence-1']))


def _misses(sim, tmp_path):
    sim.flush()
    ctx = collect.load_ctx(server.parse_args(['--out', str(tmp_path / 'out'), '--once', *sim.args()]))
    res = problems.compute(ctx)
    return [p for p in res['problems'] if p.get('kind') == 'live-capture-miss'], ctx


def _debug(sim, tools, **kw):
    return sim.agent('debug', 'SUBTASK: t5\nV01 hangs, find the root cause', tools, handback=kw.pop('handback', 'Verdict: fixed'), **kw)


def test_debug_miss_flagged(tmp_path):
    sim = _sim(tmp_path)
    _ok_capture(sim)
    aid = _debug(sim, [('Read', dict(file_path='/work/laiath/src/other.rs'))])
    rows, _ = _misses(sim, tmp_path)
    assert len(rows) == 1
    r = rows[0]
    assert r['id'].startswith('live-capture-miss:') and r['agent_id'] == aid
    assert r['state'] == 'open' and r['cases'] == ['V01'] and r['impact']


def test_debug_read_capture_not_flagged(tmp_path):
    sim = _sim(tmp_path)
    _ok_capture(sim)
    _debug(sim, [('Read', dict(file_path=_cap_dir(sim) + '/evidence-1/summary.json'))])
    rows, _ = _misses(sim, tmp_path)
    assert rows == []


def test_debug_ran_proc_snapshot_not_flagged(tmp_path):
    sim = _sim(tmp_path)
    _ok_capture(sim)
    _debug(sim, [('Bash', dict(command='python skills/debug/live_capture/proc_snapshot.py hang --case-tag t1 --out /c/tmp/x'))],
           results='LIVE-CAPTURE kind=hang status=ok dir=/c/tmp/x summary=/c/tmp/x/summary.json reason=-')
    rows, _ = _misses(sim, tmp_path)
    assert rows == []


def test_running_debug_not_flagged(tmp_path):
    sim = _sim(tmp_path)
    _ok_capture(sim)
    _debug(sim, [('Read', dict(file_path='/work/laiath/src/other.rs'))], handback=None, running=True, results='pending')
    rows, _ = _misses(sim, tmp_path)
    assert rows == []


def test_no_capture_record_no_row(tmp_path):
    sim = _sim(tmp_path)
    _rec(sim)  # a FAIL record with no capture / stuck / timeout reason: not a handed case
    _debug(sim, [('Read', dict(file_path='/work/laiath/src/other.rs'))])
    rows, _ = _misses(sim, tmp_path)
    assert rows == []
    sim2 = _sim(tmp_path / 'none')  # no record at all
    _debug(sim2, [('Read', dict(file_path='/work/laiath/src/other.rs'))])
    rows, _ = _misses(sim2, tmp_path / 'none')
    assert rows == []


def test_timeout_liveness_miss_flagged(tmp_path):
    sim = _sim(tmp_path)
    _rec(sim, outcome='INCONCLUSIVE', inconclusive_reason='timeout-no-stuck-evidence:quiet',
         artifact=f'/work/laiath/.laiath/tasks/x/runs/{STEM}.log')
    aid = _debug(sim, [('Read', dict(file_path='/work/laiath/src/other.rs'))])
    rows, _ = _misses(sim, tmp_path)
    assert [r['agent_id'] for r in rows] == [aid] and rows[0]['cases'] == ['V01']
    sim2 = _sim(tmp_path / 'read')  # reading the liveness log is the evidence read
    _rec(sim2, outcome='INCONCLUSIVE', inconclusive_reason='timeout-no-stuck-evidence:quiet',
         artifact=f'/work/laiath/.laiath/tasks/x/runs/{STEM}.log')
    _debug(sim2, [('Read', dict(file_path=f'/work/laiath/.laiath/tasks/x/runs/{STEM}-liveness.jsonl'))])
    rows, _ = _misses(sim2, tmp_path / 'read')
    assert rows == []


def test_runner_omitted_lines_flagged(tmp_path):
    sim = _sim(tmp_path)
    aid = sim.runner('python validation_status.py run t V01', results=f'{CAP_LINE}\n{STUCK_LINE}\nexit 1',
                     handback='V01 FAIL, see the log')
    rows, _ = _misses(sim, tmp_path)
    assert [r['agent_id'] for r in rows] == [aid]
    assert rows[0]['id'] == f'live-capture-miss:{aid}' and rows[0]['state'] == 'open'


def test_runner_copied_lines_not_flagged(tmp_path):
    sim = _sim(tmp_path)
    sim.runner('python validation_status.py run t V01', results=f'{CAP_LINE}\n{STUCK_LINE}\nexit 1',
               handback=f'V01 FAIL\n{CAP_LINE}\n{STUCK_LINE}')
    rows, _ = _misses(sim, tmp_path)
    assert rows == []


def test_debug_miss_reads_ids_from_task_section_only(tmp_path):
    """Ids named by the hook-injected context above `## Your Task` are not handed cases (FIX4 item 2)."""
    sim = _sim(tmp_path)
    for case in ('V01', 'V09'):
        _rec(sim, case=case, outcome='INCONCLUSIVE', inconclusive_reason='timeout-no-stuck-evidence:quiet')
    prompt = ('# context\nspec table row V09 hangs\n\n## Your Task\n\nSUBTASK: t5\nV01 hangs, find the root cause')
    aid = sim.agent('debug', prompt, [('Read', dict(file_path='/work/laiath/src/other.rs'))], handback='Verdict: fixed')
    rows, _ = _misses(sim, tmp_path)
    assert [r['agent_id'] for r in rows] == [aid] and rows[0]['cases'] == ['V01']


def test_debug_waiting_on_experiment_not_flagged(tmp_path):
    """A debug unit that ends WAITING ON EXPERIMENT handed the capture to runner: no row (FIX4 item 3)."""
    sim = _sim(tmp_path)
    _ok_capture(sim)
    _debug(sim, [('Read', dict(file_path='/work/laiath/src/other.rs'))],
           handback='WAITING ON EXPERIMENT E1 - /work/laiath/.laiath/tasks/x/debug-graph.json')
    rows, _ = _misses(sim, tmp_path)
    assert rows == []


GREP_CMD = 'grep -n hang skills/debug/live_capture/proc_snapshot.py'
LC_OK = 'LIVE-CAPTURE kind=hang status=ok dir=/c/tmp/y summary=- reason=-'


def test_debug_grep_of_tool_not_credited(tmp_path):
    """C-MISSCREDIT: only a real invocation that printed an output dir credits a debug unit (the `is_use` predicate)."""
    sim = _sim(tmp_path)
    _ok_capture(sim)
    grep = _debug(sim, [('Bash', dict(command=GREP_CMD))])
    machine = _debug(sim, [('Bash', dict(command='python skills/debug/live_capture/proc_snapshot.py machine'))],
                     results='MACHINE-SAMPLE {}')
    used = _debug(sim, [('Bash', dict(command='python3 skills/debug/live_capture/proc_snapshot.py hang --tree 1'))],
                  results=LC_OK)
    runner = sim.runner('python validation_status.py run t V01', results=f'{CAP_LINE}\n{STUCK_LINE}\nexit 1',
                        handback='V01 FAIL, see the log')
    rows, _ = _misses(sim, tmp_path)
    by_agent = {r['agent_id']: r for r in rows}
    assert set(by_agent) == {grep, machine, runner} and used not in by_agent
    assert by_agent[grep]['cause'] == 'no-capture-use' and by_agent[machine]['cause'] == 'no-capture-use'
    assert by_agent[grep]['cases'] == ['V01']
    assert by_agent[runner]['cause'] == 'report-omits'


def test_live_uses_from_collect(tmp_path):
    """C-USEFEED: the usage view takes the Problems rows (no-capture-use only) and the unit case ids from collect."""
    import live_evidence
    sim = _sim(tmp_path)
    _ok_capture(sim)
    grep = _debug(sim, [('Bash', dict(command=GREP_CMD))])
    ran = sim.agent('debug', 'SUBTASK: t6\nV10 hangs, find the root cause',
                    [('Bash', dict(command='python skills/debug/live_capture/proc_snapshot.py hang --case-tag V10'))],
                    handback='Verdict: fixed', results=LC_OK)
    runner = sim.runner('python validation_status.py run t V01', results=f'{CAP_LINE}\n{STUCK_LINE}\nexit 1',
                        handback='V01 FAIL, see the log')
    rows, ctx = _misses(sim, tmp_path)
    prob = {r['agent_id']: r for r in rows}
    assert set(prob) == {grep, runner}
    sec = collect.live_evidence_section(ctx)
    uses = sec['uses']
    missed = [u for u in uses if u['means'] == 'missed']
    assert len(missed) == 1
    gkey = prob[grep]['id'].split(':', 1)[1]
    assert missed[0]['by'] == f'debug {gkey}' and missed[0]['case'] == ', '.join(prob[grep]['cases'])
    assert missed[0]['t'] == live_evidence._epoch(prob[grep]['started_at'])
    caps = [u for u in uses if u['means'] == 'agent capture']
    assert len(caps) == 1 and caps[0]['detail'] == 'proc_snapshot.py hang' and caps[0]['case'] == 'V10'
    assert caps[0]['by'] != missed[0]['by'] and not caps[0]['by'].endswith(gkey)
    assert not [u for u in uses if u['by'].startswith('runner')]  # report-omits is a Problems row only
    cards = {c['means']: c for c in sec['cards']}
    assert cards['missed']['used'] == len({c for u in missed for c in u['case'].split(', ')}) == 1
    assert cards['agent capture']['used'] == len(caps) == 1
    # a raising section falls back to the empty value (DEFAULTS), never a raise
    orig = live_evidence.section
    live_evidence.section = lambda *a, **k: (_ for _ in ()).throw(RuntimeError('boom'))
    try:
        snap = collect.build_snapshot(collect.load_ctx(server.parse_args(['--out', str(tmp_path / 'out2'), '--once', *sim.args()])))
    finally:
        live_evidence.section = orig
    assert snap['live_evidence'] == {'uses': [], 'cards': []}
