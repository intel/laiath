# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Debug-graph episode liveness: debug -> WAITING ON EXPERIMENT -> runner -> resume-debug is one live episode."""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import harness_sim as hs  # noqa: E402

G2 = f'/work/laiath/.laiath/tasks/{hs.TASK}/debug-graph-2.json'
G2_WIN = f'C:\\work\\repo2\\.laiath\\tasks\\{hs.TASK}\\debug-graph-2.json'
WAIT1 = f'WAITING ON EXPERIMENT e1 — {G2_WIN}\n\nthe driver cannot find the CLI'
WAIT2 = f'WAITING ON EXPERIMENT e2 — {G2_WIN}\n\nnew defect: wording'


def _snap(tmp_path, phase):
    sim = hs._s4_base(tmp_path / 'ws', 4000)
    sim.agent('debug', 'SUBTASK: t5\ndebug C02 failure\nObserved: crash on C02', [('Bash', dict(command='x'))],
              handback=hs.FIXED('C02'))
    sim.graph([dict(id='a1', command='run C02', status='done', hypothesis='h', conclusion='CONFIRMED x')],
              bug='C02 crash', name='debug-graph.json', problem_ids=['C02'])
    exps = [dict(id='e1', hypothesis='H1 discovery', command='run C04', status='running')]
    first = sim.agent('debug', 'SUBTASK: t6\ndebug C04 FAIL\nObserved: wrong output on C04',
                      [('Bash', dict(command='x')), ('Write', dict(file_path=G2))],
                      running=phase == 'debug', handback=None if phase == 'debug' else WAIT1)
    if phase != 'debug':
        sim.agent('runner', f'SUBTASK: t7\nExperiment e1 in {G2.replace("/work/laiath", "C:/work/repo2")} '
                  '(read that entry; run exactly its command).', [('Bash', dict(command='run C04'))],
                  running=phase == 'runner', results='pending' if phase == 'runner' else 'ok',
                  handback=None if phase == 'runner' else 'C04 FAIL exit=1')
    resume = None
    if phase in ('resume', 'waiting', 'closed'):
        exps[0].update(status='done', conclusion='REFUTED new defect')
        exps.append(dict(id='e2', hypothesis='H2 wording', command='run C04', status='pending'))
        hb = {'resume': None, 'waiting': WAIT2, 'closed': hs.FIXED('C04')}[phase]
        resume = sim.agent('debug', f'SUBTASK: t8\nresume-debug {G2_WIN}\ne1 is done (status done, raw_data_path set)',
                           [('Bash', dict(command='x'))], running=phase == 'resume', handback=hb)
    sim.graph(exps, bug='C04 wrong output', name='debug-graph-2.json', problem_ids=[])  # no explicit owner
    sim.flush()
    out = tmp_path / 'out'
    r = subprocess.run([sys.executable, str(hs.SERVER), '--once', '--out', str(out), *sim.args()],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    s = json.loads((out / 'snapshot.json').read_text(encoding='utf-8'))
    gs = {Path(g['path']).name: g for g in s['debug_graph']['graphs']}
    ps = {p['agent_id']: p for p in s['problems'] if p.get('agent_id')}
    return s, gs, ps, first, resume


def test_debug_running_owns_graph_live(tmp_path):
    s, gs, ps, first, _ = _snap(tmp_path, 'debug')
    assert gs['debug-graph-2.json']['live'] and gs['debug-graph-2.json']['problem'] == first
    assert not gs['debug-graph.json']['live']


def test_runner_of_experiment_keeps_graph_live(tmp_path):
    s, gs, ps, first, _ = _snap(tmp_path, 'runner')
    g = gs['debug-graph-2.json']
    assert ps[first]['state'] != 'fixing'  # the debug handed off; only the runner works now
    assert g['live'] and g['live_by'].startswith('runner ') and g['problem'] == first
    assert s['debug_graph']['live'] and s['debug_graph']['path'].endswith('debug-graph-2.json')
    assert not gs['debug-graph.json']['live']


def test_resume_debug_owns_graph_and_episode(tmp_path):
    s, gs, ps, first, resume = _snap(tmp_path, 'resume')
    g = gs['debug-graph-2.json']
    assert g['live'] and g['problem'] == resume and g['live_by'] == f'debug {resume}'
    names = [Path(x['path']).name for x in s['debug_graph']['graphs']]
    assert names[ps[first]['graph']] == names[ps[resume]['graph']] == 'debug-graph-2.json'


def test_waiting_between_debug_and_runner_is_live(tmp_path):
    s, gs, ps, first, resume = _snap(tmp_path, 'waiting')
    g = gs['debug-graph-2.json']
    assert g['live'] and g['live_by'].startswith('waiting: WAITING ON EXPERIMENT e2')


def test_waiting_served_by_finished_runner_is_not_live(tmp_path):
    # HG-019 (#33): the runner of the awaited experiment ran and ended after the handback, no resume followed
    s, gs, ps, first, resume = _snap(tmp_path, 'served')
    g = gs['debug-graph-2.json']
    assert resume is None and g['problem'] == first
    assert not g['live'] and g['live_by'] is None


def test_episode_closed_by_fix_is_archived(tmp_path):
    s, gs, ps, first, resume = _snap(tmp_path, 'closed')
    g = gs['debug-graph-2.json']
    assert not g['live'] and g['live_by'] is None and g['problem'] == resume
    assert not s['debug_graph']['live']
