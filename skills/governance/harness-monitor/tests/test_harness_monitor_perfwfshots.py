# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Perf workflow view in real Chrome at 1600 px: the `perfwf_` row, the tuning-run line and the kernels table (V01).

`test_wfshots_e2e` runs eleven shots (`wf-multi-round`, `wf-stop-no-gain`, `wf-stop-goal`, `wf-absent`, `wf-remote`,
`wf-before-round`, `wf-attempt-propose`, `wf-attempt-test`, `wf-attempt-kept`, `wf-attempt-dropped`, `wf-maxnote`).
The five attempt-state shots also print `WFSTATE <name> current= keep= note=`. Each shot is: `perf_fixtures.build_full` task -> `server.State.collect_once` snapshot ->
`perf_layout.check` (dom_probe, width 1600) -> asserts -> `WFSHOT <name> ...` -> PNG through the chrome-headless-shot skill
(`shot.py`; this file never starts Chrome itself) -> `SHOT <name> bytes= path=`. PNGs go to env `PERF_SHOTS_OUT` (default:
the pytest tmp dir). The end prints `WFSHOTS-DONE 11`.
`test_wfshots_control` proves the checker sees an injected overlap (`WFSHOT-CONTROL svg-wf svg_overlap=1`).

Gate: the epicshots gate verbatim (Chrome installed, `LAIATH_HEADLESS_SHOT` naming the skill), same two `SKIP:` prints.

Bounds: eleven shots (one `shot.py`, `subprocess.run(..., timeout=120)`, and one `dom_probe` each) and one control (one
`dom_probe`, own 90 s timeout and two attempts); no loop spawns anything else.
"""
import copy
import json
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'scripts'))
import llm_backend  # noqa: E402
import perf_fixtures  # noqa: E402
import perf_layout  # noqa: E402
import server  # noqa: E402
from test_harness_monitor_perfshots import TAIL, _check, _clean, _freq_csv, _gate, _mkdir, _render, _shot  # noqa: E402
from test_harness_monitor_perfwf import BANNED  # noqa: E402

NOTE30 = 'tuning note of thirty chars ok'  # 30 chars
SKILL160 = 'skills/kernel/' + 'very-long-skill-directory-name/' * 4 + 'x' * 13 + '/SKILL.md'  # 160 chars


def _collect_full(root, name):
    """perf_fixtures.build_full(name) + freq CSV -> collect once -> (snapshot path, snapshot dict)."""
    base = root / name
    child = perf_fixtures.build_full(base / 'tree', name)
    _freq_csv(child, 0.0)
    out = base / 'out'
    out.mkdir(parents=True, exist_ok=True)
    llm_backend._PREV.clear()
    state = server.State(server.parse_args(['--out', str(out), '--port', '0', '--host', '127.0.0.1',
                                            '--task-dir', str(child), '--home', str(base / 'home'),
                                            '--laiath', str(base / 'laiath'),
                                            '--projects-dir', str(_mkdir(base / 'projects'))]))
    state.collect_once()
    path = out / 'snapshot.json'
    return path, json.loads(path.read_text(encoding='utf-8'))


def _node(snap, nid):
    return next((n for n in snap['flow']['nodes'] if n.get('id') == nid), None)


def _maxnote(snap):
    s = copy.deepcopy(snap)
    for n in s['flow']['nodes']:
        if str(n.get('id', '')).startswith('perfwf_'):
            n['note'] = NOTE30
    runs = s['perf']['kernels']['runs']
    skills = next(a['skills'] for r in runs for a in r['attempts'] if a.get('skills'))
    skills[0] = SKILL160
    return s


def _labels_ok(name, labels):
    bad = [f'{k}={v!r}' for k, v in labels.items()
           if not v or len(v) > 16 or set(re.findall(r'[a-z]+', v.lower())) & set(BANNED)]
    _check(not bad, f'{name}: labels not short/plain: {bad}')


def _wf_shot(name, snap, work, out_root):
    r = perf_layout.check(snap, work / name / 'probe', name)
    _clean(name, r)
    _check(r['lane'] == 6, f'{name}: lane={r["lane"]}, want 6 g[data-id^=perf_] nodes')
    _labels_ok(name, r['labels'])
    _check(r['titles'] == r['lane'] + r['wf_lane'], f'{name}: titles={r["titles"]} want {r["lane"] + r["wf_lane"]}')
    _check(r['sperf_bottom'] > r['sperf_top'] >= 0, f'{name}: #s-perf rect {r["sperf_top"]}..{r["sperf_bottom"]}')
    cur = next((i for i in r['running'] if i.startswith('perfwf_')), 'none')
    print(f'WFSHOT {name} lane={r["lane"]} wf_lane={r["wf_lane"]} cur={cur} labels_ok=1 titles={r["titles"]} '
          f'krows={r["krows"]} {TAIL}', flush=True)
    use = work / name / 'snap.json'
    use.parent.mkdir(parents=True, exist_ok=True)
    use.write_text(json.dumps(snap), encoding='utf-8')
    static = work / name / 'static' / 'index.html'
    _render(use, static)
    _shot(name, static.resolve().as_uri(), out_root, max(r['sperf_bottom'], r['flow_bottom']))
    return r


def _wf_state(name, snap):
    keep = _node(snap, 'perfwf_keep') or {}
    cur = (snap['perf'].get('workflow') or {}).get('current') or 'none'
    print(f'WFSTATE {name} current={cur} keep={keep.get("state") or "none"} note={keep.get("note") or "none"}', flush=True)


def test_wfshots_e2e(tmp_path):
    print('')
    _gate()
    out_root = Path(os.environ.get('PERF_SHOTS_OUT') or (tmp_path / 'shots'))
    out_root.mkdir(parents=True, exist_ok=True)
    work = tmp_path / 'work'
    done = 0

    _, multi = _collect_full(work, 'wf-multi-round')
    r = _wf_shot('wf-multi-round', multi, work, out_root)
    _check(r['wf_lane'] == 8 and 'perfwf_write' in r['running'], f'wf-multi-round: wf_lane={r["wf_lane"]} running={r["running"]}')
    _check(r['krows'] >= 6, f'wf-multi-round: krows={r["krows"]}, want >= 6')
    done += 1

    _, ng = _collect_full(work, 'wf-stop-no-gain')
    r = _wf_shot('wf-stop-no-gain', ng, work, out_root)
    _check('plateau' in (_node(ng, 'perf_exit') or {}).get('note', ''), 'wf-stop-no-gain: perf_exit note lacks plateau')
    _check((_node(ng, 'perfwf_engine') or {}).get('state') == 'skipped', 'wf-stop-no-gain: perfwf_engine not skipped')
    _check('Summary' in r['wftext'], f'wf-stop-no-gain: wftext {r["wftext"]!r} does not name Summary')
    done += 1

    _, goal = _collect_full(work, 'wf-stop-goal')
    r = _wf_shot('wf-stop-goal', goal, work, out_root)
    _check('exhausted' in (_node(goal, 'perf_exit') or {}).get('note', ''), 'wf-stop-goal: perf_exit note lacks exhausted')
    _check((_node(goal, 'perfwf_engine') or {}).get('state') == 'done', 'wf-stop-goal: perfwf_engine not done')
    _check(r['kwhy'] >= 1, f'wf-stop-goal: kwhy={r["kwhy"]}, want >= 1 (round reason)')
    done += 1

    _, ab = _collect_full(work, 'wf-absent')
    r = _wf_shot('wf-absent', ab, work, out_root)
    _check(r['wf_lane'] == 8, f'wf-absent: wf_lane={r["wf_lane"]}, want 8')
    _check(r['wftext'].startswith('KO run: absent - no kernel_optimizer_launch_args.json'), f'wf-absent: wftext {r["wftext"]!r}')
    _check(r['ktext'].startswith('Kernels tuned: absent -') and r['krows'] == 0, f'wf-absent: ktext {r["ktext"]!r} krows={r["krows"]}')
    done += 1

    _, rem = _collect_full(work, 'wf-remote')
    r = _wf_shot('wf-remote', rem, work, out_root)
    _check('box1' in r['wftext'] and 'ko_exec.sh get' in r['wftext'], f'wf-remote: wftext {r["wftext"]!r}')
    done += 1

    _, br = _collect_full(work, 'wf-before-round')
    r = _wf_shot('wf-before-round', br, work, out_root)
    _wf_state('wf-before-round', br)
    _check(r['wf_lane'] == 8, f'wf-before-round: wf_lane={r["wf_lane"]}, want 8')  # all eight stages before a run (b630b258a; wf-absent above)
    _check(len(br['perf']['rounds']) == 0, f'wf-before-round: rounds={len(br["perf"]["rounds"])}, want 0')
    _check(r['wftext'].startswith('KO run: absent - no kernel_optimizer_launch_args.json'), f'wf-before-round: wftext {r["wftext"]!r}')
    _check(r['krows'] == 0, f'wf-before-round: krows={r["krows"]}, want 0')
    done += 1

    for name, step in (('wf-attempt-propose', 'perfwf_propose'), ('wf-attempt-test', 'perfwf_test')):
        _, sn = _collect_full(work, name)
        r = _wf_shot(name, sn, work, out_root)
        _wf_state(name, sn)
        _check(r['wf_lane'] == 8 and step in r['running'], f'{name}: wf_lane={r["wf_lane"]} running={r["running"]}')
        done += 1

    for name, last in (('wf-attempt-kept', 'kept'), ('wf-attempt-dropped', 'dropped')):
        _, sn = _collect_full(work, name)
        r = _wf_shot(name, sn, work, out_root)
        _wf_state(name, sn)
        keep = _node(sn, 'perfwf_keep') or {}
        _check(r['wf_lane'] == 8 and not [i for i in r['running'] if i.startswith('perfwf_')],
               f'{name}: wf_lane={r["wf_lane"]} running={r["running"]}')
        _check(sn['perf']['workflow'].get('current') == 'keep', f'{name}: current={sn["perf"]["workflow"].get("current")!r}')
        _check(keep.get('state') == 'done' and f'last: {last}' in keep.get('note', ''), f'{name}: keep node {keep!r}')
        if last == 'dropped':
            _check(keep.get('fails') == 1, f'{name}: keep fails={keep.get("fails")!r}, want 1')
        done += 1

    _wf_shot('wf-maxnote', _maxnote(multi), work, out_root)
    done += 1

    _check(done == 11, f'{done} shots done')
    print(f'WFSHOTS-DONE {done}', flush=True)


def _ko_launch(path, run_id, kname, wf):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {'kernel': {'name': kname, 'combination': ['ffi_' + kname]}} if kname else {}
    path.write_text(json.dumps({'args': {'run_id': run_id, 'workflow_dir': str(wf), 'input_contract': {'meta': meta}}}),
                    encoding='utf-8')


def test_ko_kernels_name_from_other_launch_args(tmp_path):
    """An older run's kernel name comes from another `.laiath/tmp/**/kernel_optimizer_launch_args.json` with its run_id."""
    import perf_view
    root = tmp_path / 'repo'
    td = root / '.laiath' / 'tasks' / 'tsk'
    td.mkdir(parents=True)
    wf = root / 'wf'
    runs = wf / '.runs'
    for rid in ('r_new', 'r_old', 'r_nested', 'r_none'):
        (runs / rid / 'memory').mkdir(parents=True)
        (runs / rid / 'memory' / 'node_0.json').write_text('{"node_id": 0}', encoding='utf-8')
    tmp = root / '.laiath' / 'tmp'
    _ko_launch(tmp / 'tsk' / 'kernel_optimizer_launch_args.json', 'r_new', 'k_new', wf)
    _ko_launch(tmp / 'ko-old' / 'kernel_optimizer_launch_args.json', 'r_old', 'k_old', wf)
    _ko_launch(tmp / 'tsk' / 'ko-nested' / 'kernel_optimizer_launch_args.json', 'r_nested', 'k_nested', wf)
    _ko_launch(tmp / 'ko-empty' / 'kernel_optimizer_launch_args.json', 'r_none', None, wf)
    _, k = perf_view._ko_runs(td, [], [])
    got = {r['run_id']: (r['kernel'], r['kernel_reason']) for r in k['runs']}
    print(f'KO-KNAME {sorted(got.items())}', flush=True)
    assert got['r_new'] == ('k_new', None)
    assert got['r_old'] == ('k_old', None)
    assert got['r_nested'] == ('k_nested', None)
    assert got['r_none'][0] is None and 'launch args' in got['r_none'][1]


def test_epic_bound_perf_reads_child_dir(tmp_path):
    """Bound to the epic itself, the perf section reads the perf child (a sibling dir), so its tuning runs show."""
    import perf_view
    root = tmp_path / 'repo'
    tasks = root / '.laiath' / 'tasks'
    epic, child = tasks / 'ep', tasks / 'ep-s1-perf'
    child.mkdir(parents=True)
    epic.mkdir(parents=True)
    (epic / 'handoff.json').write_text(json.dumps({'stages': [
        {'session': 'perf', 'task': 'ep-s1-perf', 'status': 'pending', 'perf': {}}]}), encoding='utf-8')
    wf = root / 'wf'
    (wf / '.runs' / 'r1' / 'memory').mkdir(parents=True)
    (wf / '.runs' / 'r1' / 'memory' / 'node_0.json').write_text('{"node_id": 0}', encoding='utf-8')
    _ko_launch(root / '.laiath' / 'tmp' / 'ep-s1-perf' / 'kernel_optimizer_launch_args.json', 'r1', 'k1', wf)
    sec = perf_view.build(epic, epic)
    got = [(r['run_id'], r['kernel']) for r in sec['kernels']['runs']]
    print(f'EPIC-PERF task={sec["task"]} kernels={got}', flush=True)
    assert sec['task'] == 'ep-s1-perf' and got == [('r1', 'k1')]


def test_ko_share_from_kernel_span_table():
    """A `Kernel / span` + `% of token` hotspot table gives the share by the cell's first `code` span, exact or as a
    prefix of the combination FFI name; the `kernel` + `share` table shape is unchanged."""
    import perf_view
    rows = [['Rank', 'Kernel / span', 'Time per token', '% of token'],
            ['1', '`laiath_esimd_dequant_matvec_q8_0` layer shapes (3072x2304 x96 at 82 us = 92 GB/s, 86%)', '16 ms', '28%'],
            ['2', '`laiath_esimd_moe_fp4_matvec_byid` (gate-up 2304x2304 n_pairs=8, 84%)', '17 ms', '29.0%'],
            ['3', '`laiath_matvec_f32` (2304x64 x192 at 16.5 us)', '5 ms', '9%']]
    shares = perf_view._share_map([rows])
    q8 = perf_view._share_lookup(shares, 'q8_0_matvec_decode_m1_soa', ['laiath_esimd_dequant_matvec_q8_0_soa_aosparity_esimd'])
    moe = perf_view._share_lookup(shares, 'moe_fp4_matvec_byid_decode', ['laiath_esimd_moe_fp4_matvec_byid'])
    none = perf_view._share_lookup(shares, 'other', ['laiath_esimd_other'])
    old = perf_view._share_lookup(perf_view._share_map([[['kernel', 'share %'], ['k1 (note)', '12.5']]]), 'k1', [])
    print(f'KO-SHARE q8={q8} moe={moe} none={none} old={old}', flush=True)
    assert (q8, moe, none, old) == (28.0, 29.0, None, 12.5)


def test_wfshots_control(tmp_path):
    print('')
    _gate()
    work = tmp_path / 'work'
    path, _ = _collect_full(work, 'wf-multi-round')
    r = perf_layout.check(path, work / 'svg-wf' / 'probe', 'svg-wf', css='g[data-id^=perfwf_] text{font-size:40px !important}')
    _check(r['shown'] == 1, 'control svg-wf: #s-perf not shown')
    print(f'WFSHOT-CONTROL svg-wf svg_overlap={min(r["svg_overlap"], 1)}', flush=True)
    _check(r['svg_overlap'] >= 1, 'control svg-wf: svg_overlap not reported')
