# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Hand-built epic with a perf child mid-loop (shared by test_harness_monitor_perf.py and the screenshot run).

Layout: <root>/.laiath/tasks/ep (parent, handoff.json) and <root>/.laiath/tasks/ep-s1-perf (child with
platform-derived.json + a profiling table). Prints the child dir when run as a script:
    python perf_fixtures.py <root>
"""
import hashlib
import json
import os
import sys
from pathlib import Path

V2 = 'laiath.epic-handoff/v2'

TABLE = """# Hotspots (round 2, prefill)

| rank | kernel | share % | device ms | bound by |
|---|---|---|---|---|
| 1 | sdp_prefill_cascade | 41.2 | 118.4 | XMX / SLM |
| 2 | moe_grouped_gemm_up | 22.7 | 65.2 | HBM |
| 3 | rmsnorm_residual | 6.1 | 17.5 | launch |
| 4 | rope_qk | 3.3 | 9.4 | launch |
"""


def _w(p, d):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(d if isinstance(d, str) else json.dumps(d, indent=1), encoding='utf-8')


def metrics(dec4, pre4, dec8, pre8):
    def m(mid, ctx, bound, pct):
        mn = round(bound * (0.8 if mid.startswith('decode') else 0.6), 3)
        meas = round(bound * pct / 100, 3)
        return {'id': mid, 'cap': 'perf', 'ctx': ctx, 'unit': 'tok/s', 'bound': bound, 'min': mn, 'measured': meas,
                'pct': pct, 'met': meas >= mn, 'priority': 1}
    return [m('decode-4k', 4096, 92.4, dec4), m('prefill-4k', 4096, 3150.0, pre4),
            m('decode-8k', 8192, 88.1, dec8), m('prefill-8k', 8192, 3020.0, pre8)]


PROFILE_KINDS = ('confirmed', 'unconfirmed', 'untrusted-xmx', 'lock-lost', 'unreadable')
_PROFILE_REASONS = {'untrusted-xmx': ['xmx last-3 spread 0.090 > 0.05'], 'lock-lost': ['lock lost']}


def _profile_bytes(pid, kind, older=None):
    """Bytes of `.laiath/platforms/<pid>.json` for a kind (platform_profile.py keys); `older` makes other bytes."""
    if kind == 'unreadable':
        return b'{not json'
    trusted = kind in ('confirmed', 'unconfirmed')
    d = {'schema': 'laiath.platform-profile/v1', 'id': pid, 'measured_at': '2026-12-05T00:00:00+00:00',
         'bandwidth': {'runs_gbps': [455.0, 456.0, 457.0], 'median_gbps': 456.0, 'spread': 0.004},
         'xmx': {'runs_tflops': [95.0, 96.0, 97.0], 'sustained_tflops': 96.0, 'sustained_spread': 0.02},
         'trusted': trusted, 'reasons': list(_PROFILE_REASONS.get(kind, [])),
         'confirmed_by': 'fixture-user' if kind == 'confirmed' else None,
         'confirmed_at': '2026-12-05T00:05:00+00:00' if kind == 'confirmed' else None}
    if older:
        d['measured_at'] = '2026-12-01T00:00:00+00:00'
        d['note'] = str(older)
    return json.dumps(d, indent=1).encode('utf-8')


def profile(root, pid, kind, older=None):
    """Write `<root>/.laiath/platforms/<pid>.json`; -> (path, sha256 hex of the bytes written)."""
    b = _profile_bytes(pid, kind, older)
    p = Path(root) / '.laiath' / 'platforms' / f'{pid}.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b)
    return p, hashlib.sha256(b).hexdigest()


def _write_profile(root, pid, kind):
    return profile(root, pid, kind)[1] if kind else None


def platforms_input(task_dir, pid):
    _w(Path(task_dir) / 'platforms-input.json', [{'id': pid}])


def scope_platforms(task_dir, ids):
    _w(Path(task_dir) / 'scope' / 'scope.json', {'platforms': [{'id': i} for i in ids]})


def derived(profile_sha=None):
    """platform-derived.json as roofline_basis.compute writes it (penalty keys included); `profile_sha` optional."""
    d = _derived()
    if profile_sha is not None:
        d['profile_sha'] = profile_sha
    return d


def _derived():
    def pt(ctx, dec, dec_i, pre, pre_i):
        return {'ctx': ctx, 'decode_bound_tok_s': dec, 'decode_bound_ideal_tok_s': dec_i, 'prefill_bound_tok_s': pre,
                'prefill_bound_ideal_tok_s': pre_i, 'tpot_ideal_ms': round(1000 / dec_i, 3),
                'tpot_pen_ms': round(1000 / dec, 3), 'eta_ma': 0.82, 'eta_dense': 0.9, 'decay': 1.0, 'T': 1,
                'penalty_source': 'tier', 'eta_total': round(dec / dec_i, 4)}
    return {'schema': 'laiath.platform-derived/v2', 'platform': 'bmg-g31-b60', 'bandwidth_gbps': 456.0,
            'xmx_tflops': 96.0, 'weight_bytes': 3.0e9, 'flops_per_token': 6.0e9, 'pct': 80.0,
            'pct_by_metric': {'decode': 80.0, 'prefill': 60.0}, 'batch': 1, 'spec_width': 1,
            'prefill_ref_mhz': 2400, 'prefill_chunk': 2048, 'prefill_chunk_source': 'arch', 'chunk_eta': 0.85,
            'decode_min_tok_s': 73.9,
            'penalty_model': {'tiers': [[1.0, 0.8, 0.9]], 'ar_pct': 80, 'spec_pct': 70, 'batch_step_pct': 2,
                              'batch_max_drop': 20, 'prefill_pct': 60, 'chunk_eta': [[512, 0.7], [2048, 0.85]],
                              'source': 'fixture'},
            'points': [pt(4096, 92.4, 110.0, 3150.0, 3705.9), pt(8192, 88.1, 104.0, 3020.0, 3552.9)]}


RUN_LOG = """PERF_POINT req=0 valid=true prefill_tps=1800.0 decode_tps=40.0 prompt_tokens=4096 completion_tokens=64 finish_reason=length prefill_tokens=4096
PERF_POINT req=1 valid=false prefill_tps=9999.0 decode_tps=999.0 prompt_tokens=4096 completion_tokens=3 finish_reason=stop prefill_tokens=4096
PERF_INVALID req=1 reason=early-stop
PERF_POINT req=2 valid=true prefill_tps=2000.0 decode_tps=50.0 prompt_tokens=4096 completion_tokens=64 finish_reason=length prefill_tokens=4096
PERF_POINT req=3 valid=true prefill_tps=2200.0 decode_tps=60.0 prompt_tokens=4096 completion_tokens=64 finish_reason=length prefill_tokens=4096
"""
CLOCK_LINE = ('PERF_CLOCK prefill median_mhz=2100.0 ref_mhz=2400 factor=0.8750 power_state=PL1 n=120 source=linux\n')


def build_runs(task_dir, clock=True, name='runs/r1/perf.log'):
    """Write a perf run log (PERF_POINT lines incl. one valid=false outlier, optional PERF_CLOCK) under <task>/runs."""
    p = Path(task_dir) / name
    _w(p, RUN_LOG + (CLOCK_LINE if clock else 'PERF_CLOCK prefill unavailable reason=no-clock-source factor=1\n'))
    return p


def build(root, pending=True, profile='confirmed'):
    """`profile` = a PROFILE_KINDS kind written as bmg-g31-b60.json (derived carries its sha), None = no file."""
    root = Path(root)
    dsha = _write_profile(root, 'bmg-g31-b60', profile)
    tasks = root / '.laiath' / 'tasks'
    parent, child = tasks / 'ep', tasks / 'ep-s1-perf'
    before = [{'id': i['id'], 'measured': i['measured'], 'pct': i['pct']} for i in metrics(58.0, 41.0, 55.5, 39.0)]
    after1 = [{'id': i['id'], 'measured': i['measured'], 'pct': i['pct']} for i in metrics(63.2, 47.5, 60.1, 45.0)]
    now = metrics(71.4, 52.3, 66.0, 49.8)
    after2 = [{'id': i['id'], 'measured': i['measured'], 'pct': i['pct']} for i in metrics(71.4, 52.3, 66.0, 49.8)]
    rounds = [
        {'metric': 'prefill-4k', 'optimize': 'run', 'profiled': True, 'table': 'ep-s1-perf/scratch/hot1.md', 'met': False,
         'user_quote': 'run', 'at': '2026-12-05T01:10:00Z',
         'run': {'state': 'integrated', 'commit': 'a1b2c3d4e5f6', 'before': before, 'after': after1}},
        {'metric': 'prefill-4k', 'optimize': 'run', 'profiled': True, 'table': 'ep-s1-perf/scratch/hot2.md', 'met': False,
         'user_quote': 'run again', 'at': '2026-12-05T02:20:00Z',
         'run': {'state': 'pending' if pending else 'integrated', 'commit': None if pending else '9f8e7d6c5b4a',
                 'before': after1, 'after': after2}},
    ]
    entry = {'stage': 's1', 'session': 'perf', 'task': 'ep-s1-perf', 'status': 'pending', 'commit': None,
             'finished': None, 'capability_rows_changed': [], 'known_limits': [],
             'inherits': {'testset': None, 'smoke_cases': []}, 'smoke_rerun': {'result': 'skipped', 'cases': []},
             'perf': {'met': False, 'metrics': now, 'followup': {'rounds': rounds}}}
    _w(parent / 'task.json', {'children': ['ep-s1-perf'], 'meta': {}})
    _w(parent / 'handoff.json', {'schema': V2, 'stages': [entry]})
    _w(child / 'task.json', {'parent': 'ep', 'meta': {}})
    _w(child / 'platform-derived.json', derived(dsha))
    _w(child / 'scratch' / 'hot2.md', TABLE)
    _w(tasks / 'ep-s1-perf' / 'scratch' / 'hot1.md', TABLE)
    return child


LOOP_SCENARIOS = ('awaiting-run-result', 'stopped', 'capped', 'plateau', 'exhausted', 'open', 'extension', 'mid-loop',
                  'met-unvisited', 'none-round', 'blocked', 'post-exit', 'refused', 'refused-ctx', 'refused-bound',
                  'quoted-numbers')
_IDS = ('decode-4k', 'prefill-4k', 'decode-8k', 'prefill-8k')
_UNMET, _MET = (60.0, 40.0, 55.0, 39.0), (90.0, 70.0, 90.0, 70.0)


def _rd(metric, optimize, gain=False, state='not-integrated', commit=None, closed=True):
    """One followup round with run.before/after over all four points (after = before * 1.1 when `gain`).
    `closed=False` leaves run.after out: an open round, the only one epic re-checks for `blocked`."""
    # HOOK-CHANGE-TRIAGE 2026-12-20 STAB-2 trust gate: a round side needs n >= 3 records (epic._gain_verdict), so a
    # single-run side is inconclusive and the plateau scenario never plateaus; sides carry trusted medians. verdict: TEST-WRONG
    def _side(i, f):
        v = round(i['measured'] * f, 3)
        return {'id': i['id'], 'measured': v, 'pct': i['pct'], 'n': 3, 'median': v, 'vmin': v, 'vmax': v}
    before = [_side(i, 1.0) for i in metrics(*_UNMET)]
    after = [_side(i, 1.1 if gain else 1.0) for i in metrics(*_UNMET)]
    r = {'metric': metric, 'optimize': optimize, 'profiled': True, 'table': None, 'met': False,
         'user_quote': 'go', 'at': '2026-12-05T01:10:00Z'}
    if optimize == 'run':
        r['run'] = {'state': state, 'commit': commit, 'before': before, 'after': after if state != 'pending' else []}
        if not closed:
            del r['run']['after']
    return r


def _scenario(name):
    """(rounds, extensions, cur pct tuple, entry status, with_rows, with_handoff_metrics)."""
    cycle = ('prefill-4k', 'prefill-8k', 'decode-4k', 'decode-8k')
    rows = {
        'awaiting-run-result': [_rd('prefill-4k', 'run', state='pending')],
        'stopped': [_rd('prefill-4k', 'run', gain=True), _rd('decode-4k', 'declined')],
        'capped': [_rd(cycle[i % 2], 'next') for i in range(5)] + [_rd(cycle[2 + i % 2], 'next') for i in range(5)],
        'plateau': [_rd('prefill-4k', 'run'), _rd('decode-4k', 'run'), _rd('prefill-8k', 'run')],
        'exhausted': [_rd(m, 'run', gain=True) for m in _IDS],
        'open': [_rd('prefill-4k', 'run', gain=True)],
        'extension': [_rd(cycle[i % 2], 'next') for i in range(5)] + [_rd(cycle[2 + i % 2], 'next') for i in range(5)],
        'mid-loop': [_rd('prefill-4k', 'run', gain=True), _rd('decode-4k', 'run', gain=True)],
        'met-unvisited': [_rd('prefill-4k', 'run', gain=True)],
        'none-round': [_rd('prefill-4k', 'none')],
        'blocked': [_rd('prefill-4k', 'run', gain=True, state='integrated', commit='cx', closed=False)],
        'post-exit': [_rd('prefill-4k', 'run', gain=True), _rd('decode-4k', 'declined')],
        'refused': [_rd('prefill-4k', 'run', gain=True)],
        'refused-ctx': [_rd('prefill-4k', 'run', gain=True)],
        'refused-bound': [_rd('prefill-4k', 'run', gain=True)],
        'quoted-numbers': [_rd('prefill-4k', 'run', gain=True)],
    }[name]
    ext = [{'at': '2026-12-05T03:00:00Z', 'user_quote': 'one more', 'from_round': 10}] if name == 'extension' else []
    cur = _MET if name in ('exhausted', 'met-unvisited') else _UNMET
    return rows, ext, cur, ('completed' if name == 'post-exit' else 'pending'), name != 'refused', name == 'post-exit'


def build_loop(root, name):
    """Epic parent + perf child written as epic.py reads them (perf-targets.yaml, validation-status.json roofline
    rows, handoff followup rounds), so `epic.py perf-followup <child>` runs against it with cwd = root.
    Mid-loop scenarios carry NO handoff perf.metrics (epic writes it only at stage exit). Returns the child dir."""
    root = Path(root)
    tasks = root / '.laiath' / 'tasks'
    parent, child = tasks / 'ep', tasks / 'ep-s1-perf'
    rounds, ext, cur, status, with_rows, with_hm = _scenario(name)
    ms = metrics(*cur)
    if name == 'refused-ctx':  # a ctx that is not a 4k / 8k sweep point: epic refuses
        ms[0]['ctx'] = 2048
    elif name == 'refused-bound':  # bound 1% off the platform-derived points[] bound: epic refuses
        ms[0]['bound'] = round(ms[0]['bound'] * 1.01, 3)
        ms[0]['measured'] = round(ms[0]['bound'] * 0.6, 3)
    entry = {'stage': 'S1', 'session': 'perf', 'task': 'ep-s1-perf', 'status': status, 'commit': None,
             'perf': {'followup': {'rounds': rounds, 'extensions': ext}}}
    if with_hm:
        entry['perf'].update(met=True, metrics=ms)
    _w(parent / 'task.json', {'children': ['ep-s1-perf'], 'meta': {}})
    _w(parent / 'handoff.json', {'schema': V2, 'stages': [entry]})
    _w(child / 'task.json', {'parent': 'ep', 'meta': {'stage_id': 'S1', 'session': 'perf'}})
    _w(child / 'platform-derived.json', derived())
    quoted = name == 'quoted-numbers'  # targets pct and metric 0 bound/min as YAML strings, values unchanged
    lines = ['pct: "80"' if quoted else 'pct: 80', 'pct_user_quote: fixture prefill target is 60', 'metrics:']
    for i, m in enumerate(ms):
        pct = 60 if m['id'].startswith('prefill') else 80
        bv, mv = f"{m['bound']}", f"{m['bound'] * pct / 100!r}"
        if quoted and i == 0:
            bv, mv = f'"{bv}"', f'"{mv}"'
        lines.append(f"  - {{id: {m['id']}, cap: perf, ctx: {m['ctx']}, unit: tok/s, bound: {bv}, "
                     f"min: {mv}, pct: {pct}, priority: 1}}")
    _w(child / 'perf-targets.yaml', '\n'.join(lines) + '\n')
    if with_rows:
        ents = [{'id': f"case-{m['id']}", 'machine': 'box', 'state': 'fresh', 'last_outcome': 'PASS',
                 'last_run_at': '2026-12-05T04:00:00Z', 'last_commit': 'c0',
                 'perf': [{'metric': f"roofline.{m['id']}", 'value': m['measured'], 'base': m['bound']}]} for m in ms]
        _w(child / 'validation-status.json', {'taxonomy': {'perf': {'sweep': ents}}})
    return child


KO_SCRIPT = 'skills/optimization/kernel_optimizer/workflow/kernel_optimizer.workflow.js'
_KO_CLOCK = [0]


def ko_node(nid, stage='verify', kept=True, speedup=1.5, ms=0.3, name='chunk-level load/compute split',
            source='skill', skill='skills/kernel/gemv/SKILL.md', recs=(), direction='micro', phase='mid',
            checked=True, passed=True, support=None, base=None, roofline_pct=None, profiling=None,
            over_base=None, noise_bound=None, ledger=None, boundary=None, note=None, hw_profile=None,
            hw_status=None, hw_reason=None, fusion=None, dram_pct=None, node_type=None, sweep_results=None,
            best_config=None, noise_check=None, perf_warmup=None, perf_iters=None, impl=None):
    """One README-shaped memory node; `stage` is the last section written: new | design | impl | verify.
    `support` (dict) goes to `verify.support_check`; the other new kwargs are written only when not None
    (`base` also sets `parent_id`); `note`, `dram_pct` go to `verify.perf`, `hw_profile`, `fusion` to
    `verify.hw_profile` / `verify.fusion_check`, `hw_status` / `hw_reason` to `verify.hw_profile_status` / `_reason`.
    `node_type` sets the node's `node_type`; `sweep_results`, `best_config`, `noise_check` go to `verify`,
    `perf_warmup` / `perf_iters` to `verify.perf.warmup` / `iters`; `impl` (dict) replaces the default impl block."""
    n = {'node_id': nid, 'parent_id': 0, 'node_type': node_type or 'fixed', 'status': 'new' if stage == 'new' else 'running'}
    if base is not None:
        n['parent_id'] = base
    if stage == 'new':
        return n
    pat = {'source': source, 'name': name, 'rationale': 'rationale of ' + name}
    if skill and source == 'skill':
        pat['skill_path'] = skill
    n['design'] = {'direction_class': direction, 'search_phase': phase, 'pattern': pat,
                   'impl_skill_recommendations': [{'skill_path': r} for r in recs]}
    for key, val in (('base_node_id', base), ('profiling_summary', profiling), ('ledger_action', ledger)):
        if val is not None:
            n['design'][key] = val
    if stage in ('impl', 'verify'):
        n['impl'] = impl if impl is not None else {
            'build_status': 'pass', 'build_attempts': 1, 'kernel_source_path': f'scratch/impl_node{nid}/k.cpp'}
    if stage == 'verify':
        n['status'] = 'verified'
        n['verify'] = {'correctness': {'passed': passed, 'checked': checked},
                       'perf': {'optimized_ms': ms, 'speedup_over_baseline': speedup},
                       'accepted': bool(kept), 'verified': True}
        if support is not None:
            n['verify']['support_check'] = support
        if roofline_pct is not None:
            n['verify']['perf']['roofline_pct'] = roofline_pct
        if over_base is not None:
            n['verify']['perf']['speedup_over_base'] = over_base
        if noise_bound is not None:
            n['verify']['noise_bound'] = noise_bound
        if boundary is not None:
            n['verify']['boundary_failures'] = boundary
        if note is not None:
            n['verify']['perf']['note'] = note
        if dram_pct is not None:
            n['verify']['perf']['dram_bw_pct_of_peak'] = dram_pct
        for key, val in (('sweep_results', sweep_results), ('best_config', best_config), ('noise_check', noise_check)):
            if val is not None:
                n['verify'][key] = val
        for key, val in (('warmup', perf_warmup), ('iters', perf_iters)):
            if val is not None:
                n['verify']['perf'][key] = val
        for key, val in (('hw_profile', hw_profile), ('hw_profile_status', hw_status),
                         ('hw_profile_reason', hw_reason), ('fusion_check', fusion)):
            if val is not None:
                n['verify'][key] = val
    return n


def ko_base(ms):
    return {'node_id': 0, 'parent_id': None, 'node_type': 'fixed', 'status': 'verified',
            'verify': {'perf': {'optimized_ms': ms}, 'accepted': True, 'verified': True}}


def ko_run(root, task, run_id, kernel, nodes, trace=(), report=False, integration=None, meta=None,
           exec_target=None, current=True, local=True, launch_sub=None, inputs=(), roofline=None, hw_numbers=None, trace_meta=None, bench=None,
           timing=None, contract_meta=None, raw_trace=None, design_inputs=None):
    """Write a kernel_optimizer run in the real shapes. `trace` = ((role, meta), ...) -> trace/<n>_<role>_output.json;
    `integration` adds an integration_agent output with that status; `inputs` = roles that get a
    trace/<n>_<role>_input.json (no output) after the outputs, step numbers continuing; `hw_numbers`, `trace_meta`
    and `bench` write `trace/hw_numbers.json`, `trace/meta.json` and `trace/2_benchmark_agent_output.json` (`{'perf': bench}`);
    `timing` writes `memory/timing_convention.json`, `contract_meta` writes `trace/contract_meta.json`, `raw_trace`
    ({file name: dict}) is written as-is under `trace/` (impl, benchmark and integration outputs in their real shapes),
    `design_inputs` ({trace step: payload dict}) writes `trace/<step>_design_agent_input.json` next to the design output of that step.
    Runs created later get later mtimes."""
    root = Path(root)
    run = root / 'ko' / 'workflow' / '.runs' / run_id
    if current:
        args = {'input_contract': {'kernel': {'name': kernel, 'combination': 'fixed'}, 'meta': meta or {}},
                'workflow_dir': 'ko/workflow', 'run_id': run_id}
        if exec_target:
            args['exec_target'] = exec_target
        sub = (launch_sub,) if launch_sub else ()
        _w(root / '.laiath' / 'tmp' / task / Path(*sub) / 'kernel_optimizer_launch_args.json',
           {'scriptPath': KO_SCRIPT, 'args': args})
    if not local:
        return run
    run.mkdir(parents=True, exist_ok=True)
    if not current:
        _w(run / 'input_contract.json', {'kernel': {'name': kernel, 'combination': 'fixed'}, 'meta': meta or {}})
    tr = list(trace) + ([('integration_agent', {'status': integration})] if integration else [])
    for i, (role, m) in enumerate(tr):
        _w(run / 'trace' / f'{i:02d}_{role}_output.json', {'role': role, 'step': i, 'meta': m})
    for j, role in enumerate(inputs):
        _w(run / 'trace' / f'{len(tr) + j:02d}_{role}_input.json', {'role': role, 'step': len(tr) + j})
    for n in nodes:
        _w(run / 'memory' / f"node_{n['node_id']}.json", n)
    if roofline is not None:
        _w(run / 'trace' / 'roofline.json', roofline)
    if hw_numbers is not None:
        _w(run / 'trace' / 'hw_numbers.json', hw_numbers)
    if trace_meta is not None:
        _w(run / 'trace' / 'meta.json', trace_meta)
    if bench is not None:
        _w(run / 'trace' / '2_benchmark_agent_output.json', {'role': 'benchmark_agent', 'step': 2, 'perf': bench})
    if timing is not None:
        _w(run / 'memory' / 'timing_convention.json', timing)
    if contract_meta is not None:
        _w(run / 'trace' / 'contract_meta.json', contract_meta)
    for fname, body in (raw_trace or {}).items():
        _w(run / 'trace' / fname, body)
    for step, payload in (design_inputs or {}).items():
        _w(run / 'trace' / f'{step:02d}_design_agent_input.json', {'role': 'design_agent', 'step': step, **payload})
    if report:
        _w(run / 'report.html', '<html></html>')
    _KO_CLOCK[0] += 1
    t = 1_700_000_000 + _KO_CLOCK[0] * 100
    os.utime(run, (t, t))
    return run


FULL_SCENARIOS = ('wf-absent', 'wf-remote', 'wf-unreadable', 'wf-no-trace', 'wf-refused', 'wf-declined',
                  'wf-lite-budget', 'wf-attempt-propose', 'wf-attempt-write', 'wf-attempt-test', 'wf-attempt-kept',
                  'wf-attempt-dropped', 'wf-multi-round', 'wf-stop-no-gain', 'wf-stop-goal',
                  'wf-before-round', 'wf-tree', 'wf-kv-compute', 'wf-kv-fused', 'wf-kv-moe-mem',
                  'wf-r4-compute', 'wf-r4-memory', 'wf-r4-fused', 'wf-r4-moe')
_ACC = ('director_agent', {'verdict': 'accept'})
_REF = ('benchmark_agent', {})
TASK = 'ep-s1-perf'


def _rewrite_rounds(child, rounds):
    p = child.parent / 'ep' / 'handoff.json'
    h = json.loads(p.read_text(encoding='utf-8'))
    h['stages'][0]['perf']['followup']['rounds'] = rounds
    _w(p, h)


def build_full(root, name):
    """Perf child (`ep-s1-perf`) with a kernel_optimizer run set for FULL_SCENARIOS `name`; -> child dir."""
    root = Path(root)
    if name == 'wf-absent':
        return build(root)
    if name == 'wf-before-round':
        child = build_loop(root, 'open')
        _rewrite_rounds(child, [])
        return child
    base = {'wf-remote': 'awaiting-run-result', 'wf-unreadable': 'awaiting-run-result',
            'wf-no-trace': 'awaiting-run-result', 'wf-refused': 'awaiting-run-result', 'wf-declined': 'stopped',
            'wf-lite-budget': 'awaiting-run-result', 'wf-multi-round': 'mid-loop', 'wf-stop-no-gain': 'plateau',
            'wf-stop-goal': 'exhausted'}.get(name, 'awaiting-run-result')
    child = build_loop(root, base)
    if name == 'wf-remote':
        ko_run(root, TASK, 'r-remote', 'k_remote', [], exec_target={'ssh_host': 'box1', 'ko_root': '/opt/ko'}, local=False)
    elif name == 'wf-unreadable':
        _w(root / '.laiath' / 'tmp' / TASK / 'kernel_optimizer_launch_args.json', '{bad')
    elif name == 'wf-no-trace':
        ko_run(root, TASK, 'r-empty', 'k_empty', [])
    elif name == 'wf-refused':
        ko_run(root, TASK, 'r-refused', 'k_refused', [], trace=[('director_agent', {'verdict': 'refuse'})])
    elif name == 'wf-declined':
        ko_run(root, TASK, 'r-old', 'k_old', [ko_base(0.5), ko_node(1, ms=0.4, speedup=1.25)], trace=[_ACC, _REF])
    elif name == 'wf-lite-budget':
        ns = [ko_base(0.5), ko_node(1), ko_node(2, kept=False, passed=False, speedup=0.8, ms=0.62),
              ko_node(3, kept=False, checked=False, speedup=0.0, ms=0.0)]
        ko_run(root, TASK, 'r-lite', 'k_lite', ns, trace=[_ACC, _REF], meta={'lite_mode': True})
    elif name.startswith('wf-attempt-'):
        kind = name.split('-')[-1]
        node = {'propose': ko_node(1, stage='new'), 'write': ko_node(1, stage='design'),
                'test': ko_node(1, stage='impl'), 'kept': ko_node(1), 'dropped': ko_node(1, kept=False, speedup=0.9)}[kind]
        ko_run(root, TASK, 'r-att', 'k_att', [ko_base(0.5), node], trace=[_ACC, _REF])
    elif name == 'wf-tree':
        b0 = ko_base(0.5)
        b0['verify']['perf']['roofline_pct'] = 40
        prof = {'bottleneck_summary': 'load chain bound: one chunk in flight', 'designed_without_measurement': False}
        ns = [b0,
              ko_node(1, base=0, direction='macro', speedup=1.4, over_base=1.4, roofline_pct=56, profiling=prof),
              ko_node(2, base=1, direction='macro', kept=False, speedup=1.2, over_base=0.86,
                      ledger={'action': 'create', 'ledger_node_id': 2}),
              ko_node(3, base=1, direction='micro', speedup=1.7, over_base=1.21, roofline_pct=68),
              ko_node(4, base=3, direction='micro', kept=False, speedup=1.72, noise_bound=True),
              ko_node(5, base=1, direction='macro', speedup=1.6, over_base=1.14, roofline_pct=76,
                      ledger={'action': 'graft_comeback', 'ledger_node_id': 2}),
              ko_node(6, base=5, direction='micro', kept=False, passed=False, speedup=0.0),
              ko_node(7, base=5, direction='micro', kept=False, support={'ok': False, 'cases': []})]
        ko_run(root, TASK, 'r-tree', 'k_tree', ns, trace=[_ACC, _REF], roofline={'roofline_ms': 0.2, 'bound': 'memory'})
    elif name == 'wf-kv-compute':
        stalls = {'instruction_fetch_pct': 4.0, 'barrier_pct': 6.0, 'sbid_pct': 30.0, 'dist_or_acc_pct': 8.0,
                  'send_pct': 22.0, 'pipe_pct': 20.0, 'control_pct': 10.0}
        prof = {'xve': {'active_pct': 72, 'stalled_pct': 20, 'occupancy_pct': 85, 'xmx_active_pct': 61},
                'asm': {'dpas_count': 512}, 'stalls': stalls}
        ns = [ko_base(0.5), ko_node(1, base=0, speedup=1.5, over_base=1.5, roofline_pct=50, hw_profile=prof)]
        ko_run(root, TASK, 'r-kvc', 'k_kvc', ns, trace=[_ACC, _REF],
               roofline={'roofline_ms': 0.05, 'bound': 'compute', 'ai': 390, 'ridge_point': 270, 'compute_ms': 0.05,
                         'compute_ms_xmx': 0.05, 'memory_ms': 0.035},
               hw_numbers={'xmx_tflops': 170.4, 'xve_tflops': 42.6, 'bw_gbps': 592.3},
               trace_meta={'kernel': {'name': 'moe_q4k_grouped_gemm', 'op_kind': 'moe'}})
    elif name == 'wf-kv-fused':
        stages = [{'name': 'qkv', 'ops': ['gemv']}, {'name': 'attn', 'ops': ['sdp']}, {'name': 'moe', 'ops': ['moe']}]
        bench = {'latency_ms': 0.9, 'gap_ms': 0.15, 'kernels_per_call': 9,
                 'stages': [{'name': 'qkv', 'device_ms': 0.2, 'kernels': 2}, {'name': 'attn', 'device_ms': 0.3, 'kernels': 3},
                            {'name': 'moe', 'device_ms': 0.25, 'kernels': 4}]}
        fus = {'fusion_scope': 'mega', 'kernels_per_call': 3, 'max_kernels_per_call': 8, 'compliant': True}
        ns = [ko_base(0.9), ko_node(1, base=0, ms=0.6, speedup=1.5, over_base=1.5, roofline_pct=40, fusion=fus,
                                    hw_status='unavailable', hw_reason='no profiler on the box', dram_pct=55)]
        ko_run(root, TASK, 'r-kvf', 'decoder_layer_mono', ns, trace=[_ACC, _REF], bench=bench,
               roofline={'roofline_ms': 0.4, 'bound': 'memory', 'ai': 1.2, 'ridge_point': 70, 'compute_ms': 0.1,
                         'memory_ms': 0.4},
               hw_numbers={'xmx_tflops': 170.4, 'xve_tflops': 42.6, 'bw_gbps': 592.3},
               trace_meta={'kernel': {'name': 'decoder_layer_mono', 'fusion_scope': 'mega', 'stages': stages}})
    elif name == 'wf-kv-moe-mem':
        note = 'roofline_pct uses bytes actually read; roofline.json counts the whole expert pool'
        ns = [ko_base(0.1736),
              ko_node(1, base=0, ms=0.124, speedup=1.4, over_base=1.4, roofline_pct=78.2, note=note),
              ko_node(2, base=1, kept=False, ms=0.19, speedup=0.9, over_base=0.9, roofline_pct=60, note=note),
              ko_node(3, base=1, ms=0.14, speedup=1.24, over_base=1.12, roofline_pct=70, note=note)]
        ko_run(root, TASK, 'r-kvm', 'moe_fp4_chunked', ns, trace=[_ACC, _REF],
               roofline={'roofline_ms': 0.3236, 'bound': 'memory', 'ai': 0.0015, 'ridge_point': 71.9,
                         'compute_ms': 0.001, 'memory_ms': 0.3236},
               hw_numbers={'xmx_tflops': 170.4, 'xve_tflops': 42.6, 'bw_gbps': 592.3},
               trace_meta={'kernel': {'name': 'moe_fp4_chunked', 'op_kind': 'moe'}})
    elif name.startswith('wf-r4-'):
        _r4(root, name)
    elif name == 'wf-multi-round':
        _multi_round(root, child)
    elif name == 'wf-stop-no-gain':
        for i, k in enumerate(('sdp_prefill_cascade', 'sdp_decode_paged', 'rmsnorm_residual')):
            ns = [ko_base(0.5)] + [ko_node(j, kept=False, speedup=0.9, ms=0.55) for j in (1, 2)]
            last = i == 2
            ko_run(root, TASK, f'r-ng{i}', k, ns, trace=[_ACC, _REF], report=last, current=last)
    elif name == 'wf-stop-goal':
        ko_run(root, TASK, 'r-goal', 'sdp_prefill_cascade', [ko_base(0.5), ko_node(1, ms=0.25, speedup=2.0)],
               trace=[_ACC, _REF], report=True, integration='integrated')
    return child


def _r4(root, name):
    """Round-4 KO views: one run per kernel class (compute with a sweep, memory without counters, fused, MoE)."""
    clocks = {'nominal_clock_mhz': 2100, 'measured_clock_mhz': 2100}
    if name == 'wf-r4-compute':
        stalls = {'instruction_fetch_pct': 4.0, 'barrier_pct': 6.0, 'sbid_pct': 41.0, 'dist_or_acc_pct': 8.0,
                  'send_pct': 12.0, 'pipe_pct': 10.0, 'control_pct': 5.0}
        b0 = ko_base(0.5)
        b0['verify']['hw_profile'] = {'xve': {'active_pct': 60.0}, 'stalls': dict(stalls, sbid_pct=47.0)}
        cells = [{'config': {'XPF': x, 'WG_M': 256, 'TM': 32}, 'config_id': f'c{i}', 'grf': 'double', 'build_ok': True,
                  'correctness_passed': True, 'optimized_ms': ms, 'spill_bytes': 4096 if i == 0 else 0}
                 for i, (x, ms) in enumerate(((1, 0.4), (2, 0.3), (3, 0.35)))]
        def sup(m8, m512, b257, warn=None):
            cs = [{'name': nm, 'correctness_passed': True, 'build_ok': True, 'latency_ms': ms, 'baseline_ms': bs,
                   'perf_status': 'slower_warn' if nm == warn else 'ok'}
                  for nm, ms, bs in (('m8', m8, 0.12), ('m512', m512, 0.6), ('b257', b257, 0.2))]
            return {'ok': True, 'cases': cs}
        n1 = ko_node(1, node_type='sweep', base=0, sweep_results=cells,
                     best_config={'XPF': 2, 'WG_M': 256, 'TM': 32, 'config_id': 'c1'}, ms=0.3,
                     speedup=1.67, over_base=1.67, roofline_pct=55, impl={'build_status': 'pass'},
                     support=sup(0.1, 0.5, 0.18),
                     hw_profile={'xve': {'active_pct': 72.0}, 'stalls': stalls,
                                 'asm': {'dpas_count': 160, 'send_count': 163, 'mov_count': 685,
                                         'spill_fill_detected': False},
                                 'stalls_note': 'sampled on one launch'},
                     noise_check={'pairs': 6, 'gain_pct': 51.8, 'noise_pct': 1.13},
                     perf_warmup=20, perf_iters=800)
        n1['verify']['perf'].update({'grf_mode': 'double', 'act_freq_mhz': 2100})
        n1['design']['tunable_params'] = [{'name': 'XPF'}]
        ns = [b0, n1,
              ko_node(2, base=1, kept=False, ms=0.32, speedup=1.56, over_base=0.94, roofline_pct=52,
                      support=sup(0.1, 0.62, 0.18, warn='m512')),
              ko_node(3, base=1, kept=False, ms=0.33, speedup=1.52, over_base=0.91, roofline_pct=50,
                      best_config={'XPF': 3, 'WG_M': 256}, support=sup(0.11, 0.55, 0.19)),
              ko_node(4, base=1, kept=False, ms=0.31, speedup=1.61, over_base=0.97, roofline_pct=53, direction='macro',
                      support=sup(0.04, 0.52, 0.17))]
        cache = {'l3_flush': True, 'shared_inputs': [{'name': 'a', 'status': 'cold'}],
                 'counter_check': 'ok', 'cache_lint_ok': True}
        commit = {'sha': 'abcdef1234', 'branch': 'feat/k', 'files_changed': ['a', 'b']}
        raw = {'20_impl_agent_output.json': {'role': 'impl_agent', 'node_id': 1, 'build': {'attempts': 2}},
               '21_benchmark_agent_output.json': {'role': 'benchmark_agent', 'meta': {'perf': {
                   'cache_state': cache,
                   'support_cases': [{'name': 'm8', 'latency_ms': 0.12, 'roofline_ms': 0.05},
                                     {'name': 'm512', 'latency_ms': 0.6, 'roofline_ms': None}],
                   'boundary_cases': [{'name': 'b257', 'latency_ms': 0.2, 'roofline_ms': None}]}}},
               'roofline_case_m512.json': {'roofline_ms': 0.25, 'bound': 'compute'},
               '30_integration_agent_output.json': {'role': 'integration_agent', 'meta': {
                   'status': 'integrated', 'ran': True, 'bench_available': True,
                   'pipeline': {'applied': True, 'commit': commit}}}}
        # one design and one verify output per attempt node, in node order after the benchmark output
        for j, nid in enumerate((1, 2, 3, 4)):
            raw[f'{22 + 2 * j}_design_agent_output.json'] = {'role': 'design_agent', 'node_id': nid}
            raw[f'{23 + 2 * j}_verify_agent_output.json'] = {'role': 'verify_agent', 'output': {'node_id': nid}}
        # the run writes budget_used in each design input; the last design input has none (value and reason both render)
        dins = {22 + 2 * j: {'inputs': {'budget_used': (0, 1, '2/5')[j]}} for j in range(3)}
        dins[28] = {'inputs': {'budget_attempt': 4}}
        ko_run(root, TASK, 'r-r4c', 'k_r4c', ns, trace=[_ACC, _REF], inputs=('impl_agent',), raw_trace=raw,
               design_inputs=dins,
               roofline={'roofline_ms': 0.2, 'bound': 'compute', 'ai': 390, 'ridge_point': 270, 'compute_ms': 0.2,
                         'memory_ms': 0.1},
               hw_numbers=dict(clocks, xmx_tflops=170.4, xve_tflops=42.6, bw_gbps=592.3),
               timing={'warmup': 20, 'iterations': 800},
               trace_meta={'kernel': {'name': 'k_r4c', 'op_kind': 'gemm'}, 'tolerance': {'metric': 'rel', 'value': 0.01},
                           'budget': {'attempts': 5}})
    elif name == 'wf-r4-memory':
        sup = {'ok': True, 'cases': [
            {'name': 'd8', 'correctness_passed': True, 'build_ok': True, 'latency_ms': 0.08, 'baseline_ms': 0.09,
             'perf_status': 'ok'},
            {'name': 'p512', 'correctness_passed': True, 'build_ok': True, 'latency_ms': 1.3, 'baseline_ms': 1.2,
             'perf_status': 'slower_warn'}]}
        ns = [ko_base(0.5), ko_node(1, base=0, ms=0.4, speedup=1.25, over_base=1.25, roofline_pct=45,
                                    hw_status='unavailable', hw_reason='no profiler on the box', support=sup)]
        raw = {'01_benchmark_agent_output.json': {'role': 'benchmark_agent', 'step': 1, 'meta': {'perf': {
                   'support_cases': [{'name': 'd8', 'latency_ms': 0.09, 'roofline_ms': None},
                                     {'name': 'p512', 'latency_ms': 1.2, 'roofline_ms': None}]}}},
               'roofline_case_d8.json': {'roofline_ms': 0.16, 'bound': 'memory'},
               'roofline_case_p512.json': {'roofline_ms': 0.4, 'bound': 'memory'}}
        ko_run(root, TASK, 'r-r4m', 'k_r4m', ns, trace=[_ACC, _REF], raw_trace=raw,
               roofline={'roofline_ms': 0.3, 'bound': 'memory', 'ai': 2.0, 'ridge_point': 70, 'compute_ms': 0.05,
                         'memory_ms': 0.3},
               hw_numbers=dict(xmx_tflops=170.4, xve_tflops=42.6, bw_gbps=592.3),
               trace_meta={'kernel': {'name': 'k_r4m', 'op_kind': 'rmsnorm'}})
    elif name == 'wf-r4-fused':
        stages = [{'name': 'qkv', 'ops': ['gemv']}, {'name': 'attn', 'ops': ['sdp']}, {'name': 'moe', 'ops': ['moe']}]
        bench = {'latency_ms': 0.9, 'gap_ms': 0.15, 'kernels_per_call': 9,
                 'stages': [{'name': 'qkv', 'device_ms': 0.2, 'kernels': 2}, {'name': 'attn', 'device_ms': 0.3, 'kernels': 3},
                            {'name': 'moe', 'device_ms': 0.25, 'kernels': 4}]}
        fus = {'fusion_scope': 'mega', 'max_kernels_per_call': 8, 'compliant': True}
        ns = [ko_base(0.9),
              ko_node(1, base=0, kept=False, ms=0.8, speedup=1.1, over_base=1.1, roofline_pct=35,
                      fusion=dict(fus, kernels_per_call=4)),
              ko_node(2, base=0, ms=0.6, speedup=1.5, over_base=1.5, roofline_pct=40,
                      fusion=dict(fus, kernels_per_call=2))]
        raw = {'22_integration_agent_output.json': {'role': 'integration_agent', 'ran': False,
                                                    'description': 'integration did not run'}}
        ko_run(root, TASK, 'r-r4f', 'decoder_layer_mono', ns, trace=[_ACC, _REF], bench=bench, raw_trace=raw,
               roofline={'roofline_ms': 0.4, 'bound': 'memory', 'ai': 1.2, 'ridge_point': 70, 'compute_ms': 0.1,
                         'memory_ms': 0.4},
               hw_numbers=dict(xmx_tflops=170.4, xve_tflops=42.6, bw_gbps=592.3),
               trace_meta={'kernel': {'name': 'decoder_layer_mono', 'fusion_scope': 'mega', 'stages': stages}})
    elif name == 'wf-r4-moe':
        sup = {'ok': True, 'cases': [
            {'name': 'e8', 'correctness_passed': True, 'build_ok': True, 'latency_ms': 0.1, 'baseline_ms': 0.11,
             'perf_status': 'ok'},
            {'name': 'e256', 'correctness_passed': True, 'build_ok': True, 'latency_ms': 0.5, 'baseline_ms': 0.4,
             'perf_status': 'slower_warn'}]}
        ns = [ko_base(0.17), ko_node(1, base=0, ms=0.12, speedup=1.4, over_base=1.4, roofline_pct=70,
                                     impl={'build_status': 'pass', 'build_attempts': 3}, support=sup)]
        raw = {'01_benchmark_agent_output.json': {'role': 'benchmark_agent', 'step': 1, 'meta': {'perf': {
                   'support_cases': [{'name': 'e8', 'latency_ms': 0.11, 'roofline_ms': None},
                                     {'name': 'e256', 'latency_ms': 0.4, 'roofline_ms': None}]}}},
               'roofline_case_e8.json': {'roofline_ms': 0.03, 'bound': 'memory'},
               'roofline_case_e256.json': {'roofline_ms': 0.12, 'bound': 'memory'}}
        ko_run(root, TASK, 'r-r4e', 'moe_fp4_chunked', ns, trace=[_ACC, _REF], raw_trace=raw,
               roofline={'roofline_ms': 0.3, 'bound': 'memory', 'ai': 0.0015, 'ridge_point': 71.9, 'compute_ms': 0.001,
                         'memory_ms': 0.3},
               hw_numbers=dict(xmx_tflops=170.4, xve_tflops=42.6, bw_gbps=592.3),
               contract_meta={'kernel': {'name': 'moe_fp4_chunked', 'op_kind': 'moe'}, 'lite_mode': True})


def _multi_round(root, child):
    rd = [_rd('prefill-4k', 'run', gain=True, state='integrated', commit='c1'), _rd('decode-4k', 'run', gain=True),
          _rd('prefill-8k', 'run'), _rd('decode-8k', 'run', state='pending')]
    for r in rd:
        r['table'] = 'ep-s1-perf/scratch/hot.md'
    _rewrite_rounds(child, rd)
    _w(child / 'scratch' / 'hot.md', TABLE)
    sk = 'skills/kernel/sdp/SKILL.md'
    ko_run(root, TASK, 'r-p1', 'sdp_prefill_cascade',
           [ko_base(0.5), ko_node(1, ms=0.357, speedup=1.4, skill=sk, recs=(sk, 'skills/kernel/slm/SKILL.md')),
            ko_node(2, kept=False, speedup=0.9, ms=0.55, source='novel', name='novel tiling', direction='macro')],
           trace=[_ACC, _REF], integration='integrated', report=True, current=False)
    ko_run(root, TASK, 'r-d1', 'sdp_decode_paged',
           [ko_base(0.2), ko_node(1, kept=False, speedup=0.95, ms=0.21, source='adapted', name='paged prefetch'),
            ko_node(2, ms=0.16, speedup=1.25)],
           trace=[_ACC, _REF], integration='integrated', report=True, current=False)
    ko_run(root, TASK, 'r-p2', 'moe_grouped_gemm_up',
           [ko_base(1.0), ko_node(1, kept=False, speedup=0.97, ms=1.03), ko_node(2, stage='impl')],
           trace=[_ACC, _REF], current=False)
    ko_run(root, TASK, 'r-d2', 'rmsnorm_residual',
           [ko_base(0.1), ko_node(1, ms=0.08, speedup=1.25, recs=('skills/kernel/norm/SKILL.md',)),
            ko_node(2, kept=False, speedup=0.9, ms=0.11, direction='macro'), ko_node(3, stage='design')],
           trace=[_ACC, _REF])


TRUST_KINDS = ('confirmed', 'unconfirmed', 'untrusted-xmx', 'lock-lost', 'unreadable', 'missing',
               'remeasured-untrusted', 'remeasured-confirmed', 'noderived-untrusted')


def trust_tree(root, kind):
    """Build the whole fixture tree of a trust kind under `root`; -> the task dir to bind (page tests: --task-dir)."""
    root = Path(root)
    if kind in PROFILE_KINDS:
        return build(root, profile=kind)
    if kind == 'missing':
        return build(root, profile=None)
    if kind in ('remeasured-untrusted', 'remeasured-confirmed'):
        child = build(root, profile='untrusted-xmx' if kind == 'remeasured-untrusted' else 'confirmed')
        # derived was computed from an older confirmed file with other bytes: its sha no longer matches
        old = hashlib.sha256(_profile_bytes('bmg-g31-b60', 'confirmed', older='older')).hexdigest()
        _w(child / 'platform-derived.json', derived(old))
        return child
    if kind == 'noderived-untrusted':
        td = root / '.laiath' / 'tasks' / 'perf-flat'
        platforms_input(td, 'arc-b390-igpu')
        build_runs(td)
        t = 1_700_000_000.0
        rows = ''.join('%.4f,%d,%d,0,0,0,0,%d\n' % (t + i * 0.5, 1100 + (i % 7) * 10, 1150, 55000 + (i % 5) * 100)
                       for i in range(40))
        _w(td / 'runs' / 'r1' / 'prefill_freq.csv', 't,act,cur,status,pl1,pl2,thermal,temp_mC\n' + rows)
        profile(root, 'arc-b390-igpu', 'untrusted-xmx')
        return td
    raise ValueError(f'unknown trust kind {kind!r}')


CURVE_SCENARIOS = ('curve-full', 'curve-none', 'curve-one', 'curve-trust')


def _rdp(metric, bp, ap, met=False, optimize='run', bt=None, at=None):
    """One followup round whose run.before/after carry only `metric`, at roofline pct `bp` -> `ap`.
    `bt` / `at` add trust fields (n, flagged) to the before / after point (WP-HARNESS-STAB-2)."""
    r = {'metric': metric, 'optimize': optimize, 'profiled': True, 'table': None, 'met': met,
         'user_quote': 'go', 'at': '2026-12-05T01:10:00Z'}
    if optimize == 'run':
        r['run'] = {'state': 'not-integrated', 'commit': None,
                    'before': [dict({'id': metric, 'pct': bp, 'measured': bp}, **(bt or {}))],
                    'after': [dict({'id': metric, 'pct': ap, 'measured': ap}, **(at or {}))]}
    return r


def build_curve(root, name):
    """Perf child with CURVE_SCENARIOS `name` rounds (five prefill then five decode for curve-full); -> child dir."""
    child = build_loop(root, 'open')
    rounds = {
        'curve-full': [_rdp('prefill-4k', 40, 46), _rdp('prefill-8k', 39, 44), _rdp('prefill-4k', 46, 46),
                       _rdp('prefill-8k', 44, 52), _rdp('prefill-4k', 46, 55),
                       _rdp('decode-4k', 60, 66), _rdp('decode-8k', 55, 58), _rdp('decode-4k', 66, 72),
                       _rdp('decode-8k', 58, 58), _rdp('decode-4k', 72, 81, met=True)],
        'curve-none': [],
        'curve-one': [_rdp('prefill-4k', 40, 46)],
        # round 1: both sides 3 clean runs; round 2: the after side is a heat-soaked median (untrusted point)
        'curve-trust': [_rdp('prefill-4k', 40, 46, bt={'n': 3, 'flagged': None}, at={'n': 3, 'flagged': None}),
                        _rdp('prefill-4k', 46, 52, bt={'n': 3, 'flagged': None}, at={'n': 3, 'flagged': 'heatsoak'})],
    }[name]
    _rewrite_rounds(child, rounds)
    return child


WALL_STATES = ('clean', 'power', 'thermal', 'unknown', 'mixed')
_WALL_REQS = 6   # requests per ctx block; clean 2000 / 50 tps (prefill / decode), excluded 1400 / 35 (0.7 of the clean median)


def wall_log(kinds, state=None, ctx=4096):
    """One run log with a single `ME_PERF ctx=` block of 6 requests. `kinds` = wall kinds of the excluded requests
    (requests 1, 3, ...), [] = none; `kinds=None` = an old log (no wall keys, no PERF_WALL lines, no summary).
    `state` = the PERF_WALL_SUMMARY state (default: clean / filtered)."""
    out = [f'ME_PERF ctx={ctx} requests={_WALL_REQS}']
    excl = {1 + 2 * i: k for i, k in enumerate(kinds or [])}
    for req in range(_WALL_REQS):
        bad = req in excl
        pre, dec = (1400.0, 35.0) if bad else (2000.0, 50.0)
        ln = (f'PERF_POINT req={req} valid=true prefill_tps={pre} decode_tps={dec} prompt_tokens={ctx} '
              f'completion_tokens=64 finish_reason=length prefill_tokens={ctx}')
        if kinds is not None:
            ln += f" wall={excl[req] if bad else 'clean'} wall_rules={'P1' if excl.get(req) == 'power' else 'T1' if bad else '-'} excluded={'true' if bad else 'false'}"
        out.append(ln)
        if bad:
            rule = 'P1' if excl[req] == 'power' else 'T1'
            out.append(f'PERF_WALL v=1 req={req} kind={excl[req]} rule={rule} value=0.31 limit=0.1 action=excluded')
            out.append(f'PERF_WALL v=1 req={req} kind={excl[req]} rule={rule} value=0.28 limit=0.1 action=retry')
    if kinds is not None:
        n = len(excl)
        out.append(f"PERF_WALL_SUMMARY v=1 state={state or ('filtered' if n else 'clean')} "
                   f"power={sum(k == 'power' for k in excl.values())} thermal={sum(k == 'thermal' for k in excl.values())} "
                   f"excluded={n} retried={n} clean={_WALL_REQS - n} requests={_WALL_REQS}")
    return '\n'.join(out) + '\n'


def wall_log_v2(sensors='none', reason='no-sampler', ctx=4096):
    """STAB-4c: one v2 run log, 6 requests (2000 / 50 tps). Request 1 was low (first 1400) and recovered on retest;
    request 3 stayed low (first 1500, retest 1450 kept). Printed grammar of perf_wall.wall_line / summary_line."""
    out = [f'ME_PERF ctx={ctx} requests={_WALL_REQS}']
    for req in range(_WALL_REQS):
        pre = {3: 1450.0}.get(req, 2000.0)
        out.append(f'PERF_POINT req={req} valid=true prefill_tps={pre} decode_tps=50.0 prompt_tokens={ctx} '
                   f'completion_tokens=64 finish_reason=length prefill_tokens={ctx} wall=none wall_rules=- '
                   f"retested={'true' if req in (1, 3) else 'false'}")
    out.append('PERF_WALL v=2 req=1 kind=low rule=sib value=1400 limit=1750 first=1400 retest=2000 '
               'outcome=recovered metric=prefill action=retested')
    out.append('PERF_WALL v=2 req=3 kind=low rule=sib value=1500 limit=1750 first=1500 retest=1450 '
               'outcome=still-low metric=prefill action=retested')
    out.append(f'PERF_WALL_SUMMARY v=2 state=retested low=2 recovered=1 still_low=1 power=0 thermal=0 '
               f'requests={_WALL_REQS} sensors={sensors} na=- reason={reason}')
    return '\n'.join(out) + '\n'


def build_wall_curve(root, state, fallback=False):
    """Perf child for a WALL_STATES `state`; every state has the same point pcts (r1 prefill-4k 40 -> 46, r2 decode-4k
    60 -> 66). Logs: <child>/runs/rN-{before,after,now}.log. Single states: r3 = prefill-4k in progress (provisional point
    from the newest log, r3-now.log); `mixed`: r3 = decode-4k in progress. `fallback` (mixed only) drops the r1 before
    `run_log` and records that log in validation-runs.jsonl instead. -> child dir."""
    child = build_loop(root, 'open')
    kinds = {'clean': [], 'power': ['power'], 'thermal': ['thermal', 'thermal'], 'unknown': None}
    names = ('r1-before', 'r1-after', 'r2-before', 'r2-after', 'r3-now')
    if state == 'mixed':
        logs = dict(zip(names, (wall_log([]), wall_log(['power']), wall_log(None), wall_log(['thermal']),
                                wall_log(['power', 'thermal']))))
        r3 = 'decode-4k'
    else:
        logs = {n: wall_log(kinds[state]) for n in names}
        r3 = 'prefill-4k'
    t0 = 1_700_000_000
    for i, n in enumerate(names):   # r3-now is the newest log
        p = child / 'runs' / f'{n}.log'
        _w(p, logs[n])
        os.utime(p, (t0 + i * 60, t0 + i * 60))
    r1 = _rdp('prefill-4k', 40, 46)
    r2 = _rdp('decode-4k', 60, 66)
    for r, n in ((r1, 'r1'), (r2, 'r2')):
        r['run']['before'][0]['run_log'] = f'{n}-before.log'
        r['run']['after'][0]['run_log'] = f'{n}-after.log'
    r3r = _rdp(r3, 0, 0)
    # integrated with no recorded after: the round shows the current measurement (provisional point of every phase point)
    r3r['run'] = {'state': 'integrated', 'commit': 'c3', 'before': [], 'after': []}
    if fallback:
        del r1['run']['before'][0]['run_log']
        rec = {'outcome': 'PASS', 'commit': 'c1', 'machine': 'box', 'timestamp': '2026-12-05T01:00:00Z',
               'artifact': 'runs/r1-before.log', 'case': 'case-prefill-4k',
               'perf': [{'metric': 'roofline.prefill-4k', 'value': 1260.0, 'base': 3150.0}]}
        _w(child / 'validation-runs.jsonl', json.dumps(rec) + '\n')
    _rewrite_rounds(child, [r1, r2, r3r])
    return child


if __name__ == '__main__':
    print(build(sys.argv[1]))
