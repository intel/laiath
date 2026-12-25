# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""external run #60 flow mapping: fix-loop runners must land on fix-loop nodes, never on Plan review.

Commands/prompts are trimmed from the real #60 runner transcripts (.laiath/tmp/j60dbg/tx/.../subagents):
- a5e17f3 / accfe25 ran `nohup sh -c 'python .laiath/scripts/validation_status.py run <task> V12; echo ...'`;
  aa45f83 / a0ad6abc ran the same wrapper with `--remaining`. The bash_re command-start anchor could not see a
  command that starts inside the quote, so those runners matched no node.
- ad1031920 ("V13 proof, sweep, promote, remaining") had `validation_status.py probe` as its Step A; without the
  plan_review runner exclude_re (f6cda69) it was credited to Plan review, which is what the 49fff43 sidecar showed.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'scripts'))
import flow_state  # noqa: E402
import harness_sim as hs  # noqa: E402
import test_harness_monitor_position as tpos  # noqa: E402

FLOW = json.loads((HERE.parent / 'scripts' / 'flow.json').read_text(encoding='utf-8'))
TASK = '.laiath/tasks/09-29-i1490-offload-cache'


def _dets(nid):
    out = []

    def walk(o):
        if isinstance(o, dict):
            if o.get('id') == nid and 'detect' in o:
                out.extend(o['detect'])
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)
    walk(FLOW)
    assert out, nid
    return out


def _hits(nid, atype, prompt, cmd, first=None):
    first = first if first is not None else {'dbg_debug': 1.0}
    return [d for d in _dets(nid) if flow_state._match(d, atype, prompt, [(5.0, cmd)], 10.0, first, dict(first))
            is not None]


SHC_CASE = (f"mkdir -p /work/artifacts/runs && nohup sh -c 'python .laiath/scripts/validation_status.py run {TASK} V12;"
            " echo V12_RC=$?' > /work/artifacts/runs/v12.log 2>&1 &\nsleep 2; tail -3 /work/artifacts/runs/v12.log")
SHC_REMAINING = (f"nohup sh -c 'python .laiath/scripts/validation_status.py run {TASK} --remaining; echo REM_RC=$?'"
                 " > /work/artifacts/runs/rem.log 2>&1 &")
SHC_STALE = f'nohup bash -lc "python .laiath/scripts/validation_status.py run {TASK} --stale --target V13" > s.log 2>&1 &'


def test_sh_c_wrapped_case_run_is_fix_verify():
    assert _hits('dbg_fix_verify', 'runner', 'Run exp-v12-fix1 from the debug graph', SHC_CASE)


def test_sh_c_wrapped_remaining_is_full_and_stale_is_rerun():
    assert _hits('full', 'runner', 'run --remaining', SHC_REMAINING)
    assert _hits('dbg_rerun_stale', 'runner', 'regression sweep', SHC_STALE)
    assert not _hits('dbg_fix_verify', 'runner', 'run --remaining', SHC_REMAINING)


def test_quoted_text_that_is_not_a_shell_script_still_does_not_match():
    echo = f"echo 'python .laiath/scripts/validation_status.py run {TASK} V12'"
    assert not _hits('dbg_fix_verify', 'runner', 'x', echo)


def test_fix_loop_runner_with_probe_step_is_not_plan_review():
    prompt = (f"V13 proof, sweep, promote, remaining.\nStep A: python .laiath/scripts/validation_status.py probe {TASK}\n"
              f"Step B: python .laiath/scripts/validation_status.py run {TASK} V13\n"
              f"Step C: python .laiath/scripts/validation_status.py run {TASK} --stale --target V13\n"
              f"Step D: python .laiath/scripts/validation_status.py run {TASK} --remaining")
    assert not _hits('plan_review', 'runner', prompt, f'python .laiath/scripts/validation_status.py probe {TASK}')
    # the real pre-implement probe/baseline runner still is Plan review
    assert _hits('plan_review', 'runner', f'Run validation_status.py probe {TASK} then run --at-base for V15',
                 f'python .laiath/scripts/validation_status.py probe {TASK}', first={'plan': 1.0})


def test_testset_wrong_plan_spawn_is_fix_plan_not_plan_review():
    prompt = 'debug NEXT: plan V13 — TESTSET-WRONG docs/spec.md:41; checked against runs/v13.log. Fix the V13 case.'
    assert _hits('fix_plan', 'plan', prompt, '')
    assert not _hits('plan_review', 'plan', prompt, '', first={})


def test_stale_sweep_runner_chains_to_promote_even_in_one_sh_c_call():
    # #60 af0520e / a541e38 ("Stale sweep and promote V10/V12"): sweep in a nohup sh -c, then a separate promote call;
    # a9f8612: `nohup bash -c '... run --stale ... && ... promote ...'` in one call. Seeing the sweep must not lose promote.
    node = next(n for n in FLOW['nodes'] if n['id'] == 'dbg_rerun_stale')
    assert 'dbg_promote_commit' in node.get('also', ())
    one = (f"nohup bash -c 'python .laiath/scripts/validation_status.py run {TASK} --stale --target V07 && "
           f"python .laiath/scripts/validation_status.py promote {TASK} --target V07' > p.log 2>&1 &")
    assert _hits('dbg_rerun_stale', 'runner', 'sweep and promote', one)
    assert _hits('dbg_promote_commit', 'runner', 'sweep and promote', one)


VS = 'python .laiath/scripts/validation_status.py'


def test_sh_c_text_inside_another_quote_is_not_a_wrapper():
    # check-findings MED: a `sh -c` that sits inside an echo string / commit message / grep pattern is text, not a command
    echo = f"echo \"hint: nohup sh -c '{VS} run {TASK} V12'\""
    assert not _hits('dbg_fix_verify', 'runner', 'x', echo)
    msg = f"git commit -m \"fix: nohup sh -c '{VS} promote {TASK} --target V1'\""
    for atype in ('runner', 'MAIN'):
        assert not _hits('dbg_promote_commit', atype, 'x', msg)
    real = f"cd x && nohup sh -c '{VS} run {TASK} --remaining' &"
    assert _hits('full', 'runner', 'run --remaining', real)


def test_one_call_sweep_and_promote_credits_the_sweep_fail_poll(tmp_path):
    sys.path.insert(0, str(HERE))
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('debug', 'debug V07 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('V07'))
    one = (f"nohup bash -c '{VS} run .laiath/tasks/{hs.TASK} --stale --target V07 && "
           f"{VS} promote .laiath/tasks/{hs.TASK} --target V07' > p.log 2>&1 &")
    sim.agent('runner', 'sweep and promote V07', [('Bash', dict(command=one)), ('Bash', dict(command='sleep 5; tail p.log'))],
              results=['(Bash completed with no output)', 'V07 smoke gpu FAIL 75 /work/p/V07.log\ngate_ready=false'],
              handback='sweep failed')
    _p, snap = tpos._snap(sim, tmp_path)
    nodes, _ed = tpos._parts(snap)
    assert nodes['dbg_rerun_stale']['runs'] == 1 and nodes['dbg_rerun_stale']['state'] == 'failed'
    assert nodes['dbg_rerun_stale']['fails'] == 1 and nodes['dbg_promote_commit']['runs'] == 1
    # (d) one call `run --stale && promote`: run returns 7 on a FAIL, so promote never ran -> failed too (FIX41 contract 2)
    assert nodes['dbg_promote_commit']['state'] == 'failed' and nodes['dbg_promote_commit']['fails'] == 1


def test_separate_promote_call_after_sweep_fail_keeps_its_own_state(tmp_path):
    sim = hs.Sim(tmp_path / 'w', elapsed=4000)
    hs._plan_phase(sim)
    hs._impl_phase(sim, 1)
    sim.agent('debug', 'debug V07 failure\nObserved: x', [('Bash', dict(command='cargo test'))], handback=hs.FIXED('V07'))
    sweep = f"nohup bash -c '{VS} run .laiath/tasks/{hs.TASK} --stale --target V07' > p.log 2>&1 &"
    prom = f"{VS} promote .laiath/tasks/{hs.TASK} --target V07"
    sim.agent('runner', 'sweep and promote V07', [('Bash', dict(command=sweep)), ('Bash', dict(command='sleep 5; tail p.log')),
                                                  ('Bash', dict(command=prom))],
              results=['(Bash completed with no output)', 'V07 smoke gpu FAIL 75 /work/p/V07.log\ngate_ready=false', 'promoted'],
              handback='sweep failed')
    _p, snap = tpos._snap(sim, tmp_path)
    nodes, _ed = tpos._parts(snap)
    assert nodes['dbg_rerun_stale']['state'] == 'failed'
    assert nodes['dbg_promote_commit']['runs'] == 1 and nodes['dbg_promote_commit']['fails'] == 0
